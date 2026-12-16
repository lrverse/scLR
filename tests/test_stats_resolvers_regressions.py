"""Targeted regression tests for ``sclr._stats``, ``sclr._resolvers``, and ``sclr.resources``."""

from __future__ import annotations

import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr import tl
from sclr._resolvers import (
    dense_matrix,
    dense_subframe,
    edge_table_to_varp,
    label_order,
    mirror_obsm,
    read_uns_payload,
    require_layer,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_pairs,
    resolve_obs_groups,
    resolve_rbp_list,
    resolve_tx_gene_mapping,
    write_uns_payload,
)
from sclr._stats._association import (
    FixedPatternCorr,
    corr_matrix_nan_aware,
    fisher_z_combine,
    rbp_target_correlation,
)
from sclr._stats._maxent import score3, score3_batch, score5, score5_batch
from sclr._stats._models import (
    bb_lrt_pooled_vs_split,
    bb_neg_loglik,
    dirichlet_multinomial_loglik,
    dm_lrt_overdispersion,
    dm_lrt_pooled_vs_split,
    fit_bb_nll,
    fit_dm,
    multinomial_loglik,
    rho_only,
)
from sclr._stats._network import (
    build_network,
    build_symmetric_pair_set,
    classify_edges_between_conditions,
    detect_leiden_modules,
    score_pair_set,
    select_candidate_features,
    summarize_modules,
)
from sclr._stats._spatial import knn_spatial_weights, morans_I_permutation_p
from sclr._stats._testing import (
    _within_stratum_permutations,
    apply_bh_per_pair,
    bh_fdr,
    cell_shuffle_perm_null_cluster_aware,
    label_permutation_delta,
    multinomial_perm_null_cluster_aware,
    perm_z_p,
    stratified_chi2,
    stratified_delta,
    stratified_design,
    stratified_permutation_p,
)
from sclr._stats._usage import (
    dominant_fraction,
    dominant_tx_per_gene,
    gene_passes_coordination_filter,
    isoform_entropy_per_cell_gene,
    nan_undetected_composition,
)
from sclr._stats._wnn import WeightedNearestNeighbors
from sclr.resources import BUILTIN_RBP_LISTS, load_rbp_list


class TestModelsRegressions:
    def test_fit_dm_does_not_short_circuit_heterogeneous_depth_overdispersion(self):
        # 200 pure-overdispersed low-depth cells + 3 balanced high-depth cells
        # have negative Tarone score (-200) yet strong true overdispersion (LRT > 100).
        counts = np.vstack([
            np.tile([2.0, 0.0], (100, 1)),
            np.tile([0.0, 2.0], (100, 1)),
            np.tile([100.0, 100.0], (3, 1)),
        ])
        fit = fit_dm(counts)
        assert fit.converged
        assert fit.rho > 0.2
        res = dm_lrt_overdispersion(counts, min_cells=20)
        assert res is not None
        assert res["statistic"] > 100.0
        assert res["p_value"] < 1e-20

    def test_fit_dm_single_active_column_returns_boundary_without_zero_division(self):
        counts = np.array([[5.0, 0.0], [3.0, 0.0], [2.0, 0.0]])
        fit = fit_dm(counts)
        assert fit.rho == 0.0
        assert fit.converged
        assert fit.pi.tolist() == [1.0, 0.0]

    def test_dm_loglik_paired_precision_at_large_alpha(self):
        rng = np.random.default_rng(0)
        counts = rng.multinomial(5, [0.4, 0.3, 0.2, 0.1], size=1000).astype(float)
        p_hat = counts.sum(axis=0) / counts.sum()
        ll_m = multinomial_loglik(counts, p_hat)
        # Near the Multinomial limit, DM log-likelihood must agree closely with Multinomial.
        ll_dm = dirichlet_multinomial_loglik(counts, p_hat * 1e7)
        assert abs(ll_dm - ll_m) < 1e-3

    def test_dm_lrt_pooled_vs_split_uses_active_column_df(self):
        rng = np.random.default_rng(4)
        ca = rng.multinomial(15, [0.7, 0.3], size=60).astype(float)
        cb = rng.multinomial(15, [0.3, 0.7], size=60).astype(float)
        ca_pad = np.hstack([ca, np.zeros((60, 3))])
        cb_pad = np.hstack([cb, np.zeros((60, 3))])
        r_clean = dm_lrt_pooled_vs_split(ca, cb)
        r_pad = dm_lrt_pooled_vs_split(ca_pad, cb_pad)
        assert r_clean is not None
        assert r_pad is not None
        assert r_pad["df"] == 2
        assert r_pad["p_value"] == pytest.approx(r_clean["p_value"], rel=1e-9)

    def test_dtu_dm_two_isoform_gene_does_not_inflate_df_with_zero_other(self):
        rng = np.random.default_rng(1)
        ca = rng.multinomial(12, [0.75, 0.25], size=50).astype(np.float32)
        cb = rng.multinomial(12, [0.35, 0.65], size=50).astype(np.float32)
        X = np.vstack([ca, cb])
        cells = [f"c{i}" for i in range(100)]
        tx = AnnData(
            X=sp.csr_matrix(X),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["T1", "T2"]),
        )
        gene = AnnData(
            X=sp.csr_matrix(X.sum(axis=1, keepdims=True)),
            obs=pd.DataFrame({"grp": ["A"] * 50 + ["B"] * 50}, index=cells),
            var=pd.DataFrame(index=["G1"]),
        )
        ld = LongData({"gene": gene, "transcript": tx})
        tl.dtu(ld, "grp", method="dirichlet_multinomial")
        tbl = ld.mod["gene"].uns["dtu"]["tables"]["results"]
        direct = dm_lrt_pooled_vs_split(ca.astype(float), cb.astype(float))
        assert direct is not None
        assert tbl["p_value"].iloc[0] == pytest.approx(direct["p_value"], rel=1e-9)

    def test_bb_neg_loglik_clips_extreme_mu_without_nan(self):
        k = np.array([1.0, 2.0, 3.0, 4.0])
        n = np.array([5.0, 5.0, 5.0, 5.0])
        assert np.isfinite(bb_neg_loglik(np.array([40.0, 0.0]), k, n))
        assert np.isfinite(bb_neg_loglik(np.array([-800.0, 0.0]), k, n))

    def test_fit_bb_rejects_k_gt_n_and_filters_zero_rows_in_active_block(self):
        with pytest.raises(ValueError, match="0 <= k <= n"):
            fit_bb_nll(np.array([5.0]), np.array([3.0]))
        with pytest.raises(ValueError, match="0 <= k <= n"):
            bb_lrt_pooled_vs_split(
                np.array([5.0, 1.0]), np.array([3.0, 2.0]),
                np.array([1.0, 1.0]), np.array([2.0, 2.0]),
            )
        # 25 zero rows + 5 nonzero rows must not satisfy min_cells=10
        counts = np.vstack([np.zeros((25, 2)), np.tile([3.0, 2.0], (5, 1))])
        assert dm_lrt_overdispersion(counts, min_cells=10) is None
        assert rho_only(counts, min_cells=10) is None


class TestTestingRegressions:
    def test_perm_z_p_centered_for_shifted_null_and_guards_nonfinite(self):
        rng = np.random.default_rng(0)
        shifted_null = rng.normal(loc=0.6, scale=0.04, size=(1, 1000))
        z, p, k, n_valid = perm_z_p(np.array([0.2]), shifted_null)
        assert z[0] < -8.0
        assert p[0] < 0.005
        assert k[0] == 0
        assert n_valid[0] == 1000

        # Non-finite r_obs must give NaN, never 1/(n+1)
        z_nan, p_nan, k_nan, _ = perm_z_p(np.array([np.nan]), shifted_null)
        assert np.isnan(z_nan[0])
        assert np.isnan(p_nan[0])
        assert k_nan[0] == 0

        # ±inf in null must not push p > 1
        inf_null = np.concatenate([np.full(5, np.inf), rng.normal(size=20)])[None, :]
        _, p_inf, _, n_val = perm_z_p(np.array([0.0]), inf_null)
        assert n_val[0] == 20
        assert 0.0 < p_inf[0] <= 1.0

    def test_stratified_fractional_single_group_stratum_has_zero_leakage(self):
        rng = np.random.default_rng(7)
        n_b = 10
        # Stratum 0 has molecules ONLY in group b (fractional counts)
        x = rng.uniform(0.5, 5.0, size=(n_b, 2))
        counts = sp.csr_matrix(np.vstack([np.zeros((5, 2)), x]))
        labels = np.array([False] * 5 + [True] * n_b)
        codes = np.zeros(5 + n_b, dtype=np.int64)
        design = stratified_design(counts, np.array([0, 0]), codes)
        delta, n_st, n_c = stratified_delta(labels, design)
        assert np.isnan(delta).all()
        assert int(n_st[0]) == 0
        assert int(n_c[0]) == 0
        chi = stratified_chi2(labels[None, :], design)
        assert float(chi[0, 0]) == 0.0

    def test_within_stratum_permutations_large_codes_no_leakage_and_nan_t_obs(self):
        codes = np.array([10**16, 10**16, 10**16, 10**16 + 1, 10**16 + 1], dtype=np.int64)
        labels = np.array([True, False, False, True, False])
        draws = _within_stratum_permutations(codes, labels, 200, np.random.default_rng(0))
        assert (draws[:, :3].sum(axis=1) == 1).all()
        assert (draws[:, 3:].sum(axis=1) == 1).all()
        # Must not collapse to the identity permutation
        assert len(np.unique(draws[:, :3], axis=0)) == 3

        def stat(d, _data):
            return np.vstack([d[:, 0].astype(float), d[:, 3].astype(float)])

        p = stratified_permutation_p(
            stat, None, np.array([np.nan, 1.0]), codes, labels,
            n_perms=50, rng=np.random.default_rng(0),
        )
        assert np.isnan(p[0])
        assert 0.0 < p[1] <= 1.0
        with pytest.raises(ValueError, match="n_perms"):
            stratified_permutation_p(stat, None, np.array([1.0, 1.0]), codes, labels, n_perms=-1, rng=np.random.default_rng(0))

    def test_cell_shuffle_conditions_on_finite_overlap_and_handles_nan_clusters(self):
        rng = np.random.default_rng(0)
        n = 200
        arr = np.full((n, 2), np.nan)
        arr[:60, 0] = rng.normal(size=60)
        arr[:60, 1] = rng.normal(size=60)
        cells = [f"c{i}" for i in range(n)]
        fm = pd.DataFrame(arr, index=cells, columns=["F0", "F1"])
        cl = pd.Series(["A"] * 180 + [np.nan] * 20, index=cells)
        null = cell_shuffle_perm_null_cluster_aware(
            fm, pair_keys=[("F0", "F1")], cluster_labels=cl,
            n_perms=100, rng=np.random.default_rng(1), min_shared=30,
        )
        assert np.isfinite(null).all()

        # Empty matrix returns NaN cleanly without IndexError
        empty_fm = pd.DataFrame(index=cells)
        out = cell_shuffle_perm_null_cluster_aware(
            empty_fm, pair_keys=[("A", "B")], cluster_labels=None,
            n_perms=10, rng=np.random.default_rng(0),
        )
        assert out.shape == (1, 10)
        assert np.isnan(out).all()

    def test_multinomial_null_accepts_sparse_matrix(self):
        rng = np.random.default_rng(0)
        X = sp.csr_matrix(rng.poisson(5, size=(80, 4)).astype(np.float64))
        gg = {"G0": np.array([0, 1]), "G1": np.array([2, 3])}
        dom = {"G0": 0, "G1": 0}
        out = multinomial_perm_null_cluster_aware(
            X, gene_groups=gg, dominant_idx=dom, candidates=["G0", "G1"],
            pair_keys=[("G0", "G1")], cluster_labels=None, n_perms=20,
            rng=np.random.default_rng(0), min_shared=20,
        )
        assert out.shape == (1, 20)
        assert np.isfinite(out).all()

    def test_bh_fdr_rejects_out_of_range_and_apply_bh_handles_dup_index(self):
        with pytest.raises(ValueError, match=r"between 0\.? and 1"):
            bh_fdr(np.array([0.1, 1.5]))
        with pytest.raises(ValueError, match=r"between 0\.? and 1"):
            bh_fdr(np.array([-0.01, 0.2]))
        df = pd.DataFrame(
            {
                "group_a": pd.Categorical(["A", "A", "B", "B"], categories=["A", "B", "C"]),
                "group_b": pd.Categorical(["B", "B", "C", "C"]),
                "p_value": pd.array([0.01, 0.5, pd.NA, 0.2], dtype="Float64"),
            },
            index=["g1", "g1", "g2", "g2"],
        )
        out = apply_bh_per_pair(df)
        np.testing.assert_allclose(out["p_adj"].iloc[:2], [0.02, 0.5], atol=1e-12)
        assert np.isnan(out["p_adj"].iloc[2])
        assert out["p_adj"].iloc[3] == pytest.approx(0.2)

    def test_label_permutation_delta_drops_nan(self):
        calls = iter([1.0, np.nan, 2.0, 5.0])
        out = label_permutation_delta(
            np.ones((3, 2)), np.ones((3, 2)), lambda _x: next(calls),
            n_perms=2, rng=np.random.default_rng(0),
        )
        assert out.tolist() == [3.0]


class TestAssociationNetworkUsageRegressions:
    def test_pearson_constant_non_dyadic_floats_are_nan_and_bounded(self):
        rng = np.random.default_rng(0)
        arr = np.column_stack([
            np.full(50, 0.1),
            np.full(50, 0.3),
            np.full(50, 1.0 / 3.0),
            rng.normal(size=50),
        ])
        r, _ = corr_matrix_nan_aware(arr, min_shared=10, method="pearson")
        assert np.isnan(r[:3, :]).all()
        assert np.isnan(r[:, :3]).all()
        assert r[3, 3] == pytest.approx(1.0)
        # Subset-constant column (global non-constant, constant on shared rows)
        a = np.r_[np.full(40, 0.1), np.full(10, 0.9)]
        b = np.r_[rng.normal(size=40), np.full(10, np.nan)]
        r2, _ = corr_matrix_nan_aware(np.column_stack([a, b]), min_shared=10, method="pearson")
        assert np.isnan(r2[0, 1])

    def test_fixed_pattern_corr_spearman_many_patterns_matches_public_kernel(self):
        rng = np.random.default_rng(3)
        arr = rng.normal(size=(120, 20))
        for j in range(20):
            arr[rng.choice(120, size=15, replace=False), j] = np.nan
        cache = FixedPatternCorr(np.isfinite(arr), min_shared=30, method="spearman")
        r_ref, ns_ref = corr_matrix_nan_aware(arr, min_shared=30, method="spearman")
        np.testing.assert_array_equal(cache.corr(arr), r_ref)
        np.testing.assert_array_equal(cache.ns_mat, ns_ref)

    def test_fisher_z_combine_validates_min_n_and_shape(self):
        with pytest.raises(ValueError, match="min_n >= 4"):
            fisher_z_combine([0.5, 0.6], [3, 3], min_n=3)
        with pytest.raises(ValueError, match="shape"):
            fisher_z_combine([0.5], [20, 20], min_n=10)

    def test_rbp_target_correlation_and_summarize_modules_skip_nan_clusters(self):
        rng = np.random.default_rng(0)
        cells = [f"c{i}" for i in range(80)]
        t_df = pd.DataFrame({"G1": rng.normal(size=80), "G2": rng.normal(size=80)}, index=cells)
        e_df = pd.DataFrame({"RBP1": rng.uniform(1, 5, size=80)}, index=cells)
        cl = pd.Series(["A"] * 40 + [np.nan] * 40, index=cells)
        res = rbp_target_correlation(
            target_matrix=t_df, expression_matrix=e_df, cluster_labels=cl, min_cells_per_group=10,
        )
        assert (res["n_cells"] == 40).all()
        act = summarize_modules({0: ["G1", "G2"]}, feature_matrix=t_df, cluster_labels=cl)
        assert list(act.columns) == ["cluster_A"]

    def test_label_order_unicode_and_mixed_types(self):
        assert label_order(["2", "10", "²", 1, "1"]) == ["1", "2", "10", "²"]

    def test_network_guards_nan_significant_orientation_and_leiden_validation(self):
        scored_a = pd.DataFrame({
            "feature1": ["A", "B"], "feature2": ["B", "C"],
            "r_obs": [0.5, 0.4], "z_score": [4.0, 4.0],
            "p_value_perm": [0.001, 0.001], "significant": [np.nan, True],
        })
        edges, nodes = build_network(scored_a)
        assert len(edges) == 1
        assert nodes == ["B", "C"]

        scored_b = pd.DataFrame({
            "feature1": ["C", "B"], "feature2": ["B", "A"],
            "r_obs": [0.4, 0.5], "z_score": [4.0, 4.0],
            "p_value_perm": [0.001, 0.001], "significant": [True, False],
        })
        ec = classify_edges_between_conditions(scored_a, scored_b)
        assert len(ec) == 2
        assert ec.loc[ec["feature1"] == "B", "classification"].iloc[0] == "conserved"

        assert build_symmetric_pair_set(
            pd.DataFrame({"A": [1.0, np.inf, 2.0], "B": [1.0, 2.0, 3.0]}, index=["c0", "c1", "c2"]),
            ["c0", "c1", "c2"], ["c0", "c1", "c2"], min_shared=3,
        ) == set()
        assert score_pair_set(
            pd.DataFrame({"A": [1.0, 2.0], "B": [2.0, 3.0]}),
            null=lambda **_kw: np.zeros((0, 10)), pair_set=set(),
        ).empty
        with pytest.raises(ValueError, match="max_features"):
            select_candidate_features(
                pd.DataFrame({"classification": ["overdispersed_global"], "n_converged_groups": [1], "rho_max": [0.2]}, index=["G1"]),
                var_names=pd.Index(["G1"]), max_features=-1,
            )

        pytest.importorskip("leidenalg")
        bad_edges = pd.DataFrame({"feature1": ["A"], "feature2": ["MISSING"], "weight": [1.0]})
        with pytest.raises(ValueError, match="absent"):
            detect_leiden_modules(bad_edges, ["A", "B"])
        self_loop = pd.DataFrame({"feature1": ["A"], "feature2": ["A"], "weight": [1.0]})
        with pytest.raises(ValueError, match="self-loop"):
            detect_leiden_modules(self_loop, ["A", "B"])
        dup_edges = pd.DataFrame({"feature1": ["A", "B"], "feature2": ["B", "A"], "weight": [1.0, 1.0]})
        with pytest.raises(ValueError, match="duplicate"):
            detect_leiden_modules(dup_edges, ["A", "B"])
        neg_w = pd.DataFrame({"feature1": ["A"], "feature2": ["B"], "weight": [-1.0]})
        with pytest.raises(ValueError, match="non-negative"):
            detect_leiden_modules(neg_w, ["A", "B"])

    def test_usage_sparse_entropy_nan_guards_and_fractional_margins(self):
        X = np.array([[np.nan, 5.0, 2.0, 2.0], [0.0, 0.0, 4.0, 0.0], [3.0, 3.0, 1.0, 3.0]])
        tx = AnnData(
            X=X, obs=pd.DataFrame(index=["c0", "c1", "c2"]),
            var=pd.DataFrame({"gene_id": ["G1", "G1", "G2", "G2"]}, index=["t0", "t1", "t2", "t3"]),
        )
        gg = resolve_gene_groups(tx)
        H = isoform_entropy_per_cell_gene(tx, counts_layer=None, gene_groups=gg, min_total_count=0)
        assert np.isnan(H.loc["c0", "G1"])  # NaN count must not yield -0.0
        assert np.isnan(H.loc["c1", "G1"])  # zero total must not yield -0.0
        assert H.loc["c1", "G2"] == 0.0
        assert not np.signbit(H.loc["c1", "G2"])
        assert H.loc["c2", "G1"] == pytest.approx(math.log(2.0), abs=1e-12)

        # Negative values rejected
        tx_neg = AnnData(X=np.array([[-2.0, -2.0]]), var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["t0", "t1"]))
        with pytest.raises(ValueError, match="non-negative"):
            isoform_entropy_per_cell_gene(tx_neg, counts_layer=None, gene_groups={"G1": np.array([0, 1])})

        # Partial NaN inside a detected block keeps valid finite entries
        P = np.array([[np.nan, 0.5, 0.5], [0.0, 0.0, 0.0]])
        dec = nan_undetected_composition(P, {"G1": np.array([0, 1, 2])})
        assert np.isnan(dec[0, 0])
        assert dec[0, 1] == 0.5
        assert dec[0, 2] == 0.5
        assert np.isnan(dec[1]).all()
        # Direct sparse input accepted
        dec_sp = nan_undetected_composition(sp.csr_matrix([[0.4, 0.6], [0.0, 0.0]]), {"G1": np.array([0, 1])})
        np.testing.assert_allclose(dec_sp[0], [0.4, 0.6])
        assert np.isnan(dec_sp[1]).all()

        # Fractional EM counts < 1 margin and fraction
        tx_em = AnnData(
            X=sp.csr_matrix([[0.6, 0.0], [0.0, 0.0]]),
            obs=pd.DataFrame(index=["c0", "c1"]),
            var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["t0", "t1"]),
        )
        dom = dominant_tx_per_gene(tx_em, counts_layer=None, gene_groups={"G1": np.array([0, 1])})
        assert dom.loc["G1", "pooled_margin"] == pytest.approx(1.0)
        _, frac = dominant_fraction(tx_em, counts_layer=None, gene_groups={"G1": np.array([0, 1])}, min_total_count=0)
        assert frac.loc["c0", "G1"] == pytest.approx(1.0)
        assert np.isnan(frac.loc["c1", "G1"])

        # Coordination filter sparse fast-path parity
        rng = np.random.default_rng(0)
        tx_f = AnnData(
            X=sp.csr_matrix(rng.poisson(1.5, size=(60, 6)).astype(np.float32)),
            var=pd.DataFrame({"gene_id": ["G1", "G1", "G1", "G2", "G2", "G2"]}, index=[f"t{i}" for i in range(6)]),
        )
        kept, stats = gene_passes_coordination_filter(
            tx_f, counts_layer=None, gene_groups=resolve_gene_groups(tx_f),
            min_cells_expressed=10, min_cells_multi_isoform=5, min_cells_per_isoform=5,
        )
        assert set(kept) == {"G1", "G2"}
        assert len(stats) == 2


class TestSpatialWnnMaxentRegressions:
    def test_moran_constant_non_dyadic_and_inf_and_singleton_clusters(self):
        rng = np.random.default_rng(0)
        W = knn_spatial_weights(rng.normal(size=(80, 2)), k=6)
        x = np.full(80, 0.1)
        x[:4] = np.nan
        I, p = morans_I_permutation_p(x, W=W, n_permutations=200, rng=np.random.default_rng(0))
        assert np.isnan(I)
        assert np.isnan(p)

        x_inf = rng.normal(size=80)
        x_inf[0] = np.inf
        I2, p2 = morans_I_permutation_p(x_inf, W=W, n_permutations=50, rng=np.random.default_rng(0))
        assert np.isfinite(I2)
        assert np.isfinite(p2)

        # All singleton clusters -> no valid permutations -> p is NaN
        I3, p3 = morans_I_permutation_p(
            rng.normal(size=80), W=W, n_permutations=50,
            rng=np.random.default_rng(0), cluster_labels=np.arange(80),
        )
        assert np.isfinite(I3)
        assert np.isnan(p3)

    def test_moran_two_sided_detects_negative_within_cluster_autocorr(self):
        # Two spatial halves with distinct cluster means (+5 vs -5) give positive
        # conditional null E[I|C] >> 0, while checkerboard within each half lowers I below E[I|C].
        gx, gy = np.meshgrid(np.arange(12), np.arange(12))
        coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
        W = knn_spatial_weights(coords, k=4)
        cl = (coords[:, 0] >= 6).astype(int)
        checker = ((coords[:, 0].astype(int) + coords[:, 1].astype(int)) % 2) * 2.0 - 1.0
        x = np.where(cl == 0, -5.0, 5.0) + 1.5 * checker
        I_obs, p = morans_I_permutation_p(
            x, W=W, n_permutations=400, rng=np.random.default_rng(0),
            cluster_labels=cl, alternative="two-sided",
        )
        assert I_obs > 0.0
        assert p < 0.05

    def test_wnn_scale_invariance_large_k_duplicates_and_longdata_alignment(self):
        # 1. Scale invariance: two modalities encoding identical clusters at 0.02 vs 0.25 spread
        rng = np.random.default_rng(0)
        n = 100
        centers = np.vstack([np.tile([1.0, 0.0, 0.0, 0.0], (n // 2, 1)), np.tile([0.0, 1.0, 0.0, 0.0], (n // 2, 1))])
        emb_tight = centers + rng.normal(scale=0.02, size=(n, 4))
        emb_wide = centers + rng.normal(scale=0.25, size=(n, 4))
        w = WeightedNearestNeighbors([emb_tight, emb_wide], n_neighbors=10, n_neighbors_inner=30, n_neighbors_bw=10).fit()
        assert 0.45 < float(w.weights[0].mean()) < 0.55
        assert float(w.connectivities.max()) <= 1.0 + 1e-12

        # 2. K >= 2 * n_bw - 1 (previously made Jaccard denominator negative!)
        e1 = rng.normal(size=(120, 6))
        e2 = rng.normal(size=(120, 6))
        w_big = WeightedNearestNeighbors([e1, e2], n_neighbors=40, n_neighbors_inner=60, n_neighbors_bw=20).fit()
        assert np.isfinite(w_big.connectivities.data).all()
        assert float(w_big.connectivities.max()) <= 1.0 + 1e-12

        # 3. Duplicate cells (distance == 0) do not crash or drop neighbours
        e_dup = rng.normal(size=(60, 5))
        e_dup[:15] = e_dup[0]
        w_dup = WeightedNearestNeighbors([e_dup, rng.normal(size=(60, 5))], n_neighbors=10, n_neighbors_inner=25, n_neighbors_bw=8).fit()
        assert np.all(np.diff(w_dup.connectivities.indptr) == 10)
        assert np.isfinite(w_dup.connectivities.data).all()

        # 4. tl.wnn rejects duplicate modalities and misaligned obs_names
        cells = [f"c{i}" for i in range(40)]
        a = AnnData(X=np.ones((40, 5), dtype=np.float32), obs=pd.DataFrame(index=cells))
        b = AnnData(X=np.ones((40, 5), dtype=np.float32), obs=pd.DataFrame(index=cells))
        a.obsm["X_pca"] = rng.normal(size=(40, 5))
        b.obsm["X_pca"] = rng.normal(size=(40, 5))
        ld = LongData({"gene": a, "transcript": b})
        with pytest.raises(ValueError, match="distinct"):
            tl.wnn(ld, modalities=["gene", "gene"], n_neighbors=5, n_neighbors_inner=10, n_neighbors_bw=5)
        with pytest.raises(ValueError, match="rep_keys"):
            tl.wnn(ld, modalities=["gene", "transcript"], rep_keys={"gene": "X_pca"}, n_neighbors=5, n_neighbors_inner=10, n_neighbors_bw=5)
        ld.mod["transcript"].obs_names = pd.Index(cells[::-1])
        with pytest.raises(ValueError, match="obs_names"):
            tl.wnn(ld, modalities=["gene", "transcript"], n_neighbors=5, n_neighbors_inner=10, n_neighbors_bw=5)

    def test_maxent_vectorized_exact_parity_and_non_ascii_nan(self):
        rng = np.random.default_rng(0)
        bases = np.array(list("ACGTacgt"))
        s5 = ["".join(rng.choice(bases, 9)) for _ in range(200)] + ["cagGTAAGé", "NNNNNNNNN"]
        s3 = ["".join(rng.choice(bases, 23)) for _ in range(200)] + ["ttccaaacgaacttttgtAGggé", "N" * 23]
        np.testing.assert_array_equal(score5_batch(s5), np.array([score5(s) for s in s5]))
        np.testing.assert_array_equal(score3_batch(s3), np.array([score3(s) for s in s3]))
        assert np.isnan(score5_batch(["cagGTAAGé"])[0])
        assert np.isnan(score3_batch(["ttccaaacgaacttttgtAGggé"])[0])


class TestResolversAndResourcesRegressions:
    def test_rbp_lists_species_casing_and_attract_mouse_mgi(self):
        mouse_attract = load_rbp_list("attract_mouse")
        assert len(mouse_attract) == 27
        assert all(s[0].isupper() and s[1:].islower() for s in mouse_attract)
        for name in BUILTIN_RBP_LISTS:
            syms = load_rbp_list(name)
            assert len(syms) > 0
            if name.endswith("_mouse"):
                assert not all(s.isupper() for s in syms), f"{name} appears ALL-CAPS"
        assert resolve_rbp_list([" PTBP1 ", "PTBP1", "SRSF1"]) == ["PTBP1", "SRSF1"]
        with pytest.raises(ValueError, match="at least one"):
            resolve_rbp_list(["  ", ""])

    def test_require_layer_rejects_none_x_and_counts_gate_rejects_inf_nan_neg(self, tmp_path: Path):
        empty_x = AnnData(obs=pd.DataFrame(index=["c0"]), var=pd.DataFrame(index=["g0"]))
        with pytest.raises(ValueError, match=r"\.X is None"):
            require_layer(empty_x, None)

        for bad, match in (
            ([[1.0, np.inf]], "NaN or infinite"),
            ([[1.0, np.nan]], "NaN or infinite"),
            ([[1.0, -1.0]], "non-negative"),
        ):
            ad_bad = AnnData(X=np.array(bad, dtype=np.float64))
            with pytest.raises(ValueError, match=match):
                resolve_counts_matrix(ad_bad, None, allow_fractional=True)
            with pytest.raises(ValueError, match=match):
                resolve_counts_matrix(ad_bad, None, require_nonnegative_int=False)

        # Backed CSR AnnData works cleanly
        h5_path = tmp_path / "backed.h5ad"
        AnnData(X=sp.csr_matrix([[1.0, 2.0], [0.0, 3.0]])).write_h5ad(h5_path)
        backed = ad.read_h5ad(h5_path, backed="r")
        try:
            out_sp = resolve_counts_matrix(backed, None, sparse=True)
            assert sp.isspmatrix_csr(out_sp)
            np.testing.assert_array_equal(out_sp.toarray(), [[1.0, 2.0], [0.0, 3.0]])
            np.testing.assert_array_equal(dense_matrix(backed.X), [[1.0, 2.0], [0.0, 3.0]])
        finally:
            backed.file.close()

    def test_gene_id_handling_omits_unannotated_groups_and_rejects_missing_mapping(self):
        tx = AnnData(
            X=np.ones((2, 4), dtype=np.float32),
            obs=pd.DataFrame(index=["c0", "c1"]),
            var=pd.DataFrame({"gene_id": pd.Categorical(["G1", np.nan, "", "G2"])}, index=["t0", "t1", "t2", "t3"]),
        )
        # resolve_gene_groups skips NaN/blank rows instead of inventing a "nan"/"" mega-gene
        gg = resolve_gene_groups(tx)
        assert list(gg.keys()) == ["G1", "G2"]
        assert gg["G1"].tolist() == [0]
        assert gg["G2"].tolist() == [3]
        # resolve_tx_gene_mapping (1:1 full mapping) fails fast on missing gene_id
        ld = LongData({"gene": AnnData(X=np.ones((2, 2), dtype=np.float32), obs=pd.DataFrame(index=["c0", "c1"]), var=pd.DataFrame(index=["G1", "G2"])), "transcript": tx})
        with pytest.raises(ValueError, match="gene_id"):
            resolve_tx_gene_mapping(ld)

    def test_resolve_obs_groups_without_gene_modality_and_group_pairs_guards(self):
        tx = AnnData(X=np.ones((3, 2), dtype=np.float32), obs=pd.DataFrame(index=["c0", "c1", "c2"]))
        ld = LongData({"transcript": tx})
        with pytest.raises(ValueError, match="groupby='missing' not found"):
            resolve_obs_groups(ld, "missing", modality="transcript")

        assert resolve_group_pairs(pd.Series(["A", "B", np.nan, pd.NA])) == [("A", "B")]
        assert resolve_group_pairs([0, 1, 2], reference=0) == [("0", "1"), ("0", "2")]
        with pytest.raises(ValueError, match="≥2 groups"):
            resolve_group_pairs(["A", "A"])
        with pytest.raises(ValueError, match="self-comparison"):
            resolve_group_pairs(["A", "B"], contrasts=[("A", "A")])
        with pytest.raises(ValueError, match="duplicate"):
            resolve_group_pairs(["A", "B"], contrasts=[("A", "B"), ("A", "B")])
        with pytest.raises(ValueError, match="non-empty"):
            resolve_group_pairs(["A", "B"], contrasts=[])

    def test_dense_matrix_copy_dense_subframe_dedup_and_backed_unsorted(self, tmp_path: Path):
        raw = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        copied = dense_matrix(raw)
        assert not np.shares_memory(raw, copied)

        h5_path = tmp_path / "backed_dense.h5ad"
        AnnData(
            X=raw, obs=pd.DataFrame(index=["c0", "c1"]), var=pd.DataFrame(index=["G0", "G1", "G2"]),
        ).write_h5ad(h5_path)
        backed = ad.read_h5ad(h5_path, backed="r")
        try:
            df = dense_subframe(backed, backed.X, ["G2", "G0", "G2", "MISSING"])
            assert list(df.columns) == ["G2", "G0"]
            np.testing.assert_array_equal(df.to_numpy(), [[3.0, 1.0], [6.0, 4.0]])
        finally:
            backed.file.close()

    def test_mirror_obsm_alignment_edge_table_guards_and_uns_payload(self):
        a = AnnData(X=np.ones((3, 2), dtype=np.float32), obs=pd.DataFrame(index=["c0", "c1", "c2"]))
        b = AnnData(X=np.ones((3, 2), dtype=np.float32), obs=pd.DataFrame(index=["c0", "c1", "c2"]))
        a.obsm["spatial"] = np.arange(6, dtype=float).reshape(3, 2)
        ld = LongData({"gene": a, "transcript": b})
        ld.mod["transcript"].obs_names = pd.Index(["c2", "c1", "c0"])
        with pytest.raises(ValueError, match="align"):
            mirror_obsm(ld, "spatial")
        assert "spatial" not in ld.mod["transcript"].obsm

        ad_v = AnnData(X=np.ones((2, 3), dtype=np.float32), var=pd.DataFrame(index=["A", "B", "C"]))
        with pytest.raises(ValueError, match="duplicate"):
            edge_table_to_varp(ad_v, edges=pd.DataFrame({"feature1": ["A", "B"], "feature2": ["B", "A"], "weight": [1.0, 1.0]}), key="net")
        with pytest.raises(ValueError, match="weight_col"):
            edge_table_to_varp(ad_v, edges=pd.DataFrame({"feature1": ["A"], "feature2": ["B"]}), key="net", weight_col="missing")
        with pytest.raises(ValueError, match="NaN or infinite"):
            edge_table_to_varp(ad_v, edges=pd.DataFrame({"feature1": ["A"], "feature2": ["B"], "weight": [np.nan]}), key="net")

        write_uns_payload(a, "demo", params={"types": ("SE", "RI"), "path": Path("/tmp/x")}, tables={"results": pd.DataFrame({"x": [1]})})
        assert a.uns["demo"]["params"]["types"] == ["SE", "RI"]
        assert a.uns["demo"]["params"]["path"] == "/tmp/x"
        a.uns["not_payload"] = {"foo": 1}
        with pytest.raises(ValueError, match="not an scLR payload"):
            read_uns_payload(ld, "not_payload")
