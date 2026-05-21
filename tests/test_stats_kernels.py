"""Unit tests for the private ``sclr._stats`` kernels.

These exercise the math directly without going through any public
tool. A failure here usually means a public tool will misbehave; the
suite is the foundation layer for every higher-level statistical
test in scLR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sclr._stats._beta_binomial import bb_lrt_pooled_vs_split, fit_bb_nll
from sclr._stats._contingency import (
    fisher_chi2_dispatch,
    topk_or_active_pool,
)
from sclr._stats._coverage import gene_passes_coordination_filter
from sclr._stats._correlation import (
    fisher_z_combine,
    pairwise_spearman_nan_aware,
    spearman_per_group,
)
from sclr._stats._dm import (
    dm_lrt_overdispersion,
    dm_lrt_pooled_vs_split,
    fit_dm_minka,
    rho_only,
)
from sclr._stats._fdr import apply_bh_per_pair, bh_fdr
from sclr._stats._network import (
    build_network,
    build_symmetric_pair_set,
    classify_edges_between_conditions,
    jaccard_overlap_modules,
    select_candidate_features,
    summarize_modules,
)
from sclr._stats._permutation import (
    label_permutation_delta,
    multinomial_perm_null_cluster_aware,
    perm_p_with_clopper_pearson_upper,
)
from sclr._stats._topology import (
    dominant_fraction_matrix,
    dominant_tx_per_gene,
    is_dominant_switched,
    isoform_entropy_per_cell_gene,
    jsd_squared,
)


class TestFDR:
    def test_bh_basic(self):
        out = bh_fdr(np.array([0.01, 0.02, 0.5, 0.001]))
        # BH monotone-non-decreasing in sorted order
        order = np.argsort([0.01, 0.02, 0.5, 0.001])
        sorted_out = out[order]
        assert np.all(np.diff(sorted_out) >= -1e-12)
        assert np.all(out <= 1.0)

    def test_bh_nan_passthrough(self):
        out = bh_fdr(np.array([0.01, np.nan, 0.2]))
        assert np.isnan(out[1])
        assert not np.isnan(out[0])

    def test_bh_mask_restricts(self):
        # Without mask, three tests get corrected together (BH n=3).
        # With a smaller mask, only the unmasked rows participate.
        out_all = bh_fdr(np.array([0.005, 0.04, 0.04]))
        # BH for n=3 sorted ascending [0.005, 0.04, 0.04]:
        #   ranks 1, 2, 3 → adj = 0.015, 0.06, 0.04 → cumulative_min from right = 0.015, 0.04, 0.04
        assert out_all[0] == pytest.approx(0.015, rel=1e-9)
        # Mask out the 0.005 row; remaining two tests are corrected at n=2.
        out_masked = bh_fdr(
            np.array([0.005, 0.04, 0.04]),
            mask=np.array([False, True, True]),
        )
        assert np.isnan(out_masked[0])
        # n=2: adj[0] = 0.04*2/1 = 0.08 (capped 0.08), adj[1] = 0.04*2/2 = 0.04 → cmin = 0.04, 0.04
        assert out_masked[1] == pytest.approx(0.04, rel=1e-9)
        assert out_masked[2] == pytest.approx(0.04, rel=1e-9)

    def test_apply_bh_per_pair(self):
        df = pd.DataFrame({
            "group_a": ["A", "A", "B", "B"],
            "group_b": ["B", "B", "C", "C"],
            "p_value": [0.01, 0.5, 0.01, 0.5],
        })
        out = apply_bh_per_pair(df, p_col="p_value", pair_cols=("group_a", "group_b"))
        # Each pair has 2 tests so BH = p * 2 / rank (rank 1 → p*2; rank 2 → p)
        # Each pair's BH should monotone
        for _, sub in out.groupby(["group_a", "group_b"]):
            assert sub["p_adj"].isna().sum() == 0


class TestDM:
    def test_fit_on_pure_multinomial(self):
        """Multinomial data: α should grow without settling, but log-
        likelihood should plateau → converged=True. ρ → 0."""
        rng = np.random.default_rng(0)
        p = np.array([0.5, 0.3, 0.2])
        counts = np.array([rng.multinomial(20, p) for _ in range(200)], dtype=float)
        alpha, conv = fit_dm_minka(counts)
        assert conv
        rho = 1.0 / (1.0 + alpha.sum())
        assert rho < 0.05  # essentially Multinomial

    def test_fit_on_dm(self):
        rng = np.random.default_rng(0)
        alpha_true = np.array([5.0, 3.0, 2.0])  # rho ≈ 0.091
        counts = []
        for _ in range(200):
            p = rng.dirichlet(alpha_true)
            counts.append(rng.multinomial(20, p))
        counts = np.array(counts, dtype=float)
        alpha, conv = fit_dm_minka(counts)
        assert conv
        rho = 1.0 / (1.0 + alpha.sum())
        assert 0.05 < rho < 0.15

    def test_lrt_rejects_dm_against_multi(self):
        rng = np.random.default_rng(0)
        alpha_true = np.array([5.0, 3.0, 2.0])
        counts = np.array(
            [rng.multinomial(20, rng.dirichlet(alpha_true)) for _ in range(150)],
            dtype=float,
        )
        res = dm_lrt_overdispersion(counts, min_cells=20)
        assert res is not None and res["p_value"] < 1e-10

    def test_lrt_does_not_reject_multinomial(self):
        rng = np.random.default_rng(0)
        counts = np.array(
            [rng.multinomial(20, [0.5, 0.3, 0.2]) for _ in range(150)],
            dtype=float,
        )
        res = dm_lrt_overdispersion(counts, min_cells=20)
        assert res["p_value"] > 0.5

    def test_pooled_vs_split_distinguishes_compositions(self):
        rng = np.random.default_rng(0)
        ca = np.array([rng.multinomial(20, [0.5, 0.3, 0.2]) for _ in range(100)], dtype=float)
        cb = np.array([rng.multinomial(20, [0.5, 0.3, 0.2]) for _ in range(100)], dtype=float)
        cc = np.array([rng.multinomial(20, [0.1, 0.3, 0.6]) for _ in range(100)], dtype=float)
        res_same = dm_lrt_pooled_vs_split(ca, cb)
        res_diff = dm_lrt_pooled_vs_split(ca, cc)
        assert res_same["p_value"] > 0.1
        assert res_diff["p_value"] < 1e-20

    def test_rho_only_returns_none_on_small_input(self):
        assert rho_only(np.zeros((2, 3)), min_cells=10) is None


class TestBetaBinomial:
    def test_pooled_vs_split_distinguishes(self):
        rng = np.random.default_rng(0)
        n_a = np.full(100, 20.0)
        n_b = np.full(100, 20.0)
        k_a = rng.binomial(20, 0.3, 100).astype(float)
        k_b = rng.binomial(20, 0.6, 100).astype(float)
        stat = bb_lrt_pooled_vs_split(k_a, n_a, k_b, n_b)
        assert stat is not None and stat > 10

    def test_pooled_vs_split_none_on_thin_input(self):
        # 1 cell each side ⇒ skipped
        assert bb_lrt_pooled_vs_split(
            np.array([1.0]), np.array([2.0]),
            np.array([1.0]), np.array([2.0]),
        ) is None


class TestCorrelation:
    def test_pairwise_nan_aware(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "g1": rng.normal(size=80),
            "g2": rng.normal(size=80),
        })
        df.iloc[5:25, 0] = np.nan
        out = pairwise_spearman_nan_aware(df, ["g1", "g2"], min_shared=30)
        assert out.shape[0] == 1
        assert out.iloc[0]["n_shared_cells"] == 60

    def test_pairwise_min_shared_drops(self):
        df = pd.DataFrame({"g1": [1.0, 2, np.nan], "g2": [3, 4, 5.0]})
        out = pairwise_spearman_nan_aware(df, ["g1", "g2"], min_shared=10)
        assert out.empty

    def test_fisher_z_combine(self):
        r, p, n = fisher_z_combine([0.3, 0.4], [100, 100], min_n=20)
        assert 0.3 < r < 0.4
        assert n == 2
        assert p < 0.001

    def test_fisher_z_combine_no_input(self):
        r, p, n = fisher_z_combine([], [], min_n=20)
        assert n == 0


class TestPermutation:
    def test_clopper_pearson_zero_extreme(self):
        # Observed = +5, null is ~N(0, 1), n_perms=200 → k=0
        rng = np.random.default_rng(0)
        null = rng.normal(0, 1, 200)
        z, p_point, p_upper, k, nv = perm_p_with_clopper_pearson_upper(
            5.0, null,
        )
        assert k == 0
        # CP upper bound for binomial(0, 200) at 97.5% is ≈ 0.018
        assert 0.01 < p_upper < 0.03

    def test_clopper_pearson_under_small_null(self):
        # Fewer than 10 valid null draws ⇒ NaN
        out = perm_p_with_clopper_pearson_upper(1.0, np.array([0.1, 0.2, np.nan]))
        assert np.isnan(out[0])
        assert out[3] == 0

    def test_label_permutation_paired_seed(self):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        ca = np.ones((20, 3))
        cb = np.ones((20, 3)) * 2
        fn = lambda c: float(c.sum())
        out1 = label_permutation_delta(ca, cb, fn, n_perms=10, rng=rng1, min_per_side=5)
        out2 = label_permutation_delta(ca, cb, fn, n_perms=10, rng=rng2, min_per_side=5)
        assert np.allclose(out1, out2)


class TestContingency:
    def test_topk_pools_rest(self):
        counts = np.array([[100, 50, 5, 2, 0], [80, 60, 10, 1, 0]])
        table, kept = topk_or_active_pool(counts, top_k=3)
        # 3 cols + 1 'other' = 4 cols
        assert table.shape == (2, 4)
        assert len(kept) == 3

    def test_topk_drops_zero_active(self):
        counts = np.array([[10, 5, 0], [8, 6, 0]])
        table, kept = topk_or_active_pool(counts, top_k=None)
        assert table.shape == (2, 2)

    def test_fisher_chi2_dispatch_2x2(self):
        stat, p, m = fisher_chi2_dispatch(np.array([[10, 0], [0, 10]]))
        assert m == "fisher"
        assert p < 1e-4

    def test_dispatch_raises_on_degenerate(self):
        with pytest.raises(Exception):
            fisher_chi2_dispatch(np.array([[0, 0], [5, 5]]))


class TestTopology:
    def test_jsd_zero_for_identical(self):
        p = np.array([0.5, 0.5])
        assert jsd_squared(p, p) == pytest.approx(0.0, abs=1e-12)

    def test_jsd_positive(self):
        assert jsd_squared(np.array([0.9, 0.1]), np.array([0.1, 0.9])) > 0

    def test_jsd_rejects_unnormalized(self):
        with pytest.raises(ValueError):
            jsd_squared(np.array([0.6, 0.6]), np.array([0.5, 0.5]))

    def test_is_dominant_switched(self):
        sw, a, b = is_dominant_switched(np.array([0.6, 0.4]), np.array([0.3, 0.7]))
        assert sw
        assert a == 0 and b == 1


class TestNetwork:
    def test_classify_edges_5_classes(self):
        a = pd.DataFrame({
            "feature1": ["A", "A", "B", "C", "D"],
            "feature2": ["B", "C", "C", "D", "E"],
            "r_obs": [0.5, -0.3, 0.4, 0.0, 0.1],
            "z_score": [4.5, -3.5, 2.0, 0.5, 1.0],
            "p_value_perm": [0.001, 0.002, 0.05, 0.5, 0.3],
            "p_value_perm_upper": [0.005, 0.008, 0.1, 0.6, 0.4],
            "significant": [True, True, False, False, False],
        })
        b = a.copy()
        b["r_obs"] = [0.5, 0.3, 0.4, 0.1, 0.1]
        b["significant"] = [True, True, False, True, False]
        ec, ut = classify_edges_between_conditions(
            a, b, group_a_name="X", group_b_name="Y",
        )
        counts = ec["classification"].value_counts().to_dict()
        # AB: sig both, same sign → conserved
        # AC: sig both, opposite sign → rewired
        # BC: ns both → ns_in_both
        # CD: gained in B (sig only in B)
        # DE: ns both
        assert counts.get("conserved", 0) == 1
        assert counts.get("rewired", 0) == 1
        assert counts.get("gained", 0) == 1
        assert ut.empty  # all pairs scored in both

    def test_jaccard_overlap(self):
        mods_a = {0: ["X", "Y", "Z"], 1: ["A", "B"]}
        mods_b = {0: ["X", "Y"], 1: ["A", "B", "C"]}
        jac = jaccard_overlap_modules(mods_a, mods_b)
        assert jac.shape == (2, 2)
        # M0_A ∩ M0_B = {X, Y}; ∪ = {X, Y, Z} → Jaccard = 2/3
        assert jac.iloc[0, 0] == pytest.approx(2 / 3, rel=1e-3)


class TestCoverageGate:
    def test_filters_low_multi_isoform(self):
        from anndata import AnnData
        import scipy.sparse as sp
        rng = np.random.default_rng(0)
        # 60 cells × 6 transcripts split between two genes
        X = sp.csr_matrix(
            (rng.poisson(2, size=(60, 6))).astype(np.int64)
        )
        var = pd.DataFrame(
            {"gene_id": ["G1"] * 3 + ["G2"] * 3},
            index=[f"t{i}" for i in range(6)],
        )
        obs = pd.DataFrame(index=[f"c{i}" for i in range(60)])
        tx = AnnData(X=X, obs=obs, var=var)
        gene_groups = {
            "G1": np.array([0, 1, 2]),
            "G2": np.array([3, 4, 5]),
        }
        kept, stats = gene_passes_coordination_filter(
            tx, counts_layer=None, gene_groups=gene_groups,
            min_cells_expressed=10, min_cells_multi_isoform=5,
            min_cells_per_isoform=5, min_isoforms_with_enough_cells=2,
        )
        # With poisson(2) on 60 cells, both genes should pass.
        assert set(kept) == {"G1", "G2"}
        assert stats.shape[0] == 2
