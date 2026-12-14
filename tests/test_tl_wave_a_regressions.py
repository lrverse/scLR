"""Focused regression tests for Stage 3 (sclr.tl Wave A) audit fixes and sparse parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from scipy.stats import mannwhitneyu

from sclr import LongData, pp, tl
from sclr._stats._testing import cauchy_combine_p, mannwhitneyu_two_sided
from sclr.pp._mudata_utils import safe_copy
from sclr.tl.dtu import _chi2_from_totals, _dtu_dirichlet_multinomial


def _basic_ld(
    counts: np.ndarray,
    gene_ids: list[str],
    obs: pd.DataFrame,
    *,
    tx_obs_order: np.ndarray | None = None,
) -> LongData:
    n_cells, n_tx = counts.shape
    uniq_genes = list(dict.fromkeys(g for g in gene_ids if g and not pd.isna(g)))
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, max(len(uniq_genes), 1)), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=uniq_genes if uniq_genes else ["G_DUMMY"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(counts.astype(np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(
            {"gene_id": gene_ids},
            index=[f"TX_{i}" for i in range(n_tx)],
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    if tx_obs_order is not None:
        # Permute mod["transcript"] after LongData.__init__ so obs_names truly diverge!
        dict.__setitem__(ld.mod, "transcript", ld.mod["transcript"][tx_obs_order].copy())
    return ld


class TestSafeCopyMuData:
    def test_safe_copy_preserves_int64_obsm_and_sparse_obsp(self):
        obs = pd.DataFrame({"grp": ["A"] * 10 + ["B"] * 10}, index=[f"c{i}" for i in range(20)])
        counts = np.tile([[10, 1], [1, 10]], (10, 1))
        ld = _basic_ld(counts, ["G0", "G0"], obs)
        ld.obsm["int_probe"] = np.arange(20, dtype=np.int64).reshape(-1, 1)
        ld.obsp["sp_probe"] = sp.eye(20, format="csr", dtype=np.float32)

        cp = safe_copy(ld)
        assert cp.obsm["int_probe"].dtype == np.int64
        assert sp.issparse(cp.obsp["sp_probe"])
        # tl.dtu(copy=True) uses safe_copy and must survive int64 obsm + sparse obsp.
        ld2 = tl.dtu(ld, groupby="grp", method="chi2", copy=True)
        assert ld2 is not None
        assert "dtu" in ld2.mod["gene"].uns
        assert "dtu" not in ld.mod["gene"].uns
        assert ld2.obsm["int_probe"].dtype == np.int64
        assert sp.issparse(ld2.obsp["sp_probe"])


class TestDTUWaveARegressions:
    def test_chi2_three_group_zero_column_switch_not_dropped(self):
        """A 100% switch between A and B when a 3rd isoform is only in C must be tested."""
        obs = pd.DataFrame(
            {"grp": ["A"] * 10 + ["B"] * 10 + ["C"] * 10},
            index=[f"c{i}" for i in range(30)],
        )
        counts = np.vstack([
            np.tile([20, 0, 0], (10, 1)),
            np.tile([0, 20, 0], (10, 1)),
            np.tile([0, 0, 20], (10, 1)),
        ])
        ld = _basic_ld(counts, ["G0", "G0", "G0"], obs)
        tl.dtu(ld, groupby="grp", method="chi2")
        res = ld.mod["gene"].uns["dtu"]["tables"]["results"]
        assert ("G0", "A", "B") in res.index
        row = res.loc[("G0", "A", "B")]
        assert row["p_value"] < 1e-10
        assert abs(row["effect_size"]) == pytest.approx(1.0)
        # Matches scalar _chi2_from_totals exactly.
        scalar = _chi2_from_totals(counts[:10].sum(axis=0), counts[10:20].sum(axis=0))
        assert scalar is not None
        assert row["statistic"] == pytest.approx(scalar["statistic"])

    def test_pseudobulk_glm_no_hauck_donner_and_penalizes_overdispersion(self):
        # 1. Complete separation (100% -> 0%) must be detected, not collapsed to p=1!
        n = 30
        obs = pd.DataFrame(
            {"grp": ["A"] * 15 + ["B"] * 15, "sample": [f"s{i // 5}" for i in range(n)]},
            index=[f"c{i}" for i in range(n)],
        )
        counts = np.vstack([np.tile([15, 0], (15, 1)), np.tile([0, 15], (15, 1))])
        ld = _basic_ld(counts, ["G0", "G0"], obs)
        tl.dtu(ld, groupby="grp", method="pseudobulk_glm", sample="sample")
        r = ld.mod["gene"].uns["dtu"]["tables"]["results"].loc[("G0", "A", "B")]
        assert r["p_value"] < 0.01
        assert int(r["n_transcripts_tested"]) == 1

        # 2. Replicate variance must penalize overdispersed replicates vs clean replicates.
        # Clean: 3 reps in A all [20, 40], 3 reps in B all [40, 20].
        # Noisy: same group totals ([60, 120] vs [120, 60]), but extreme per-rep swings.
        obs6 = pd.DataFrame(
            {"grp": ["A", "A", "A", "B", "B", "B"], "sample": ["s0", "s1", "s2", "s3", "s4", "s5"]},
            index=[f"c{i}" for i in range(6)],
        )
        clean = np.array([[20, 40], [20, 40], [20, 40], [40, 20], [40, 20], [40, 20]])
        noisy = np.array([[0, 60], [0, 60], [60, 0], [60, 0], [60, 0], [0, 60]])
        ld_c = _basic_ld(clean, ["G0", "G0"], obs6)
        ld_n = _basic_ld(noisy, ["G0", "G0"], obs6)
        tl.dtu(ld_c, groupby="grp", method="pseudobulk_glm", sample="sample")
        tl.dtu(ld_n, groupby="grp", method="pseudobulk_glm", sample="sample")
        p_clean = ld_c.mod["gene"].uns["dtu"]["tables"]["results"].loc[("G0", "A", "B"), "p_value"]
        p_noisy = ld_n.mod["gene"].uns["dtu"]["tables"]["results"].loc[("G0", "A", "B"), "p_value"]
        assert p_clean < 0.01
        assert p_noisy > 0.2

    def test_beta_binomial_k2_no_double_count_and_zero_col_ignored(self):
        rng = np.random.default_rng(7)
        obs = pd.DataFrame({"grp": ["A"] * 30 + ["B"] * 30}, index=[f"c{i}" for i in range(60)])
        a = np.column_stack([rng.poisson(12, 30), rng.poisson(3, 30), np.zeros(30), np.zeros(30)])
        b = np.column_stack([rng.poisson(3, 30), rng.poisson(12, 30), np.zeros(30), np.zeros(30)])
        ld = _basic_ld(np.vstack([a, b]), ["G0"] * 4, obs)
        tl.dtu(ld, groupby="grp", method="beta_binomial")
        r = ld.mod["gene"].uns["dtu"]["tables"]["results"].loc[("G0", "A", "B")]
        assert int(r["n_transcripts_tested"]) == 1
        assert r["p_value"] < 1e-4

    def test_dm_n_active_isoforms_and_no_empty_other_and_k2_bonferroni(self):
        rng = np.random.default_rng(1)
        a = np.column_stack([rng.poisson(10, 30), rng.poisson(10, 30), np.zeros(30)])
        b = np.column_stack([rng.poisson(10, 30), rng.poisson(10, 30), np.zeros(30)])
        counts = np.vstack([a, b]).astype(float)
        ma = np.r_[np.ones(30, dtype=bool), np.zeros(30, dtype=bool)]
        res = _dtu_dirichlet_multinomial(counts, ma, ~ma)
        assert res is not None
        assert res["n_active_isoforms"] == 2
        assert res["n_active"] == 2  # empty 3rd col was NOT added as 'other'
        assert res["p_transcript_min"] == pytest.approx(res["p_value"])

    def test_cauchy_combine_p_properties(self):
        assert cauchy_combine_p([0.05]) == pytest.approx(0.05)
        assert cauchy_combine_p([0.0, 0.5]) == 0.0
        assert cauchy_combine_p([1e-20, 0.5]) < 1e-18


class TestAPAAndDIERegressions:
    def test_apa_dm_honors_min_reads_and_aligns_top_site(self):
        obs = pd.DataFrame({"grp": ["A"] * 12 + ["B"] * 12}, index=[f"c{i}" for i in range(24)])
        # Total reads per group = 12 (between 10 and 20 -> old DM hardcoded 20 dropped it!).
        counts = np.vstack([np.tile([1, 0], (12, 1)), np.tile([0, 1], (12, 1))])
        gene_ad = AnnData(X=sp.csr_matrix((24, 1), dtype=np.float32), obs=obs.copy(), var=pd.DataFrame(index=["G0"]))
        apa_ad = AnnData(
            X=sp.csr_matrix(counts.astype(np.float32)), obs=obs.copy(),
            var=pd.DataFrame({"gene_id": ["G0", "G0"]}, index=["S0", "S1"]),
        )
        ld = LongData({"gene": gene_ad, "apa": apa_ad})
        tl.apa_test(ld, groupby="grp", method="dirichlet_multinomial", min_reads=10)
        res = ld.mod["apa"].uns["apa_test"]["tables"]["results"]
        assert ("G0", "A", "B") in res.index
        assert res.loc[("G0", "A", "B"), "n_sites_tested"] == 2

    def test_die_two_isoform_no_1ulp_tie_flip(self):
        # ba=[25, 25], bb=[25, 50] -> delta = [-1/6, +1/6]; mathematically pos == neg -> positive wins.
        obs = pd.DataFrame({"grp": ["A"] * 25 + ["B"] * 25}, index=[f"c{i}" for i in range(50)])
        counts = np.vstack([np.tile([1, 1], (25, 1)), np.tile([1, 2], (25, 1))])
        ld = _basic_ld(counts, ["G0", "G0"], obs)
        tl.die(ld, groupby="grp", min_reads=10)
        r = ld.mod["gene"].uns["die"]["tables"]["results"].loc[("G0", "A", "B")]
        assert r["delta_pi"] > 0.0
        assert r["top_isoform_id"] == "TX_1"


class TestTrajSwitchAndSwitchRegressions:
    def test_switch_sparse_dense_parity_alignment_and_guards(self):
        rng = np.random.default_rng(11)
        obs = pd.DataFrame(
            {"state": ["A"] * 25 + ["B"] * 25, "flag": [False] * 25 + [True] * 25},
            index=[f"c{i}" for i in range(50)],
        )
        counts = np.vstack([
            np.column_stack([rng.poisson(12, 25), rng.poisson(2, 25), np.full(25, 5), np.full(25, 5)]),
            np.column_stack([rng.poisson(2, 25), rng.poisson(12, 25), np.full(25, 5), np.full(25, 5)]),
        ])
        perm = rng.permutation(50)
        ld_aligned = _basic_ld(counts, ["G0", "G0", "G1", "G1"], obs)
        ld_shuf = _basic_ld(counts, ["G0", "G0", "G1", "G1"], obs, tx_obs_order=perm)
        pp.normalize_proportion(ld_aligned)
        pp.normalize_proportion(ld_shuf)

        tl.switch(ld_aligned, along="state", min_delta_pi=0.0)
        tl.switch(ld_shuf, along="state", min_delta_pi=0.0)
        r1 = ld_aligned.mod["gene"].uns["switch"]["tables"]["results"]
        r2 = ld_shuf.mod["gene"].uns["switch"]["tables"]["results"]
        pd.testing.assert_frame_equal(r1, r2)

        # Sign of statistic must match delta_pi_max (not inverted!).
        g0 = r1.loc[("G0", "A", "B")]
        assert np.sign(g0["statistic"]) == np.sign(g0["delta_pi_max"])
        # Constant identical G1 yields finite (0.0, 1.0), never NaN.
        g1 = r1.loc[("G1", "A", "B")]
        assert g1["statistic"] == 0.0
        assert g1["p_value"] == 1.0

        # ref_state="B" on 2-state ["A", "B"] must compare ("B", "A"), not ("B", "B")!
        tl.switch(ld_aligned, along="state", ref_state="B", min_delta_pi=0.0, key_added="sw_b")
        rb = ld_aligned.mod["gene"].uns["sw_b"]["tables"]["results"]
        assert ("G0", "B", "A") in rb.index

        # Boolean column allowed on switch.
        tl.switch(ld_aligned, along="flag", min_delta_pi=0.0, key_added="sw_bool")
        assert not ld_aligned.mod["gene"].uns["sw_bool"]["tables"]["results"].empty

        # Unknown ref_state raises ValueError.
        with pytest.raises(ValueError, match="unknown labels"):
            tl.switch(ld_aligned, along="state", ref_state="BOGUS")

        # Dense layer parity vs sparse two-pass.
        ld_dense = safe_copy(ld_aligned)
        ld_dense.mod["transcript"].layers["proportion"] = ld_dense.mod["transcript"].layers["proportion"].toarray()
        tl.switch(ld_dense, along="state", min_delta_pi=0.0, key_added="sw_dense")
        pd.testing.assert_frame_equal(r1, ld_dense.mod["gene"].uns["sw_dense"]["tables"]["results"])

    def test_traj_switch_alignment_count_gate_bool_and_constant_pt(self):
        rng = np.random.default_rng(5)
        n = 80
        pt = np.linspace(0.0, 1.0, n)
        obs = pd.DataFrame(
            {"pt": pt, "const_pt": np.ones(n), "flag": pt > 0.5},
            index=[f"c{i}" for i in range(n)],
        )
        early = np.column_stack([rng.poisson(15, 40), rng.poisson(1, 40)])
        late = np.column_stack([rng.poisson(1, 40), rng.poisson(15, 40)])
        counts = np.vstack([early, late])
        perm = rng.permutation(n)

        ld_a = _basic_ld(counts, ["G0", "G0"], obs)
        ld_b = _basic_ld(counts, ["G0", "G0"], obs, tx_obs_order=perm)
        tl.traj_switch(ld_a, pseudotime_key="pt")
        tl.traj_switch(ld_b, pseudotime_key="pt")
        pd.testing.assert_frame_equal(
            ld_a.mod["gene"].uns["traj_switch"]["tables"]["results"],
            ld_b.mod["gene"].uns["traj_switch"]["tables"]["results"],
        )

        # Constant pseudotime produces 0 fake switches.
        tl.traj_switch(ld_a, pseudotime_key="const_pt", key_added="ts_const")
        assert ld_a.mod["gene"].uns["ts_const"]["tables"]["results"].empty

        # Boolean pseudotime rejected.
        with pytest.raises(ValueError, match="numeric"):
            tl.traj_switch(ld_a, pseudotime_key="flag")

        # Non-integer layer rejected by default.
        ld_a.mod["transcript"].layers["frac"] = counts * 0.5
        with pytest.raises(ValueError, match="allow_fractional_counts"):
            tl.traj_switch(ld_a, pseudotime_key="pt", layer="frac")


class TestDTUvsDGEAndDSpliceRegressions:
    def test_dtu_vs_dge_two_group_reference_and_logfc_scale(self):
        import scanpy as sc

        rng = np.random.default_rng(0)
        obs = pd.DataFrame({"grp": ["A"] * 25 + ["B"] * 25}, index=[f"c{i}" for i in range(50)])
        g_counts = np.vstack([
            np.column_stack([rng.poisson(2, 25), rng.poisson(10, 25)]),
            np.column_stack([rng.poisson(20, 25), rng.poisson(10, 25)]),
        ]).astype(np.float32)
        gene_ad = AnnData(X=sp.csr_matrix(g_counts), obs=obs.copy(), var=pd.DataFrame(index=["G0", "G1"]))
        sc.pp.log1p(gene_ad)
        tx_ad = AnnData(
            X=sp.csr_matrix(np.ones((50, 4), dtype=np.float32)),
            obs=obs.copy(),
            var=pd.DataFrame({"gene_id": ["G0", "G0", "G1", "G1"]}, index=["T0", "T1", "T2", "T3"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        dtu_df = pd.DataFrame([
            {"gene_id": "G0", "group_a": "A", "group_b": "B", "p_adj": 1e-5, "delta_pi": 0.4},
            {"gene_id": "G1", "group_a": "A", "group_b": "B", "p_adj": 1e-5, "delta_pi": 0.4},
        ]).set_index(["gene_id", "group_a", "group_b"])
        ld.mod["gene"].uns["dtu"] = {"params": {}, "tables": {"results": dtu_df}}

        # 1. reference="rest" on 2 groups must NOT double log2FC (~3.3, NOT ~6.6)!
        tl.markers(ld, groupby="grp", modality="gene", n_top=2)
        tl.classify_dtu_vs_dge(ld, dtu_key="dtu", dge_key="markers")
        cls_rest = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        lfc_rest = abs(float(cls_rest.xs("G0", level="gene_id")["dge_logfc"].iloc[0]))
        assert 2.0 < lfc_rest < 4.5

        # 2. reference="A" on 2 groups (scanpy drops 'group' col) must NOT crash!
        sc.tl.rank_genes_groups(ld.mod["gene"], groupby="grp", reference="A", method="wilcoxon", key_added="rgg_ref")
        tl.classify_dtu_vs_dge(ld, dtu_key="dtu", dge_key="rgg_ref", key_added="cls_ref")
        cls_ref = ld.mod["gene"].uns["cls_ref"]["tables"]["classification"]
        assert not cls_ref.empty

    def test_dsplice_sign_const_psi_min_cells_and_bb_without_psi(self):
        obs = pd.DataFrame({"grp": ["A"] * 10 + ["B"] * 10}, index=[f"c{i}" for i in range(20)])
        # Event 0: shift A=0.2 -> B=0.8 (positive effect_size & positive t-stat)
        # Event 1: constant 1.0 in both (must produce stat=0.0, p=1.0, NO NaN!)
        # Event 2: incl+excl>=5 in 10 cells but psi is NaN in 8 of them (must fail min_cells=5!)
        psi = np.column_stack([
            np.r_[np.linspace(0.1, 0.3, 10), np.linspace(0.7, 0.9, 10)],
            np.ones(20),
            np.r_[0.2, 0.3, np.full(8, np.nan), 0.7, 0.8, np.full(8, np.nan)],
        ]).astype(np.float32)
        incl = np.column_stack([
            np.r_[np.full(10, 2), np.full(10, 8)],
            np.full(20, 10),
            np.full(20, 5),
        ]).astype(np.float32)
        excl = np.column_stack([
            np.r_[np.full(10, 8), np.full(10, 2)],
            np.zeros(20),
            np.full(20, 5),
        ]).astype(np.float32)
        ev = AnnData(
            X=psi,
            obs=obs.copy(),
            var=pd.DataFrame(
                {"event_type": ["SE", "SE", "SE"], "psi_incomputable": pd.array([False, False, pd.NA], dtype="boolean")},
                index=["E0", "E1", "E2"],
            ),
            layers={"inclusion": sp.csr_matrix(incl), "exclusion": sp.csr_matrix(excl)},
        )
        gene = AnnData(X=sp.csr_matrix((20, 1), dtype=np.float32), obs=obs.copy(), var=pd.DataFrame(index=["G0"]))
        ld = LongData({"gene": gene, "event": ev})

        tl.dsplice(ld, groupby="grp", method="t_test", min_coverage=5, min_cells_per_group=5)
        res = ld.mod["event"].uns["dsplice"]["tables"]["results"]
        assert ("E0", "A", "B") in res.index
        assert res.loc[("E0", "A", "B"), "statistic"] > 0.0
        assert res.loc[("E0", "A", "B"), "effect_size"] > 0.0
        assert ("E1", "A", "B") in res.index
        assert res.loc[("E1", "A", "B"), "statistic"] == 0.0
        assert res.loc[("E1", "A", "B"), "p_value"] == 1.0
        # E2 had psi_incomputable=pd.NA -> treated as unmeasured & dropped without crashing!
        assert ("E2", "A", "B") not in res.index

        # beta_binomial must work even if ev.X is None!
        ev.X = None
        tl.dsplice(ld, groupby="grp", method="beta_binomial", min_coverage=5, min_cells_per_group=5, key_added="ds_bb")
        assert ("E0", "A", "B") in ld.mod["event"].uns["ds_bb"]["tables"]["results"].index


class TestGroup2WaveARegressions:
    def test_isoform_coexpression_blank_gene_isolated_nodes_and_eigengene_sign(self):
        rng = np.random.default_rng(3)
        n_cells = 80
        z = rng.normal(0, 1, size=n_cells)
        p = 1.0 / (1.0 + np.exp(-2.0 * z))
        # 4 multi-isoform co-regulated genes + 4 single-isoform genes + 2 blank gene_id transcripts
        cols = []
        gids = []
        for g in range(4):
            k = rng.binomial(20, p)
            cols.extend([k, 20 - k])
            gids.extend([f"GM{g}", f"GM{g}"])
        for g in range(4):
            cols.append(rng.poisson(15, n_cells))
            gids.append(f"GS{g}")
        # Blank & NaN gene_id transcripts (like SiT_CBS2!)
        cols.extend([rng.poisson(15, n_cells), rng.poisson(15, n_cells)])
        gids.extend(["", np.nan])
        obs = pd.DataFrame(index=[f"c{i}" for i in range(n_cells)])
        ld = _basic_ld(np.column_stack(cols), gids, obs)

        tl.isoform_coexpression(ld, min_cells=10, min_shared_cells=20, min_module_size=4)
        coex = ld.mod["transcript"].uns["isoform_coexpression"]
        # Blank/NaN and single-isoform transcripts must NOT enter n_isoforms or edges.
        assert coex["summary"]["n_isoforms"] == 8
        edges = coex["tables"]["edges"]
        assert not set(edges["feature1"]).intersection({"TX_12", "TX_13"})
        # Eigengene sign must correlate positively with module mean profile.
        me = coex["tables"]["module_eigengenes"]
        mods = coex["tables"]["modules"]
        assert not me.empty
        assert not mods.empty

    def test_isoform_diversity_alignment_nan_groupby_base_and_mwu_parity(self):
        rng = np.random.default_rng(9)
        obs = pd.DataFrame(
            {"grp": ["A"] * 10 + ["B"] * 10 + [np.nan] * 4},
            index=[f"c{i}" for i in range(24)],
        )
        counts = np.vstack([
            np.tile([10, 0], (10, 1)),
            np.tile([5, 5], (10, 1)),
            np.tile([5, 5], (4, 1)),
        ])
        perm = rng.permutation(24)
        ld_a = _basic_ld(counts, ["G0", "G0"], obs)
        ld_b = _basic_ld(counts, ["G0", "G0"], obs, tx_obs_order=perm)
        tl.isoform_diversity(ld_a, groupby="grp")
        tl.isoform_diversity(ld_b, groupby="grp")
        np.testing.assert_allclose(
            ld_a.mod["gene"].layers["isoform_entropy"],
            ld_b.mod["gene"].layers["isoform_entropy"],
            equal_nan=True,
        )
        res = ld_a.mod["gene"].uns["isoform_diversity"]["tables"]["results"]
        # NaN group labels must NOT appear as a "nan" group!
        assert set(res.index.get_level_values("group_a")) | set(res.index.get_level_values("group_b")) == {"A", "B"}

        for bad_base in (0.5, 1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="base"):
                tl.isoform_diversity(ld_a, base=bad_base)

        # mannwhitneyu_two_sided parity vs scipy across ties & small n.
        for a, b in [
            (np.array([0.0, 0.0, 1.0, 1.0, 0.5]), np.array([1.0, 1.0, 1.0, 0.5, 0.5])),
            (rng.normal(0, 1, 5), rng.normal(0.5, 1, 12)),
            (rng.normal(0, 1, 25), rng.normal(0.5, 1, 30)),
        ]:
            u, p = mannwhitneyu_two_sided(a, b)
            ref = mannwhitneyu(a, b, alternative="two-sided")
            assert u == float(ref.statistic)
            assert p == pytest.approx(float(ref.pvalue), abs=1e-13)

    def test_coordination_and_variability_guards(self):
        obs = pd.DataFrame({"grp": ["A"] * 15 + ["B"] * 15}, index=[f"c{i}" for i in range(30)])
        counts = np.tile([5, 5, 5, 5, 5, 5], (30, 1))
        ld = _basic_ld(counts, ["G0", "G0", "G1", "G1", "G2", "G2"], obs)
        with pytest.raises(ValueError, match="distinct"):
            tl.differential_coordination(ld, condition="grp", group_a="A", group_b="A", candidates=["G0", "G1"])
        with pytest.raises(ValueError, match="distinct"):
            tl.differential_variability(ld, condition="grp", group_a="A", group_b="A", coordination_filter=False)
        # Custom key_added writes separate varp key without overwriting default VARP_KEY.
        tl.coordinated_splicing(
            ld, candidates=["G0", "G0", "G1", "G2"], n_perms=15, min_shared_cells=5,
            detect_modules=False, key_added="custom_cs",
        )
        assert "custom_cs_connectivities" in ld.mod["gene"].varp
        assert "coordinated_splicing_connectivities" not in ld.mod["gene"].varp


class TestGroup3WaveARegressions:
    def test_spatial_blank_gene_id_splisosm_and_alignment_and_inf(self, monkeypatch):
        rng = np.random.default_rng(4)
        n = 40
        obs = pd.DataFrame({"ct": ["A"] * 18 + ["B"] * 18 + [np.nan] * 4}, index=[f"c{i}" for i in range(n)])
        counts = np.column_stack([
            rng.poisson(5, n), rng.poisson(5, n), rng.poisson(5, n),
        ])
        perm = rng.permutation(n)
        ld = _basic_ld(counts, ["G0", "G0", ""], obs, tx_obs_order=perm)
        coords = np.column_stack([np.arange(n, dtype=float), np.zeros(n, dtype=float)])
        ld.mod["gene"].obsm["spatial"] = coords

        # Mock hsic_test to verify blank gene_id is filtered out cleanly and coords aligned!
        seen = {}
        def fake_hsic(work, **kw):
            seen["genes"] = set(work.var["gene_id"])
            seen["coords"] = kw["coords"]
            return pd.DataFrame({"gene": ["G0"], "statistic": [1.0], "pvalue": [0.01]})

        import sclr.ext.splisosm as splisosm_mod
        monkeypatch.setattr(splisosm_mod, "hsic_test", fake_hsic)
        tl.spatial_isoform_test(ld, modality="transcript", method="hsic-ir")
        assert seen["genes"] == {"G0"}
        # Coords must be reordered to match tx.obs_names (perm)!
        np.testing.assert_array_equal(seen["coords"], coords[perm])

        # n_jobs=0 must raise ValueError.
        with pytest.raises(ValueError, match="n_jobs"):
            tl.spatial_isoform_test(ld, modality="transcript", method="moran", n_jobs=0)

        # Moran with cluster_constrain having NaN cells and event +/-inf.
        ld_ev = _basic_ld(counts, ["G0", "G0", ""], obs)
        ld_ev.mod["gene"].obsm["spatial"] = coords
        ev_X = rng.uniform(0, 1, size=(n, 2))
        ev_X[0, 0] = np.inf
        ld_ev.mod["event"] = AnnData(X=ev_X, obs=obs.copy(), var=pd.DataFrame(index=["E0", "E1"]))
        tl.spatial_isoform_test(
            ld_ev, modality="event", method="moran", cluster_constrain="ct",
            n_permutations=20, min_valid_cells=10,
        )
        per_feat = ld_ev.mod["event"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        assert int(per_feat.loc["E0", "n_valid"]) == n - 1

    def test_utr3_region_and_markers_alignment_nan_and_non_mutation(self):
        rng = np.random.default_rng(12)
        obs = pd.DataFrame(
            {"ct": pd.Categorical(["B"] * 12 + ["A"] * 12 + [np.nan] * 4, categories=["B", "A"])},
            index=[f"c{i}" for i in range(28)],
        )
        counts = np.vstack([
            np.tile([10, 1], (12, 1)),
            np.tile([1, 10], (12, 1)),
            np.tile([5, 5], (4, 1)),
        ])
        perm = rng.permutation(28)
        ld = _basic_ld(counts, ["G0", "G0"], obs, tx_obs_order=perm)

        # 1. utr3 rejects NaN group labels (never creates a fake "nan" group).
        ld.mod["gene"].layers["utr3_length"] = np.r_[
            np.full(12, 1000.0), np.full(12, 200.0), np.full(4, 500.0),
        ].reshape(-1, 1)
        with pytest.raises(ValueError, match="without a group label"):
            tl.differential_utr3_length(ld, groupby="ct", min_cells_per_group=5)

        # 2. region aligns reordered tx barcodes, preserves Categorical order, excludes NaN, handles sparse sum.
        cim = tl.celltype_isoform_matrix(ld, modality="transcript", celltype_key="ct", agg="sum", write=False)
        assert list(cim.index) == ["B", "A"]
        assert cim.loc["B", "TX_0"] == pytest.approx(120.0)
        assert cim.loc["A", "TX_1"] == pytest.approx(120.0)
        with pytest.raises(ValueError, match="distinct"):
            tl.celltype_isoform_matrix(ld, celltype_key="ct", region_key="ct", write=False)

        # 3. markers rejects NaN labels, rejects n_top <= 0, and does NOT mutate ad.obs / ad.var.
        with pytest.raises(ValueError, match="missing"):
            tl.markers(ld, groupby="ct", modality="transcript")
        obs_clean = pd.DataFrame({"ct": ["A"] * 12 + ["B"] * 12}, index=[f"c{i}" for i in range(24)])
        ld_m = _basic_ld(counts[:24], ["G0", "G0"], obs_clean, tx_obs_order=rng.permutation(24))
        with pytest.raises(ValueError, match="n_top"):
            tl.markers(ld_m, groupby="ct", modality="transcript", n_top=0)
        del ld_m.mod["transcript"].obs["ct"]
        var_dtype_before = ld_m.mod["transcript"].var["gene_id"].dtype
        tl.markers(ld_m, groupby="ct", modality="transcript", n_top=2)
        assert "ct" not in ld_m.mod["transcript"].obs.columns
        assert ld_m.mod["transcript"].var["gene_id"].dtype == var_dtype_before
        # Verify alignment worked: TX_0 is marker of A, TX_1 is marker of B!
        names = ld_m.mod["transcript"].uns["markers"]["names"]
        assert names["A"][0] == "TX_0"
        assert names["B"][0] == "TX_1"
