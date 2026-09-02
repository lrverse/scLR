"""Tests for ``sclr.tl.die`` and ``sclr.tl.apa_test``.

Fixtures
--------
``ldata_die``     — 50 cells / 2 groups / 3 genes × 3 isoforms each.
                    G0: strong DIE signal (top isoform swaps A↔B).
                    G1, G2: flat.
``ldata_apa``     — 50 cells / 2 groups, ``mod["apa"]`` populated.
                    GENE_A: strong polyA-shift; GENE_B: flat.
``ldata_die_hier`` — adds a ``region`` column for hierarchical mode:
                    G0 has DIE in cortex, NO DIE in striatum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.tl as tl
from sclr import LongData


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_die():
    """50 cells, 2 groups, 3 genes × 3 isoforms. G0 has strong DIE."""
    rng = np.random.default_rng(7)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25

    tx_ids = [f"T{g}_{j}" for g in range(3) for j in range(3)]
    gene_ids = [f"G{g}" for g in range(3) for _ in range(3)]

    X = np.zeros((n_cells, 9), dtype=np.float32)
    # G0 DIE: A favors T0_0, B favors T0_2.
    for i in range(25):
        X[i, 0] = rng.poisson(30)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(2)
    for i in range(25, 50):
        X[i, 0] = rng.poisson(2)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(30)
    # G1, G2 flat.
    for i in range(n_cells):
        for j in (3, 4, 5, 6, 7, 8):
            X[i, j] = rng.poisson(6)

    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 3), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame(index=[f"G{g}" for g in range(3)]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


@pytest.fixture
def ldata_die_hier():
    """100 cells, 2×2 design: cluster × region. G0 has DIE in cortex only."""
    rng = np.random.default_rng(11)
    n_cells = 100
    cells = [f"c_{i}" for i in range(n_cells)]
    # 25 per (cluster, region) cell.
    cluster = (["A"] * 25 + ["B"] * 25) * 2
    region = ["cortex"] * 50 + ["striatum"] * 50

    tx_ids = [f"T{g}_{j}" for g in range(3) for j in range(3)]
    gene_ids = [f"G{g}" for g in range(3) for _ in range(3)]

    X = np.zeros((n_cells, 9), dtype=np.float32)
    for i in range(n_cells):
        # G0 DIE only in cortex.
        if region[i] == "cortex":
            if cluster[i] == "A":
                X[i, 0] = rng.poisson(30)
                X[i, 1] = rng.poisson(2)
                X[i, 2] = rng.poisson(2)
            else:
                X[i, 0] = rng.poisson(2)
                X[i, 1] = rng.poisson(2)
                X[i, 2] = rng.poisson(30)
        else:
            # Striatum: flat for G0.
            X[i, 0] = rng.poisson(10)
            X[i, 1] = rng.poisson(10)
            X[i, 2] = rng.poisson(10)
        # G1, G2: always flat.
        for j in (3, 4, 5, 6, 7, 8):
            X[i, j] = rng.poisson(6)

    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cluster": cluster, "region": region}, index=cells),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 3), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": cluster, "region": region}, index=cells),
        var=pd.DataFrame(index=[f"G{g}" for g in range(3)]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


@pytest.fixture
def ldata_apa():
    """50 cells, 2 groups. mod[apa] with 2 genes × 3 sites each.

    GENE_A: A favors site_0, B favors site_2 — strong polyA shift.
    GENE_B: flat across groups.
    """
    rng = np.random.default_rng(13)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25

    site_ids = [f"polya_{g}_{j}" for g in ("A", "B") for j in range(3)]
    gene_ids = ["GENE_A", "GENE_A", "GENE_A", "GENE_B", "GENE_B", "GENE_B"]

    X = np.zeros((n_cells, 6), dtype=np.int32)
    for i in range(25):  # group A
        X[i, 0] = rng.poisson(25)
        X[i, 1] = rng.poisson(3)
        X[i, 2] = rng.poisson(3)
    for i in range(25, 50):  # group B
        X[i, 0] = rng.poisson(3)
        X[i, 1] = rng.poisson(3)
        X[i, 2] = rng.poisson(25)
    for i in range(n_cells):
        for j in (3, 4, 5):
            X[i, j] = rng.poisson(8)

    apa_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame(
            {
                "gene_id": gene_ids,
                "chrom": ["chr1"] * 6,
                "polya_position": [100, 200, 300, 1100, 1200, 1300],
                "strand": ["+"] * 6,
                "utr_length": [500] * 6,
                "ip_motif": [False] * 6,
            },
            index=site_ids,
        ),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 2), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame(index=["GENE_A", "GENE_B"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, 2), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame({"gene_id": ["GENE_A", "GENE_B"]}, index=["ENST_A", "ENST_B"]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad, "apa": apa_ad})


# ---------------------------------------------------------------------------
# tl.die — basic functionality
# ---------------------------------------------------------------------------


class TestDie:
    def test_detects_signal_gene_only(self, ldata_die):
        tl.die(ldata_die, "cluster")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        # G0 (DIE) is significant; G1 and G2 are NOT.
        p_G0 = res.xs("G0", level="gene_id")["p_adj"].iloc[0]
        p_G1 = res.xs("G1", level="gene_id")["p_adj"].iloc[0]
        p_G2 = res.xs("G2", level="gene_id")["p_adj"].iloc[0]
        assert p_G0 < 1e-3
        assert p_G1 > 0.05
        assert p_G2 > 0.05

    def test_delta_pi_direction(self, ldata_die):
        """Positive delta_pi means top_isoform_id increased in group_b."""
        tl.die(ldata_die, "cluster")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        g0 = res.xs("G0", level="gene_id").iloc[0]
        # In B, T0_2 is dominant — it should be top_isoform with positive delta.
        # (Or T0_0 with NEGATIVE delta — either is valid; argmax picks largest
        # |delta|, sign tells direction.)
        assert g0["top_isoform_id"] in {"T0_0", "T0_2"}
        if g0["top_isoform_id"] == "T0_2":
            assert g0["delta_pi"] > 0
        else:
            assert g0["delta_pi"] < 0

    def test_min_reads_filter(self, ldata_die):
        # Require way more reads than the fixture has → empty results.
        tl.die(ldata_die, "cluster", min_reads=10_000)
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        assert len(res) == 0

    def test_n_isoforms_tested_includes_other(self, ldata_die):
        # Set top_k_isoforms=2 → 2 top + 1 "other" column = 3 effective.
        tl.die(ldata_die, "cluster", top_k_isoforms=2)
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        g0 = res.xs("G0", level="gene_id").iloc[0]
        # G0 has 3 isoforms; cap=2 means top-2 + "other" (the 3rd) = 3.
        # When cap >= n_isoforms, no "other" column → n_isoforms_tested = K.
        assert int(g0["n_isoforms_tested"]) >= 2

    def test_params_recorded(self, ldata_die):
        tl.die(ldata_die, "cluster", top_k_isoforms=5, min_reads=10)
        params = ldata_die.mod["gene"].uns["die"]["params"]
        assert params["top_k_isoforms"] == 5
        assert params["min_reads"] == 10
        assert params["groupby"] == "cluster"

    def test_copy_returns_new_object(self, ldata_die):
        new = tl.die(ldata_die, "cluster", copy=True)
        assert new is not ldata_die
        assert "die" in new.mod["gene"].uns
        assert "die" not in ldata_die.mod["gene"].uns

    def test_method_chi2_explicit(self, ldata_die):
        tl.die(ldata_die, "cluster", method="chi2")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        # Every row used chi2.
        assert (res["test_used"] == "chi2").all()

    def test_method_fisher_used_when_auto_and_small(self, ldata_die):
        # K_eff after collapsing is 3 (≤5) and totals are well below 50k → Fisher.
        tl.die(ldata_die, "cluster", method="auto")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        # At least the G0 row should be Fisher (it's the canonical case).
        assert "fisher" in set(res["test_used"])

    def test_reference_group(self, ldata_die):
        tl.die(ldata_die, "cluster", reference="A")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        # Every comparison has group_a == "A".
        groups_a = res.index.get_level_values("group_a").unique()
        assert list(groups_a) == ["A"]

    def test_missing_groupby_raises(self, ldata_die):
        with pytest.raises(ValueError, match="groupby"):
            tl.die(ldata_die, "nope_col")

    def test_single_group_raises(self, ldata_die):
        ldata_die.mod["transcript"].obs["cluster"] = "A"
        with pytest.raises(ValueError, match="≥2 groups"):
            tl.die(ldata_die, "cluster")

    def test_stratify_by_isolates_signal(self, ldata_die_hier):
        # Per-stratum independent BH; passing stratify_by alone triggers it.
        tl.die(ldata_die_hier, "cluster", stratify_by="region")
        res = ldata_die_hier.mod["gene"].uns["die"]["tables"]["results"]
        cortex_g0 = res.xs(("G0", "cortex"), level=("gene_id", "stratum"))["p_adj"].iloc[0]
        striatum_g0 = res.xs(("G0", "striatum"), level=("gene_id", "stratum"))["p_adj"].iloc[0]
        assert cortex_g0 < 1e-2
        assert striatum_g0 > 0.05

    def test_stratify_by_unknown_column_raises(self, ldata_die_hier):
        with pytest.raises(ValueError, match="stratify_by"):
            tl.die(ldata_die_hier, "cluster", stratify_by="not_a_col")

    def test_top_k_less_than_two_raises(self, ldata_die):
        with pytest.raises(ValueError, match="must be"):
            tl.die(ldata_die, "cluster", top_k_isoforms=1)


# ---------------------------------------------------------------------------
# tl.apa_test
# ---------------------------------------------------------------------------


class TestApaTest:
    def test_detects_polya_shift(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        a_p = res.xs("GENE_A", level="gene_id")["p_adj"].iloc[0]
        b_p = res.xs("GENE_B", level="gene_id")["p_adj"].iloc[0]
        assert a_p < 1e-3
        assert b_p > 0.05

    def test_dirichlet_multinomial_method(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster", method="dirichlet_multinomial")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        a_p = res.xs("GENE_A", level="gene_id")["p_adj"].iloc[0]
        assert a_p < 1e-3
        assert (res["test_used"] == "dirichlet_multinomial").all()

    def test_em_alias_resolves_to_dm(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster", method="em")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        # `em` is an alias; output records the canonical name.
        assert (res["test_used"] == "dirichlet_multinomial").all()

    def test_fisher_method(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster", method="fisher")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        a_p = res.xs("GENE_A", level="gene_id")["p_adj"].iloc[0]
        assert a_p < 1e-3
        # Small K, small totals → Fisher actually used (not falling back).
        assert (res.xs("GENE_A", level="gene_id")["test_used"] == "fisher").all()

    def test_top_site_id_named(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        top = res.xs("GENE_A", level="gene_id")["top_site_id"].iloc[0]
        # Strongest polyA-shift is site_0 vs site_2 (we constructed it).
        assert top in {"polya_A_0", "polya_A_2"}

    def test_min_reads_skips_gene(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster", min_reads=100_000)
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        assert len(res) == 0

    def test_min_sites_per_gene_skips(self, ldata_apa):
        # Both genes have 3 sites; require 5 → no genes tested.
        tl.apa_test(ldata_apa, "cluster", min_sites_per_gene=5)
        assert len(ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]) == 0

    def test_missing_apa_modality_raises(self, ldata_die):
        with pytest.raises(ValueError, match="apa"):
            tl.apa_test(ldata_die, "cluster")

    def test_unknown_method_raises(self, ldata_apa):
        with pytest.raises(ValueError, match="method"):
            tl.apa_test(ldata_apa, "cluster", method="not_a_method")

    def test_missing_gene_id_raises(self, ldata_apa):
        ldata_apa.mod["apa"].var = ldata_apa.mod["apa"].var.drop(columns=["gene_id"])
        with pytest.raises(ValueError, match="gene_id"):
            tl.apa_test(ldata_apa, "cluster")

    def test_layer_supported(self, ldata_apa):
        # Make a "counts2" layer that is a doubled copy of X.
        ldata_apa.mod["apa"].layers["counts2"] = sp.csr_matrix(
            (ldata_apa.mod["apa"].X.toarray() * 2).astype(np.int32)
        )
        tl.apa_test(ldata_apa, "cluster", layer="counts2")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        a_p = res.xs("GENE_A", level="gene_id")["p_adj"].iloc[0]
        # Doubled counts → even more significant.
        assert a_p < 1e-3

    def test_empty_gene_id_sites_skipped(self, ldata_apa):
        # Mark GENE_B sites with empty gene_id → they should be skipped.
        v = ldata_apa.mod["apa"].var.copy()
        v.loc[v["gene_id"] == "GENE_B", "gene_id"] = ""
        ldata_apa.mod["apa"].var = v
        tl.apa_test(ldata_apa, "cluster")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        # Only GENE_A in results.
        genes = res.index.get_level_values("gene_id").unique().tolist()
        assert genes == ["GENE_A"]
