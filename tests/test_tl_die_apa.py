"""Tests for ``sclr.tl.die`` and ``sclr.tl.apa_test``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, tl


@pytest.fixture
def ldata_die():
    """50 cells, 2 groups, 3 genes × 3 isoforms; G0 has strong DIE."""
    rng = np.random.default_rng(7)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25
    tx_ids = [f"T{g}_{j}" for g in range(3) for j in range(3)]
    gene_ids = [f"G{g}" for g in range(3) for _ in range(3)]

    X = np.zeros((n_cells, 9), dtype=np.float32)
    for i in range(25):
        X[i, 0] = rng.poisson(30)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(2)
    for i in range(25, 50):
        X[i, 0] = rng.poisson(2)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(30)
    for i in range(n_cells):
        for j in (3, 4, 5, 6, 7, 8):
            X[i, j] = rng.poisson(6)

    obs = pd.DataFrame({"cluster": group}, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 3), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=[f"G{g}" for g in range(3)]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


@pytest.fixture
def ldata_apa():
    """50 cells, 2 groups; mod['apa'] with 2 genes × 3 sites. GENE_A shifts."""
    rng = np.random.default_rng(13)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25
    site_ids = [f"polya_{g}_{j}" for g in ("A", "B") for j in range(3)]
    gene_ids = ["GENE_A"] * 3 + ["GENE_B"] * 3

    X = np.zeros((n_cells, 6), dtype=np.int32)
    for i in range(25):
        X[i, 0] = rng.poisson(25)
        X[i, 1] = rng.poisson(3)
        X[i, 2] = rng.poisson(3)
    for i in range(25, 50):
        X[i, 0] = rng.poisson(3)
        X[i, 1] = rng.poisson(3)
        X[i, 2] = rng.poisson(25)
    for i in range(n_cells):
        for j in (3, 4, 5):
            X[i, j] = rng.poisson(8)

    obs = pd.DataFrame({"cluster": group}, index=cells)
    apa_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs.copy(),
        var=pd.DataFrame(
            {
                "gene_id": gene_ids,
                "chrom": ["chr1"] * 6,
                "polya_position": [100, 200, 300, 1100, 1200, 1300],
                "strand": ["+"] * 6,
            },
            index=site_ids,
        ),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 2), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=["GENE_A", "GENE_B"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, 2), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame({"gene_id": ["GENE_A", "GENE_B"]}, index=["ENST_A", "ENST_B"]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad, "apa": apa_ad})


class TestDie:
    def test_detects_signal_gene_only(self, ldata_die):
        tl.die(ldata_die, "cluster")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        assert res.xs("G0", level="gene_id")["p_adj"].iloc[0] < 1e-3
        assert res.xs("G1", level="gene_id")["p_adj"].iloc[0] > 0.05
        assert res.xs("G2", level="gene_id")["p_adj"].iloc[0] > 0.05

    def test_delta_pi_direction(self, ldata_die):
        """delta_pi is π_b − π_a of the winning side."""
        tl.die(ldata_die, "cluster")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        g0 = res.xs("G0", level="gene_id").iloc[0]
        assert g0["top_isoform_id"] in {"T0_0", "T0_2"}
        assert g0["delta_pi"] > 0 if g0["top_isoform_id"] == "T0_2" else g0["delta_pi"] < 0

    def test_min_reads_filter(self, ldata_die):
        tl.die(ldata_die, "cluster", min_reads=10_000)
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        assert len(res) == 0

    def test_n_isoforms_tested_includes_other(self, ldata_die):
        tl.die(ldata_die, "cluster", top_k_isoforms=2)
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        assert int(res.xs("G0", level="gene_id").iloc[0]["n_isoforms_tested"]) >= 2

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

    def test_reference_group(self, ldata_die):
        tl.die(ldata_die, "cluster", reference="A")
        res = ldata_die.mod["gene"].uns["die"]["tables"]["results"]
        assert list(res.index.get_level_values("group_a").unique()) == ["A"]

    def test_missing_groupby_raises(self, ldata_die):
        with pytest.raises(ValueError, match="groupby"):
            tl.die(ldata_die, "nope_col")

    def test_single_group_raises(self, ldata_die):
        ldata_die.mod["transcript"].obs["cluster"] = "A"
        with pytest.raises(ValueError, match="groups"):
            tl.die(ldata_die, "cluster")


class TestApaTest:
    def test_detects_polya_shift(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        assert res.xs("GENE_A", level="gene_id")["p_adj"].iloc[0] < 1e-3
        assert res.xs("GENE_B", level="gene_id")["p_adj"].iloc[0] > 0.05

    def test_dirichlet_multinomial_method(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster", method="dirichlet_multinomial")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        assert res.xs("GENE_A", level="gene_id")["p_adj"].iloc[0] < 1e-3
        assert ldata_apa.mod["apa"].uns["apa_test"]["params"]["method"] == "dirichlet_multinomial"

    def test_top_site_id_named(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        top = res.xs("GENE_A", level="gene_id")["top_site_id"].iloc[0]
        assert top in {"polya_A_0", "polya_A_2"}

    def test_min_reads_skips_gene(self, ldata_apa):
        tl.apa_test(ldata_apa, "cluster", min_reads=100_000)
        assert len(ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]) == 0

    def test_min_sites_per_gene_skips(self, ldata_apa):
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
        ldata_apa.mod["apa"].layers["counts2"] = sp.csr_matrix(
            (ldata_apa.mod["apa"].X.toarray() * 2).astype(np.int32)
        )
        tl.apa_test(ldata_apa, "cluster", layer="counts2")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        assert res.xs("GENE_A", level="gene_id")["p_adj"].iloc[0] < 1e-3

    def test_empty_gene_id_sites_skipped(self, ldata_apa):
        v = ldata_apa.mod["apa"].var.copy()
        v.loc[v["gene_id"] == "GENE_B", "gene_id"] = ""
        ldata_apa.mod["apa"].var = v
        tl.apa_test(ldata_apa, "cluster")
        res = ldata_apa.mod["apa"].uns["apa_test"]["tables"]["results"]
        assert res.index.get_level_values("gene_id").unique().tolist() == ["GENE_A"]
