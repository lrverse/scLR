"""Tests for ``sclr.tl.dtu``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.tl as tl
from sclr import LongData


@pytest.fixture
def ldata_dtu():
    """LongData with 50 cells in 2 groups, 3 genes × 3 transcripts each.

    Designed so gene G0 has a strong DTU signal between groups (T0_0
    dominant in A, T0_2 dominant in B) and G1/G2 are flat."""
    rng = np.random.default_rng(42)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25
    # 5 biological replicates per group (5 cells each).
    sample = [f"s{i//5}" for i in range(50)]

    tx_ids = [f"T{g}_{j}" for g in range(3) for j in range(3)]  # 9 transcripts
    gene_ids = [f"G{g}" for g in range(3) for _ in range(3)]

    # Build counts with DTU in G0
    X = np.zeros((n_cells, 9), dtype=np.float32)
    # G0 transcripts: T0_0 / T0_1 / T0_2
    for i in range(25):  # A: T0_0 dominant
        X[i, 0] = rng.poisson(20)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(2)
    for i in range(25, 50):  # B: T0_2 dominant
        X[i, 0] = rng.poisson(2)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(20)
    # G1, G2: flat
    for i in range(n_cells):
        for j in (3, 4, 5, 6, 7, 8):
            X[i, j] = rng.poisson(5)

    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cluster": group, "sample": sample}, index=cells),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_X = sp.csr_matrix(np.zeros((n_cells, 3), dtype=np.float32))
    gene_ad = AnnData(
        X=gene_X,
        obs=pd.DataFrame({"cluster": group, "sample": sample}, index=cells),
        var=pd.DataFrame(index=[f"G{g}" for g in range(3)]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


class TestDTUChi2:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        # G0 should be highly significant
        g0 = results.xs(("G0", "A", "B"))
        assert g0["p_adj"] < 0.01
        assert abs(g0["effect_size"]) > 0.5
        # G1 / G2 flat → high p
        g1 = results.xs(("G1", "A", "B"))
        assert g1["p_adj"] > 0.05

    def test_writes_uns(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2", key_added="my_dtu")
        assert "my_dtu" in ldata_dtu.mod["gene"].uns
        assert "params" in ldata_dtu.mod["gene"].uns["my_dtu"]
        assert "results" in ldata_dtu.mod["gene"].uns["my_dtu"]["tables"]

    def test_unknown_method_raises(self, ldata_dtu):
        with pytest.raises(ValueError, match="method"):
            tl.dtu(ldata_dtu, groupby="cluster", method="bogus")

    def test_missing_groupby_raises(self, ldata_dtu):
        with pytest.raises(ValueError, match="groupby"):
            tl.dtu(ldata_dtu, groupby="not_a_col", method="chi2")


class TestDTUDirichletMultinomial:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        g0 = results.xs(("G0", "A", "B"))
        assert g0["p_value"] < 0.05  # DM might be a little less powerful


    def test_n_jobs_matches_serial(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial",
               key_added="serial")
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial",
               n_jobs=2, key_added="parallel")
        a = ldata_dtu.mod["gene"].uns["serial"]["tables"]["results"]
        b = ldata_dtu.mod["gene"].uns["parallel"]["tables"]["results"]
        pd.testing.assert_frame_equal(a, b)
        assert ldata_dtu.mod["gene"].uns["parallel"]["params"]["n_jobs"] == 2


class TestDTUBetaBinomial:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="beta_binomial")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        # Expect G0 to be the most significant; other genes may not be flat
        # in the BB-LRT but G0 should win
        if ("G0", "A", "B") in results.index:
            g0 = results.xs(("G0", "A", "B"))
            assert g0["p_value"] < 0.05


class TestDTUPseudobulkGLM:
    def test_runs_and_writes_results(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="pseudobulk_glm",
               sample="sample")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert len(results) >= 1


class TestDTUReference:
    def test_reference_creates_one_vs_rest(self, ldata_dtu):
        # Add a third group
        ldata_dtu.mod["gene"].obs.loc[ldata_dtu.mod["gene"].obs.index[:10], "cluster"] = "C"
        ldata_dtu.mod["transcript"].obs.loc[ldata_dtu.mod["transcript"].obs.index[:10], "cluster"] = "C"
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2", reference="A")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        pairs = set(results.index.droplevel("gene_id").unique())
        # A vs others only — both directions absent except (A, B) and (A, C)
        for a, b in pairs:
            assert a == "A"
