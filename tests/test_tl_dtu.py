"""Tests for ``sclr.tl.dtu``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, tl


@pytest.fixture
def ldata_dtu():
    """50 cells in 2 groups, 3 genes × 3 transcripts; G0 has DTU, G1/G2 are flat."""
    rng = np.random.default_rng(42)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25
    sample = [f"s{i//5}" for i in range(50)]

    tx_ids = [f"T{g}_{j}" for g in range(3) for j in range(3)]
    gene_ids = [f"G{g}" for g in range(3) for _ in range(3)]

    X = np.zeros((n_cells, 9), dtype=np.float32)
    for i in range(25):
        X[i, 0] = rng.poisson(20)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(2)
    for i in range(25, 50):
        X[i, 0] = rng.poisson(2)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(20)
    for i in range(n_cells):
        for j in (3, 4, 5, 6, 7, 8):
            X[i, j] = rng.poisson(5)

    obs = pd.DataFrame({"cluster": group, "sample": sample}, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 3), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=[f"G{g}" for g in range(3)]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


class TestDTUChi2:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        g0 = results.xs(("G0", "A", "B"))
        assert g0["p_adj"] < 0.01
        assert abs(g0["effect_size"]) > 0.5
        assert results.xs(("G1", "A", "B"))["p_adj"] > 0.05

    def test_writes_uns(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2", key_added="my_dtu")
        payload = ldata_dtu.mod["gene"].uns["my_dtu"]
        assert "params" in payload
        assert "results" in payload["tables"]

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
        assert results.xs(("G0", "A", "B"))["p_value"] < 0.05

    def test_n_jobs_matches_serial(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial",
               key_added="serial")
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial",
               n_jobs=2, key_added="parallel")
        a = ldata_dtu.mod["gene"].uns["serial"]["tables"]["results"]
        b = ldata_dtu.mod["gene"].uns["parallel"]["tables"]["results"]
        pd.testing.assert_frame_equal(a, b)


class TestDTUBetaBinomial:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="beta_binomial")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert results.xs(("G0", "A", "B"))["p_value"] < 0.05


class TestDTUPseudobulkGLM:
    def test_runs_and_writes_results(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="pseudobulk_glm",
               sample="sample")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert len(results) >= 1

    def test_requires_sample(self, ldata_dtu):
        with pytest.raises(ValueError, match="sample"):
            tl.dtu(ldata_dtu, groupby="cluster", method="pseudobulk_glm")


class TestDTUReference:
    def test_reference_creates_one_vs_rest(self, ldata_dtu):
        for mod in ("gene", "transcript"):
            obs = ldata_dtu.mod[mod].obs
            obs.loc[obs.index[:10], "cluster"] = "C"
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2", reference="A")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert set(results.index.get_level_values("group_a")) == {"A"}


class TestMostShiftedTranscript:
    """Two isoforms shift by exactly opposite amounts; the effect is reported for the first."""

    @staticmethod
    def _effects(first, second):
        from sclr.tl.dtu import _chi2_from_totals, _dtu_dirichlet_multinomial

        rng = np.random.default_rng(0)
        a = rng.multinomial(20, [first, second], size=80)
        b = rng.multinomial(20, [second, first], size=80)
        counts = np.vstack([a, b]).astype(float)
        in_a = np.r_[np.ones(80, dtype=bool), np.zeros(80, dtype=bool)]
        return (_dtu_dirichlet_multinomial(counts, in_a, ~in_a)["effect_size"],
                _chi2_from_totals(a.sum(axis=0), b.sum(axis=0))["effect_size"])

    def test_sign_follows_the_first_transcript(self):
        dm, chi = self._effects(0.8, 0.2)
        assert dm < 0
        assert chi < 0
        dm_swapped, chi_swapped = self._effects(0.2, 0.8)
        assert dm_swapped > 0
        assert chi_swapped > 0
