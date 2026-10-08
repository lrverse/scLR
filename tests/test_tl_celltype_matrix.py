"""Tests for ``sclr.tl.celltype_isoform_matrix``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sclr import tl
from tests._fixtures.builders import make_ldata

TX_PER_GENE = {"G1": 2, "G2": 1, "G3": 1}
TX_IDS = ["G1_0", "G1_1", "G2_0", "G3_0"]


def _ld(n_cells: int, cell_type: list[str] | None = None, seed: int = 1):
    ld = make_ldata(n_cells, TX_PER_GENE, seed=seed)
    if cell_type is not None:
        ld.mod["gene"].obs["cell_type"] = cell_type
    return ld


class TestCelltypeIsoformMatrix:
    def test_sum_grouping(self):
        ld = _ld(12, ["X"] * 6 + ["Y"] * 6)
        df = tl.celltype_isoform_matrix(ld, celltype_key="cell_type")
        assert set(df.index) == {"X", "Y"}
        assert list(df.columns) == TX_IDS
        is_x = (ld.mod["gene"].obs["cell_type"] == "X").to_numpy()
        expected = ld.mod["transcript"].X.toarray()[is_x].sum(axis=0)
        assert np.allclose(df.loc["X"].values, expected)

    def test_region_multiindex(self):
        ld = _ld(12, ["X"] * 6 + ["Y"] * 6)
        ld.mod["gene"].obs["region"] = ["L"] * 3 + ["R"] * 3 + ["L"] * 3 + ["R"] * 3
        df = tl.celltype_isoform_matrix(ld, celltype_key="cell_type", region_key="region")
        assert isinstance(df.index, pd.MultiIndex)
        assert df.shape[0] == 4

    def test_writes_to_uns(self):
        ld = _ld(6, ["X"] * 3 + ["Y"] * 3)
        tl.celltype_isoform_matrix(ld, celltype_key="cell_type", key_added="cim")
        assert "cim" in ld.uns

    def test_modality_obs_untouched(self):
        ld = _ld(6, pd.Categorical(["X"] * 3 + ["Y"] * 3))
        before = ld.mod["transcript"].obs.copy()
        tl.celltype_isoform_matrix(ld, celltype_key="cell_type", write=False)
        pd.testing.assert_frame_equal(ld.mod["transcript"].obs, before)

    def test_missing_celltype_raises(self):
        ld = _ld(5)
        with pytest.raises(KeyError, match="cell_type"):
            tl.celltype_isoform_matrix(ld, celltype_key="cell_type")
