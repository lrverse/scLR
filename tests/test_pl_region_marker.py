"""Tests for ``sclr.pl.region_marker_grid`` on a :func:`sclr.tl.die` payload."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, pl, tl


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ldata_region_markers():
    """90 cells, 3 regions × 3 genes × 3 isoforms; region r favours isoform r."""
    rng = np.random.default_rng(31)
    n = 30
    regions = ["cortex", "striatum", "cerebellum"]
    region = np.repeat(regions, n)
    cells = [f"c_{i}" for i in range(3 * n)]
    rate = np.full((3 * n, 9), 2.0)
    for r in range(3):
        rate[r * n:(r + 1) * n, [r, 3 + r, 6 + r]] = 25.0
    X = rng.poisson(rate).astype(np.float32)
    obs = pd.DataFrame({"region": region}, index=cells)
    tx_ad = AnnData(X=sp.csr_matrix(X), obs=obs,
                    var=pd.DataFrame({"gene_id": [f"G{g}" for g in range(3) for _ in range(3)]},
                                     index=[f"T{g}_{j}" for g in range(3) for j in range(3)]))
    gene_ad = AnnData(X=sp.csr_matrix(np.zeros((3 * n, 3), dtype=np.float32)), obs=obs,
                      var=pd.DataFrame(index=[f"G{g}" for g in range(3)]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.die(ld, groupby="region")
    return ld


class TestSmoke:
    def test_returns_axes_and_saves(self, ldata_region_markers, tmp_path):
        out = tmp_path / "g.png"
        ax = pl.region_marker_grid(ldata_region_markers, show=False, save=out)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert out.stat().st_size > 0
        assert [t.get_text() for t in ax.get_yticklabels()] == ["cerebellum", "cortex", "striatum"]

    def test_passes_ax_and_kwargs(self, ldata_region_markers):
        _, ax = plt.subplots()
        out = pl.region_marker_grid(ldata_region_markers, ax=ax, show=False, alpha=0.5)
        assert out is ax
        assert ax.collections[0].get_alpha() == 0.5

    def test_top_n_caps_columns(self, ldata_region_markers):
        ax = pl.region_marker_grid(ldata_region_markers, top_n=1, show=False)
        assert 1 <= len(ax.get_xticks()) <= 3

    def test_custom_key(self, ldata_region_markers):
        tl.die(ldata_region_markers, groupby="region", key_added="die_region")
        ax = pl.region_marker_grid(ldata_region_markers, key="die_region", show=False)
        assert ax is not None


class TestValidation:
    def test_missing_key_raises(self, ldata_region_markers):
        with pytest.raises(ValueError, match="not found"):
            pl.region_marker_grid(ldata_region_markers, key="not_a_key", show=False)

    def test_no_rows_raises(self, ldata_region_markers):
        payload = ldata_region_markers.mod["gene"].uns["die"]
        payload["tables"]["results"] = payload["tables"]["results"].iloc[0:0]
        with pytest.raises(ValueError, match="top_isoform_id"):
            pl.region_marker_grid(ldata_region_markers, show=False)
