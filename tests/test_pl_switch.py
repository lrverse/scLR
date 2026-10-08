"""Tests for ``sclr.pl.switch_plot`` and ``sclr.pl.switch_grid``."""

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
def ldata_switch():
    """60 cells along pseudotime; G0 switches T0_0 → T0_2, G1 is flat."""
    rng = np.random.default_rng(123)
    n = 60
    cells = [f"c_{i}" for i in range(n)]
    pt = np.linspace(0, 1, n)
    p = np.zeros((n, 6), dtype=np.float32)
    p[:, 0] = (1 - pt) * 0.8 + 0.05
    p[:, 1] = 0.10 + rng.normal(0, 0.01, n)
    p[:, 2] = pt * 0.8 + 0.05
    p[:, 0:3] /= p[:, 0:3].sum(axis=1, keepdims=True)
    p[:, 3:6] = 1.0 / 3 + rng.normal(0, 0.005, (n, 3))
    obs = pd.DataFrame({
        "pseudotime": pt,
        "stage": pd.Categorical(pd.qcut(pt, 3, labels=["early", "mid", "late"]),
                                categories=["early", "mid", "late"], ordered=True),
    }, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones_like(p) * 10), obs=obs,
        var=pd.DataFrame({"gene_id": ["G0"] * 3 + ["G1"] * 3},
                         index=[f"T{g}_{j}" for g in range(2) for j in range(3)]),
        layers={"proportion": sp.csr_matrix(p)},
    )
    gene_ad = AnnData(X=sp.csr_matrix(np.zeros((n, 2), dtype=np.float32)), obs=obs,
                      var=pd.DataFrame(index=["G0", "G1"]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.switch(ld, along="stage", min_delta_pi=0.1, layer="proportion")
    return ld


class TestSwitchPlot:
    def test_categorical_along_from_params(self, ldata_switch, tmp_path):
        out = tmp_path / "s.png"
        ax = pl.switch_plot(ldata_switch, "G0", show=False, save=out)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert out.stat().st_size > 0
        assert len(ax.patches) == 9  # 3 states × 3 transcripts stacked bars
        assert [t.get_text() for t in ax.get_xticklabels()] == ["early", "mid", "late"]
        assert "T0_" in ax.get_title()

    def test_continuous_along_is_stacked_area(self, ldata_switch):
        _, ax = plt.subplots()
        out = pl.switch_plot(ldata_switch, "G0", along="pseudotime", n_bins=4,
                             ax=ax, show=False, alpha=0.5)
        assert out is ax
        assert len(ax.collections) == 3
        assert ax.collections[0].get_alpha() == 0.5

    def test_transcripts_subset(self, ldata_switch):
        ax = pl.switch_plot(ldata_switch, "G0", transcripts=["T0_0", "T0_2"],
                            legend=False, show=False)
        assert len(ax.patches) == 6
        assert ax.get_legend() is None

    def test_no_switch_payload_still_plots(self, ldata_switch):
        del ldata_switch.mod["gene"].uns["switch"]
        ax = pl.switch_plot(ldata_switch, "G0", along="stage", show=False)
        assert ax.get_title() == "G0"

    def test_no_payload_and_no_along_raises(self, ldata_switch):
        del ldata_switch.mod["gene"].uns["switch"]
        with pytest.raises(ValueError, match="along="):
            pl.switch_plot(ldata_switch, "G0", show=False)

    def test_unknown_gene_raises(self, ldata_switch):
        with pytest.raises(ValueError, match="no transcripts reference gene"):
            pl.switch_plot(ldata_switch, "G_NOPE", show=False)

    def test_layer_missing_raises(self, ldata_switch):
        with pytest.raises(KeyError):
            pl.switch_plot(ldata_switch, "G0", layer="bogus", show=False)


@pytest.fixture
def ldata_grid(ldata_switch):
    """Three states A/B/C with one row per pair and gene."""
    rows = [("G1", "A", "B", 1e-3, 0.5), ("G2", "A", "B", 0.2, 0.1),
            ("G1", "A", "C", 0.01, 0.3), ("G1", "B", "C", 0.5, 0.1)]
    df = pd.DataFrame(rows, columns=["gene_id", "group_a", "group_b", "p_adj", "delta_pi_max"])
    ldata_switch.mod["gene"].uns["grid"] = {
        "params": {}, "tables": {"results": df.set_index(["gene_id", "group_a", "group_b"])},
        "summary": {},
    }
    return ldata_switch


class TestSwitchGrid:
    @pytest.mark.parametrize(("aggregator", "ab_value"), [
        ("count_significant", 1.0), ("mean_abs", 0.3), ("max_abs", 0.5),
    ])
    def test_aggregators(self, ldata_grid, aggregator, ab_value):
        ax = pl.switch_grid(ldata_grid, key="grid", aggregator=aggregator, show=False)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B", "C"]
        # lower triangle: the (B, A) cell is drawn first (row B, column A)
        assert float(ax.texts[0].get_text()) == pytest.approx(ab_value, abs=0.01)

    @pytest.mark.parametrize(("triangle", "n_cells"), [("lower", 3), ("upper", 3), ("both", 6)])
    def test_triangle_masks(self, ldata_grid, triangle, n_cells):
        ax = pl.switch_grid(ldata_grid, key="grid", triangle=triangle, show=False)
        assert len(ax.texts) == n_cells

    def test_ax_and_kwargs(self, ldata_grid):
        _, ax = plt.subplots()
        out = pl.switch_grid(ldata_grid, key="grid", ax=ax, annotate=False, show=False, cmap="viridis")
        assert out is ax
        assert not ax.texts
        assert ax.collections[0].get_cmap().name == "viridis"

    def test_empty_table_raises(self, ldata_grid):
        payload = ldata_grid.mod["gene"].uns["grid"]
        payload["tables"]["results"] = payload["tables"]["results"].iloc[0:0]
        with pytest.raises(ValueError, match="no switch rows"):
            pl.switch_grid(ldata_grid, key="grid", show=False)

    def test_default_key_with_delta_pi_column(self, ldata_switch):
        from sclr._resolvers import write_uns_payload

        rows = [("G1", "A", "B", 1e-3, 0.5), ("G2", "A", "C", 0.01, 0.3), ("G3", "B", "C", 0.5, 0.1)]
        df = pd.DataFrame(rows, columns=["gene_id", "group_a", "group_b", "p_adj", "delta_pi"])
        write_uns_payload(
            ldata_switch.mod["gene"], "switch", params={},
            tables={"results": df.set_index(["gene_id", "group_a", "group_b"])},
        )
        ax = pl.switch_grid(ldata_switch, show=False)
        assert isinstance(ax, matplotlib.axes.Axes)
