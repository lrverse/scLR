"""Tests for ``sclr.pl.traj_switch_curves`` and ``sclr.pl.traj_switch_heatmap``."""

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


def _pair_counts(pt, switch_at, rng, *, flat=None):
    """Binomial (a, b) counts per cell; logistic switch unless ``flat`` is a fixed p."""
    p_a = np.full(len(pt), flat) if flat is not None else 1.0 / (1.0 + np.exp(18.0 * (pt - switch_at)))
    n = np.maximum(1, rng.poisson(15.0, len(pt)))
    a = rng.binomial(n, p_a)
    return a.astype(np.float32), (n - a).astype(np.float32)


def _build(pt, specs, obs, rng):
    cols, tx_ids, gene_ids = [], [], []
    for gid, kw in specs:
        a, b = _pair_counts(pt, 0.5, rng, **kw)
        cols += [a, b]
        tx_ids += [f"{gid}_a", f"{gid}_b"]
        gene_ids += [gid, gid]
    tx_ad = AnnData(X=sp.csr_matrix(np.column_stack(cols)), obs=obs.copy(),
                    var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids))
    genes = [g for g, _ in specs]
    gene_ad = AnnData(X=sp.csr_matrix(np.zeros((len(pt), len(genes)), dtype=np.float32)),
                      obs=obs.copy(), var=pd.DataFrame(index=genes))
    return LongData({"gene": gene_ad, "transcript": tx_ad})


@pytest.fixture
def ldata_single():
    """200 cells, one lineage: G_mid switches at 0.5, G_flat does not."""
    rng = np.random.default_rng(11)
    pt = rng.uniform(0, 1, 200)
    obs = pd.DataFrame({"pt": pt}, index=[f"c_{i}" for i in range(200)])
    ld = _build(pt, [("G_mid", {}), ("G_flat", {"flat": 0.85})], obs, rng)
    tl.traj_switch(ld, pseudotime_key="pt")
    return ld


@pytest.fixture
def ldata_two_lineage():
    """120 cells, two lineages; G1 switches in lineA only."""
    rng = np.random.default_rng(13)
    pt = rng.uniform(0, 1, 120)
    lineage = np.array(["lineA"] * 60 + ["lineB"] * 60)
    obs = pd.DataFrame({"pt": pt, "lineage": pd.Categorical(lineage)},
                       index=[f"c_{i}" for i in range(120)])
    a1, b1 = _pair_counts(pt[:60], 0.5, rng)
    a2, b2 = _pair_counts(pt[60:], 0.5, rng, flat=0.85)
    tx_ad = AnnData(X=sp.csr_matrix(np.column_stack([np.r_[a1, a2], np.r_[b1, b2]])),
                    obs=obs.copy(), var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["G1_a", "G1_b"]))
    gene_ad = AnnData(X=sp.csr_matrix(np.zeros((120, 1), dtype=np.float32)), obs=obs.copy(),
                      var=pd.DataFrame(index=["G1"]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.traj_switch(ld, pseudotime_key="pt", lineage_key="lineage")
    return ld


class TestCurves:
    def test_switched_gene(self, ldata_single, tmp_path):
        out = tmp_path / "c.png"
        ax = pl.traj_switch_curves(ldata_single, "G_mid", show=False, save=out)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert out.stat().st_size > 0
        assert len(ax.lines) == 3  # two transcript curves + the switch-point line
        assert "G_mid_a → G_mid_b" in ax.get_title()
        assert "p_adj" in ax.get_title()

    def test_flat_gene_has_no_switch_line(self, ldata_single):
        ax = pl.traj_switch_curves(ldata_single, "G_flat", legend=False, show=False)
        assert len(ax.lines) == 2
        assert "no dominance flip" in ax.get_title()
        assert ax.get_legend() is None

    def test_passes_ax_n_bins_and_kwargs(self, ldata_single):
        _, ax = plt.subplots()
        out = pl.traj_switch_curves(ldata_single, "G_mid", n_bins=5, ax=ax, show=False, marker="o")
        assert out is ax
        assert len(ax.lines[0].get_xdata()) == 5
        assert ax.lines[0].get_marker() == "o"

    def test_specific_lineage(self, ldata_two_lineage):
        ax = pl.traj_switch_curves(ldata_two_lineage, "G1", lineage="lineA", show=False)
        assert len(ax.lines) == 3

    @pytest.mark.parametrize(("gene", "lineage"), [("G_not_here", "all"), ("G_mid", "lineX")])
    def test_unknown_row_raises(self, ldata_single, gene, lineage):
        with pytest.raises(KeyError):
            pl.traj_switch_curves(ldata_single, gene, lineage=lineage, show=False)

    def test_missing_payload_raises(self, ldata_single):
        del ldata_single.mod["gene"].uns["traj_switch"]
        with pytest.raises(ValueError, match="not found"):
            pl.traj_switch_curves(ldata_single, "G_mid", show=False)


class TestHeatmap:
    def test_returns_figure_and_saves(self, ldata_single, tmp_path):
        out = tmp_path / "h.png"
        fig = pl.traj_switch_heatmap(ldata_single, show=False, save=out)
        assert isinstance(fig, matplotlib.figure.Figure)
        assert out.stat().st_size > 0
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert labels == ["G_mid"]

    def test_significant_only_false_and_top_n(self, ldata_single):
        fig = pl.traj_switch_heatmap(ldata_single, significant_only=False, top_n=2, show=False)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert set(labels) == {"G_mid", "G_flat"}
        fig = pl.traj_switch_heatmap(ldata_single, significant_only=False, top_n=1, show=False)
        assert len(fig.axes[0].get_yticklabels()) == 1

    def test_rank_by_delta_pi_ax_and_kwargs(self, ldata_single):
        _, ax = plt.subplots()
        fig = pl.traj_switch_heatmap(ldata_single, rank_by="delta_pi", ax=ax, show=False, cmap="magma")
        assert fig is ax.figure
        assert ax.images[0].get_cmap().name == "magma"

    def test_per_lineage(self, ldata_two_lineage):
        fig = pl.traj_switch_heatmap(ldata_two_lineage, lineage="lineA", show=False)
        assert len(fig.axes[0].get_yticklabels()) == 1
        with pytest.raises(ValueError, match="no rows"):
            pl.traj_switch_heatmap(ldata_two_lineage, lineage="lineB", show=False)

    def test_unknown_lineage_raises(self, ldata_single):
        with pytest.raises(KeyError):
            pl.traj_switch_heatmap(ldata_single, lineage="not_all", show=False)
