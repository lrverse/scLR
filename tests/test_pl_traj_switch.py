"""Tests for ``sclr.pl.traj_switch_curves`` and ``sclr.pl.traj_switch_heatmap``.

Reuses synthetic fixtures similar in spirit to ``test_tl_traj_switch.py``
but trimmed for plotting needs (smaller per-fixture, but enough
switching genes to drive the heatmap top-N selection).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pl as pl
import sclr.tl as tl
from sclr import LongData
from sclr._exceptions import ValidationError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _logistic_switch(
    pt: np.ndarray, switch_at: float, n_mean: float,
    rng: np.random.Generator, sharpness: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    p_a = 1.0 / (1.0 + np.exp(sharpness * (pt - switch_at)))
    a = np.empty(len(pt), dtype=np.int32)
    b = np.empty(len(pt), dtype=np.int32)
    for i, p in enumerate(p_a):
        n = max(1, int(rng.poisson(n_mean)))
        a[i] = int(rng.binomial(n, p))
        b[i] = n - a[i]
    return a, b


def _flat(
    pt: np.ndarray, p_a: float, n_mean: float, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.empty(len(pt), dtype=np.int32)
    b = np.empty(len(pt), dtype=np.int32)
    for i in range(len(pt)):
        n = max(1, int(rng.poisson(n_mean)))
        a[i] = int(rng.binomial(n, p_a))
        b[i] = n - a[i]
    return a, b


@pytest.fixture
def ldata_after_traj_switch():
    """200 cells, single lineage, 4 genes (3 switch at different points + 1 flat)."""
    rng = np.random.default_rng(11)
    n_cells = 200
    pt = rng.uniform(0, 1, n_cells)
    cells = [f"c_{i}" for i in range(n_cells)]

    specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for gid, t_star in (("G_early", 0.3), ("G_mid", 0.5), ("G_late", 0.7)):
        a, b = _logistic_switch(pt, t_star, 15.0, rng)
        specs.append((gid, a, b))
    a_f, b_f = _flat(pt, 0.85, 15.0, rng)
    specs.append(("G_flat", a_f, b_f))

    tx_ids: list[str] = []
    gene_ids: list[str] = []
    cols: list[np.ndarray] = []
    for gid, a, b in specs:
        tx_ids.extend([f"{gid}_a", f"{gid}_b"])
        gene_ids.extend([gid, gid])
        cols.append(a.astype(np.float32))
        cols.append(b.astype(np.float32))
    X = np.column_stack(cols)

    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"pt": pt}, index=cells),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, len(specs)), dtype=np.float32)),
        obs=pd.DataFrame({"pt": pt}, index=cells),
        var=pd.DataFrame(
            {"gene_name": [f"sym_{g}" for g, _, _ in specs]},
            index=[g for g, _, _ in specs],
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.traj_switch(ld, pseudotime_key="pt")
    return ld


@pytest.fixture
def ldata_two_lineage_after_traj_switch():
    """120 cells, 2 lineages, 2 genes (one switches in lineage 'A' only)."""
    rng = np.random.default_rng(13)
    n_per = 60
    pt_a = rng.uniform(0, 1, n_per)
    pt_b = rng.uniform(0, 1, n_per)
    pt = np.concatenate([pt_a, pt_b])
    lineage = np.concatenate(
        [np.array(["lineA"] * n_per), np.array(["lineB"] * n_per)]
    )

    a_n, b_n = _logistic_switch(pt_a, 0.5, 15.0, rng)
    a_b, b_b = _flat(pt_b, 0.85, 15.0, rng)
    g1_a = np.concatenate([a_n, a_b])
    g1_b = np.concatenate([b_n, b_b])
    a_n2, b_n2 = _logistic_switch(pt_a, 0.5, 15.0, rng)
    a_b2, b_b2 = _logistic_switch(pt_b, 0.5, 15.0, rng)
    g2_a = np.concatenate([a_n2, a_b2])
    g2_b = np.concatenate([b_n2, b_b2])

    cells = [f"c_{i}" for i in range(len(pt))]
    tx_ids = ["G1_a", "G1_b", "G2_a", "G2_b"]
    gene_ids = ["G1", "G1", "G2", "G2"]
    X = np.column_stack([g1_a, g1_b, g2_a, g2_b]).astype(np.float32)
    obs = pd.DataFrame({
        "pt": pt,
        "lineage": pd.Categorical(lineage, categories=["lineA", "lineB"]),
    }, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((len(pt), 2), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(
            {"gene_name": ["sym_G1", "sym_G2"]}, index=["G1", "G2"],
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.traj_switch(ld, pseudotime_key="pt", lineage_key="lineage")
    return ld


# ---------------------------------------------------------------------------
# traj_switch_curves
# ---------------------------------------------------------------------------


class TestCurvesSmoke:
    def test_returns_axes(self, ldata_after_traj_switch):
        ax = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_mid", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_saves_file(self, ldata_after_traj_switch, tmp_path):
        out = tmp_path / "c.png"
        ax = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_mid", show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_after_traj_switch):
        fig, ax = plt.subplots()
        out = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_mid", ax=ax, show=False,
        )
        assert out is ax
        plt.close(fig)


class TestCurvesBehaviour:
    def test_switch_point_overlay_drawn(self, ldata_after_traj_switch):
        ax = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_mid",
            show_scatter=False, show=False,
        )
        # An axvline is added to ax.lines for the switch_point.
        assert len(ax.lines) >= 1
        # Title carries the BH-adjusted significance marker
        assert "*" in ax.get_title()
        plt.close(ax.figure)

    def test_no_switch_point_for_flat_gene(self, ldata_after_traj_switch):
        ax = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_flat",
            show_scatter=False, show=False,
        )
        # Flat gene has no switch point overlay
        # (only the two transcript curves are drawn).
        # We assert no axvline is drawn → ax.lines only contains the curves.
        # Each transcript is a Line2D so there should be exactly 2.
        assert len(ax.lines) == 2
        assert "no dominance flip" in ax.get_title()
        plt.close(ax.figure)

    def test_scatter_toggle(self, ldata_after_traj_switch):
        ax_with = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_mid",
            show_scatter=True, show=False,
        )
        n_with = len(ax_with.collections)
        plt.close(ax_with.figure)
        ax_without = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_mid",
            show_scatter=False, show=False,
        )
        n_without = len(ax_without.collections)
        plt.close(ax_without.figure)
        # With scatter we add per-transcript PathCollections
        assert n_with > n_without

    def test_custom_n_bins_override(self, ldata_after_traj_switch):
        # Smaller bins → coarser curve, still draws
        ax = pl.traj_switch_curves(
            ldata_after_traj_switch, gene="G_mid",
            n_bins=10, show=False,
        )
        assert ax is not None
        plt.close(ax.figure)


class TestCurvesValidation:
    def test_missing_payload(self, ldata_after_traj_switch):
        del ldata_after_traj_switch.gene.uns["traj_switch"]
        with pytest.raises(ValidationError, match="no key"):
            pl.traj_switch_curves(
                ldata_after_traj_switch, gene="G_mid", show=False,
            )

    def test_unknown_gene(self, ldata_after_traj_switch):
        with pytest.raises(ValidationError, match="gene"):
            pl.traj_switch_curves(
                ldata_after_traj_switch, gene="G_not_here", show=False,
            )

    def test_unknown_lineage_in_single_mode(self, ldata_after_traj_switch):
        with pytest.raises(ValidationError, match="lineage"):
            pl.traj_switch_curves(
                ldata_after_traj_switch, gene="G_mid",
                lineage="not_all", show=False,
            )

    def test_invalid_smoothing_method(self, ldata_after_traj_switch):
        with pytest.raises(ValidationError, match="smoothing"):
            pl.traj_switch_curves(
                ldata_after_traj_switch, gene="G_mid",
                smoothing="lowess", show=False,
            )

    def test_n_bins_too_small(self, ldata_after_traj_switch):
        with pytest.raises(ValidationError, match="n_bins"):
            pl.traj_switch_curves(
                ldata_after_traj_switch, gene="G_mid",
                n_bins=2, show=False,
            )


class TestCurvesMultiLineage:
    def test_specific_lineage(self, ldata_two_lineage_after_traj_switch):
        ax = pl.traj_switch_curves(
            ldata_two_lineage_after_traj_switch, gene="G1",
            lineage="lineA", show=False,
        )
        # The switched lineage shows a switch_point line
        assert len(ax.lines) >= 1
        plt.close(ax.figure)

    def test_lineage_must_be_specified_in_multi_mode(
        self, ldata_two_lineage_after_traj_switch,
    ):
        # Default 'all' is invalid because lineage_key is set
        with pytest.raises(ValidationError, match="lineage"):
            pl.traj_switch_curves(
                ldata_two_lineage_after_traj_switch, gene="G1",
                show=False,
            )


# ---------------------------------------------------------------------------
# traj_switch_heatmap
# ---------------------------------------------------------------------------


class TestHeatmapSmoke:
    def test_returns_figure(self, ldata_after_traj_switch):
        fig = pl.traj_switch_heatmap(
            ldata_after_traj_switch, top_n=3, show=False,
        )
        assert fig is not None
        plt.close(fig)

    def test_saves_file(self, ldata_after_traj_switch, tmp_path):
        out = tmp_path / "h.png"
        fig = pl.traj_switch_heatmap(
            ldata_after_traj_switch, top_n=3, show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(fig)


class TestHeatmapBehaviour:
    def test_top_n_caps_row_count(self, ldata_after_traj_switch):
        fig = pl.traj_switch_heatmap(
            ldata_after_traj_switch, top_n=2,
            significant_only=False, show=False,
        )
        ax = fig.axes[0]
        # 2 rows
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        assert len(ylabels) == 2
        plt.close(fig)

    def test_significant_only_filter(self, ldata_after_traj_switch):
        # 3 of 4 genes are switched; G_flat is not — significant_only
        # excludes the flat one
        fig = pl.traj_switch_heatmap(
            ldata_after_traj_switch, top_n=10,
            significant_only=True, show=False,
        )
        ax = fig.axes[0]
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        assert "G_flat" not in ylabels
        plt.close(fig)

    def test_label_with_gene_name(self, ldata_after_traj_switch):
        fig = pl.traj_switch_heatmap(
            ldata_after_traj_switch, top_n=3,
            label_with="gene_name", show=False,
        )
        ax = fig.axes[0]
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        assert all(lab.startswith("sym_") for lab in ylabels)
        plt.close(fig)

    def test_rank_by_delta_pi(self, ldata_after_traj_switch):
        fig = pl.traj_switch_heatmap(
            ldata_after_traj_switch, top_n=3,
            rank_by="delta_pi", show=False,
        )
        plt.close(fig)


class TestHeatmapValidation:
    def test_missing_payload(self, ldata_after_traj_switch):
        del ldata_after_traj_switch.gene.uns["traj_switch"]
        with pytest.raises(ValidationError, match="no key"):
            pl.traj_switch_heatmap(ldata_after_traj_switch, show=False)

    def test_unknown_lineage(self, ldata_after_traj_switch):
        with pytest.raises(ValidationError, match="lineage"):
            pl.traj_switch_heatmap(
                ldata_after_traj_switch, lineage="not_all", show=False,
            )

    def test_unknown_rank_by(self, ldata_after_traj_switch):
        with pytest.raises(ValidationError, match="rank_by"):
            pl.traj_switch_heatmap(
                ldata_after_traj_switch, rank_by="not_a_col", show=False,
            )

    def test_no_rows_after_filter(self, ldata_after_traj_switch):
        # Force significance threshold so high that nothing passes
        df = ldata_after_traj_switch.gene.uns["traj_switch"]["results"]
        df["significant"] = False
        with pytest.raises(ValidationError, match="no rows"):
            pl.traj_switch_heatmap(
                ldata_after_traj_switch, significant_only=True, show=False,
            )


class TestHeatmapMultiLineage:
    def test_per_lineage_selection(self, ldata_two_lineage_after_traj_switch):
        fig_a = pl.traj_switch_heatmap(
            ldata_two_lineage_after_traj_switch,
            lineage="lineA", significant_only=True, show=False,
        )
        plt.close(fig_a)
        fig_b = pl.traj_switch_heatmap(
            ldata_two_lineage_after_traj_switch,
            lineage="lineB", significant_only=True, show=False,
        )
        plt.close(fig_b)
