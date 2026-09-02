"""Tests for ``sclr.pl.switch_plot``.

Builds a minimal LongData with a per-cell proportion layer and runs
``tl.switch`` so the plot has both continuous and categorical
``along`` scenarios to draw against.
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_switch_ldata(*, along_dtype: str = "continuous") -> LongData:
    """Build a fixture with a real switch in gene G0.

    along_dtype:
        - "continuous": pseudotime in [0, 1]
        - "categorical": three ordered states "early" / "mid" / "late"
    """
    rng = np.random.default_rng(123)
    n_cells = 60
    cells = [f"c_{i}" for i in range(n_cells)]
    # pseudotime: monotone 0→1
    pt = np.linspace(0, 1, n_cells)

    n_tx_per_gene = 3
    n_genes = 2
    tx_ids = [f"T{g}_{j}" for g in range(n_genes) for j in range(n_tx_per_gene)]
    gene_ids_per_tx = [f"G{g}" for g in range(n_genes) for _ in range(n_tx_per_gene)]
    gene_ids = [f"G{g}" for g in range(n_genes)]

    # Build per-cell proportions for G0 with a switch:
    # T0_0 dominant at early pseudotime, T0_2 dominant at late
    p = np.zeros((n_cells, n_genes * n_tx_per_gene), dtype=np.float32)
    p[:, 0] = (1 - pt) * 0.8 + 0.05
    p[:, 1] = 0.10 + rng.normal(0, 0.01, n_cells)
    p[:, 2] = pt * 0.8 + 0.05
    # Renormalize G0
    s0 = p[:, 0:3].sum(axis=1, keepdims=True)
    p[:, 0:3] = p[:, 0:3] / s0
    # G1: flat 1/3 each
    p[:, 3:6] = 1.0 / 3
    # tiny noise
    p[:, 3:6] += rng.normal(0, 0.005, (n_cells, 3))

    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones_like(p) * 10),  # counts; not used by switch
        obs=pd.DataFrame({}, index=cells),
        var=pd.DataFrame({"gene_id": gene_ids_per_tx}, index=tx_ids),
        layers={"proportion": sp.csr_matrix(p)},
    )

    obs = pd.DataFrame(index=cells)
    if along_dtype == "continuous":
        # Keep the raw pseudotime column for plot-side continuous tests
        # (pl.switch_plot is continuous-capable on its own). Also derive
        # a categorical proxy so tl.switch — categorical-only since v0.2,
        # see tl.traj_switch for proper trajectory tests — has something
        # to run on, populating the uns block the plot reads defaults
        # from.
        obs["pseudotime"] = pt
        stage_labels = pd.qcut(
            pt, q=3, labels=["early", "mid", "late"],
        )
        obs["stage"] = pd.Categorical(
            stage_labels, categories=["early", "mid", "late"], ordered=True,
        )
    elif along_dtype == "categorical":
        labels = (
            ["early"] * (n_cells // 3)
            + ["mid"] * (n_cells // 3)
            + ["late"] * (n_cells - 2 * (n_cells // 3))
        )
        obs["stage"] = pd.Categorical(labels, categories=["early", "mid", "late"], ordered=True)
    else:
        raise ValueError(along_dtype)

    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, n_genes), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=gene_ids),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.switch(ld, along="stage", min_delta_pi=0.1, layer="proportion")
    return ld


@pytest.fixture
def ldata_switch_continuous():
    return _make_switch_ldata(along_dtype="continuous")


@pytest.fixture
def ldata_switch_categorical():
    return _make_switch_ldata(along_dtype="categorical")


# ---------------------------------------------------------------------------
# Smoke + return contract
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_returns_axes_continuous(self, ldata_switch_continuous):
        ax = pl.switch_plot(ldata_switch_continuous, gene="G0", show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_returns_axes_categorical(self, ldata_switch_categorical):
        ax = pl.switch_plot(ldata_switch_categorical, gene="G0", show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_saves_file(self, ldata_switch_continuous, tmp_path):
        out = tmp_path / "s.png"
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0", show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_switch_continuous):
        fig, ax = plt.subplots()
        out = pl.switch_plot(ldata_switch_continuous, gene="G0", ax=ax, show=False)
        assert out is ax
        plt.close(fig)


# ---------------------------------------------------------------------------
# along + bins resolution
# ---------------------------------------------------------------------------


class TestAlongResolution:
    def test_pulls_along_from_params(self, ldata_switch_continuous):
        # User omits along=; the default flows through from tl.switch
        # params, which now point at the categorical 'stage' proxy
        # (numeric along is reserved for tl.traj_switch).
        ax = pl.switch_plot(ldata_switch_continuous, gene="G0", show=False)
        # Either area collections or bar patches are valid evidence that
        # the default-along path drew something.
        assert len(ax.collections) > 0 or len(ax.patches) > 0
        plt.close(ax.figure)

    def test_explicit_along_overrides(self, ldata_switch_continuous):
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0", along="pseudotime",
            bins=3, show=False,
        )
        plt.close(ax.figure)

    def test_no_params_no_along_raises(self, ldata_switch_continuous):
        # Wipe the params['along'] so we can verify the error
        ldata_switch_continuous.mod["gene"].uns["switch"]["params"].pop("along")
        with pytest.raises(ValueError, match="along="):
            pl.switch_plot(ldata_switch_continuous, gene="G0", show=False)

    def test_bins_too_few_raises(self, ldata_switch_continuous):
        with pytest.raises(ValueError, match="bins"):
            pl.switch_plot(
                ldata_switch_continuous, gene="G0", bins=1, show=False,
            )


# ---------------------------------------------------------------------------
# Ordering strategies
# ---------------------------------------------------------------------------


class TestOrdering:
    @pytest.mark.parametrize(
        "ordering", ["switch_endpoint", "dominant_first", "mean_proportion"],
    )
    def test_each_ordering_runs(self, ldata_switch_continuous, ordering):
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            ordering=ordering, show=False,
        )
        plt.close(ax.figure)

    def test_explicit_requires_transcripts(self, ldata_switch_continuous):
        with pytest.raises(ValueError, match="transcripts"):
            pl.switch_plot(
                ldata_switch_continuous, gene="G0",
                ordering="explicit", show=False,
            )

    def test_explicit_with_transcripts(self, ldata_switch_continuous):
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            ordering="explicit",
            transcripts=["T0_2", "T0_1", "T0_0"],
            show=False,
        )
        plt.close(ax.figure)

    def test_unknown_ordering_raises(self, ldata_switch_continuous):
        with pytest.raises(ValueError, match="ordering"):
            pl.switch_plot(
                ldata_switch_continuous, gene="G0",
                ordering="bogus", show=False,
            )


# ---------------------------------------------------------------------------
# Style + palette
# ---------------------------------------------------------------------------


class TestStyle:
    def test_explicit_area_continuous(self, ldata_switch_continuous):
        # Continuous plotting is decoupled from tl.switch; pass the
        # numeric 'pseudotime' column explicitly to exercise the area
        # path of pl.switch_plot.
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            along="pseudotime", style="area", show=False,
        )
        # stackplot creates PolyCollection objects in ax.collections
        assert len(ax.collections) >= 1
        plt.close(ax.figure)

    def test_explicit_bar_continuous(self, ldata_switch_continuous):
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            along="pseudotime", style="bar", show=False,
        )
        # bar plots create Rectangle patches
        assert len(ax.patches) > 0
        plt.close(ax.figure)

    def test_auto_picks_bar_for_categorical(self, ldata_switch_categorical):
        ax = pl.switch_plot(ldata_switch_categorical, gene="G0", show=False)
        assert len(ax.patches) > 0  # bar
        plt.close(ax.figure)

    def test_unknown_style_raises(self, ldata_switch_continuous):
        with pytest.raises(ValueError, match="style"):
            pl.switch_plot(
                ldata_switch_continuous, gene="G0", style="bogus", show=False,
            )

    def test_custom_palette(self, ldata_switch_continuous):
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            palette={"T0_0": "#ff0000", "T0_1": "#00ff00", "T0_2": "#0000ff"},
            show=False,
        )
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Dominant trace + significance annotation
# ---------------------------------------------------------------------------


class TestDominantTrace:
    def test_dominant_trace_drawn(self, ldata_switch_continuous):
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            show_dominant_trace=True, show=False,
        )
        # One trace line drawn on top of the stack
        assert len(ax.lines) >= 1
        plt.close(ax.figure)

    def test_dominant_trace_off(self, ldata_switch_continuous):
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            show_dominant_trace=False, show=False,
        )
        # No trace line
        assert len(ax.lines) == 0
        plt.close(ax.figure)

    def test_significance_star_in_title(self, ldata_switch_continuous):
        # Force a low p_adj so the star appears
        df = ldata_switch_continuous.mod["gene"].uns["switch"]["tables"]["results"]
        df.loc["G0", "p_adj"] = 0.001
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            annotate_significance=True, significance_thresh=0.05, show=False,
        )
        assert "*" in ax.get_title()
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestErrors:
    def test_unknown_gene_raises(self, ldata_switch_continuous):
        # falls through resolve_transcripts_for_gene
        with pytest.raises(ValueError):
            pl.switch_plot(
                ldata_switch_continuous, gene="G_NOPE", show=False,
            )

    def test_layer_missing_raises(self, ldata_switch_continuous):
        del ldata_switch_continuous.mod["transcript"].layers["proportion"]
        with pytest.raises(ValueError, match="layer"):
            pl.switch_plot(
                ldata_switch_continuous, gene="G0", show=False,
            )

    def test_no_switch_results_still_plots(self, ldata_switch_continuous):
        # Wipe results — switch_plot should still draw (no significance star,
        # no dominant trace, but the stack remains valid). Both handles have
        # to go: write_uns_payload points them at one object, so clearing
        # only the top-level mirror is a state it cannot produce.
        payload = ldata_switch_continuous.mod["gene"].uns["switch"]
        empty = payload["tables"]["results"].iloc[0:0]
        payload["tables"]["results"] = empty
        payload["tables"]["results"] = empty
        ax = pl.switch_plot(
            ldata_switch_continuous, gene="G0",
            show_dominant_trace=True, show=False,
        )
        # No trace because dominant_tx_id is None
        assert len(ax.lines) == 0
        plt.close(ax.figure)
