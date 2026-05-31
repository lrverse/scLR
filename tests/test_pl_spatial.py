"""Tests for ``sclr.pl.spatial``.

We exercise the matplotlib fallback in full (no squidpy required) and
gate the squidpy delegation behind ``pytest.importorskip``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest

import sclr.pl as pl
from sclr import LongData


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_spatial(gene_adata, tx_adata):
    """Container with a 2-D spatial obsm on the gene modality."""
    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 100, size=(gene_adata.n_obs, 2)).astype(float)
    gene_adata.obsm["spatial"] = coords
    return LongData({"gene": gene_adata, "transcript": tx_adata})


@pytest.fixture
def ldata_spatial_with_obs(ldata_spatial):
    """Add a categorical 'region' and a continuous 'score' obs column."""
    n = ldata_spatial.n_obs
    rng = np.random.default_rng(1)
    ldata_spatial.mod["gene"].obs["region"] = pd.Categorical(
        rng.choice(["A", "B", "C"], size=n),
        categories=["A", "B", "C"], ordered=False,
    )
    ldata_spatial.mod["gene"].obs["score"] = rng.normal(0, 1, n)
    return ldata_spatial


# ---------------------------------------------------------------------------
# Smoke + return contract
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_continuous_gene_value(self, ldata_spatial):
        gene_id = ldata_spatial.mod["gene"].var_names[0]
        ax = pl.spatial(ldata_spatial, value=gene_id, show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_continuous_obs_score(self, ldata_spatial_with_obs):
        ax = pl.spatial(ldata_spatial_with_obs, value="score", show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_categorical_obs_region(self, ldata_spatial_with_obs):
        ax = pl.spatial(ldata_spatial_with_obs, value="region", show=False)
        # legend should have been created with 3 entries
        leg = ax.get_legend()
        assert leg is not None
        assert len(leg.get_texts()) == 3
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_spatial):
        gene_id = ldata_spatial.mod["gene"].var_names[0]
        fig, ax = plt.subplots()
        out = pl.spatial(ldata_spatial, value=gene_id, ax=ax, show=False)
        assert out is ax
        plt.close(fig)

    def test_saves_file(self, ldata_spatial, tmp_path):
        gene_id = ldata_spatial.mod["gene"].var_names[0]
        out = tmp_path / "sp.png"
        ax = pl.spatial(ldata_spatial, value=gene_id, show=False, save=out)
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Modality dispatch
# ---------------------------------------------------------------------------


class TestDispatch:
    def test_explicit_modality_override(self, ldata_spatial):
        tx_id = ldata_spatial.mod["transcript"].var_names[0]
        ax = pl.spatial(
            ldata_spatial, value=tx_id, modality="transcript", show=False,
        )
        plt.close(ax.figure)

    def test_modality_override_missing_raises(self, ldata_spatial):
        with pytest.raises(ValueError):
            pl.spatial(ldata_spatial, value="anything", modality="junction", show=False)

    def test_value_not_found_raises(self, ldata_spatial):
        with pytest.raises(ValueError, match="not found"):
            pl.spatial(ldata_spatial, value="DEFINITELY_NOT_REAL", show=False)

    def test_obs_first_routes_to_obs(self, ldata_spatial_with_obs):
        # "score" exists only in obs → routes there
        ax = pl.spatial(ldata_spatial_with_obs, value="score", show=False)
        # Continuous → colorbar should be present
        assert any(
            "colorbar" in str(type(child)).lower()
            for child in ax.figure.get_children()
        ) or len(ax.figure.axes) >= 2  # cbar is a separate axes
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Continuous-coloring behaviors
# ---------------------------------------------------------------------------


class TestContinuous:
    def test_vmin_vmax_clip(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            vmin=-0.5, vmax=0.5, show=False,
        )
        plt.close(ax.figure)

    def test_vcenter_two_slope(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            vcenter=0.0, show=False,
        )
        plt.close(ax.figure)

    def test_colorbar_off(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            colorbar=False, show=False,
        )
        # No additional colorbar axes; just the main one
        assert len(ax.figure.axes) == 1
        plt.close(ax.figure)

    def test_custom_cmap(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            cmap="magma", show=False,
        )
        plt.close(ax.figure)

    def test_nan_drawn_with_na_color(self, ldata_spatial_with_obs):
        # Make some scores NaN
        ldata_spatial_with_obs.mod["gene"].obs["score"] = (
            ldata_spatial_with_obs.mod["gene"].obs["score"]
            .where(np.arange(ldata_spatial_with_obs.n_obs) >= 5)  # first 5 → NaN
        )
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            na_color="#aaaaaa", show=False,
        )
        # Two scatter collections: NaN background + finite
        assert len(ax.collections) == 2
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Categorical behaviors
# ---------------------------------------------------------------------------


class TestCategorical:
    def test_groups_subset(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="region",
            groups=["A"], show=False,
        )
        # background (non-A) + foreground (A) → 2 collections
        assert len(ax.collections) == 2
        plt.close(ax.figure)

    def test_legend_off(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="region",
            legend=False, show=False,
        )
        assert ax.get_legend() is None
        plt.close(ax.figure)

    def test_legend_right_margin(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="region",
            legend_loc="right margin", show=False,
        )
        leg = ax.get_legend()
        # The bbox_to_anchor was set to outside the axes
        assert leg is not None
        plt.close(ax.figure)

    def test_custom_palette(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="region",
            palette={"A": "#ff0000", "B": "#00ff00", "C": "#0000ff"},
            show=False,
        )
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Axes / frame behavior
# ---------------------------------------------------------------------------


class TestFrame:
    def test_frameon_false_hides_spines(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            frameon=False, show=False,
        )
        for side in ("top", "right", "bottom", "left"):
            assert not ax.spines[side].get_visible()
        assert ax.get_xticks().size == 0
        assert ax.get_yticks().size == 0
        plt.close(ax.figure)

    def test_frameon_true_keeps_spines(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            frameon=True, show=False,
        )
        assert ax.spines["bottom"].get_visible()
        plt.close(ax.figure)

    def test_invert_y(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            invert_y=True, show=False,
        )
        # When inverted, ylim[0] > ylim[1]
        lo, hi = ax.get_ylim()
        assert lo > hi
        plt.close(ax.figure)

    def test_aspect_equal(self, ldata_spatial_with_obs):
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            aspect_equal=True, show=False,
        )
        # matplotlib stores aspect as the data ratio
        aspect = ax.get_aspect()
        assert aspect == 1.0 or aspect == "equal"
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Coordinate errors
# ---------------------------------------------------------------------------


class TestCoordinates:
    def test_missing_obsm_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="obsm"):
            pl.spatial(ld, value=gene_adata.var_names[0], show=False)

    def test_obsm_wrong_shape_raises(self, ldata_spatial):
        ldata_spatial.mod["gene"].obsm["spatial"] = np.zeros((ldata_spatial.n_obs, 1))
        with pytest.raises(ValueError, match="shape"):
            pl.spatial(ldata_spatial, value=ldata_spatial.mod["gene"].var_names[0], show=False)

    def test_custom_spatial_key(self, ldata_spatial):
        # Move coords to a custom key
        ldata_spatial.mod["gene"].obsm["X_spatial"] = ldata_spatial.mod["gene"].obsm.pop("spatial")
        ax = pl.spatial(
            ldata_spatial, value=ldata_spatial.mod["gene"].var_names[0],
            spatial_key="X_spatial", show=False,
        )
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Layer routing for var-source values
# ---------------------------------------------------------------------------


class TestLayer:
    def test_layer_reads_alternate_data(self, ldata_spatial):
        # Make a "log" layer that's clearly different from X
        ldata_spatial.mod["transcript"].layers["log"] = ldata_spatial.mod["transcript"].X.copy()
        ldata_spatial.mod["transcript"].layers["log"].data = np.log1p(ldata_spatial.mod["transcript"].layers["log"].data)
        tx_id = ldata_spatial.mod["transcript"].var_names[0]
        ax = pl.spatial(
            ldata_spatial, value=tx_id, modality="transcript",
            layer="log", show=False,
        )
        plt.close(ax.figure)

    def test_unknown_layer_raises(self, ldata_spatial):
        tx_id = ldata_spatial.mod["transcript"].var_names[0]
        with pytest.raises(ValueError, match="layer"):
            pl.spatial(
                ldata_spatial, value=tx_id, modality="transcript",
                layer="not_a_layer", show=False,
            )


# ---------------------------------------------------------------------------
# Squidpy delegation (only when installed)
# ---------------------------------------------------------------------------


class TestSquidpyDelegation:
    def test_use_squidpy_false_uses_matplotlib(self, ldata_spatial_with_obs):
        # Even if squidpy were importable, use_squidpy=False forces fallback
        ax = pl.spatial(
            ldata_spatial_with_obs, value="score",
            sdata="something_truthy", use_squidpy=False, show=False,
        )
        plt.close(ax.figure)

    def test_use_squidpy_true_requires_squidpy(self, ldata_spatial_with_obs):
        try:
            import squidpy  # noqa: F401
            pytest.skip("squidpy is installed; cannot test ImportError branch")
        except ImportError:
            pass
        with pytest.raises(ImportError, match="squidpy"):
            pl.spatial(
                ldata_spatial_with_obs, value="score",
                use_squidpy=True, show=False,
            )
