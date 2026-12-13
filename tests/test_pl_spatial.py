"""Tests for ``sclr.pl.spatial``, ``sclr.pl.spatial_isoform`` and ``sclr.pl.spatial_isoform_pie``."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import Wedge

from sclr import LongData, pl, pp
from tests._fixtures.builders import make_ldata


@pytest.fixture
def ldata_spatial(gene_adata, tx_adata):
    """Spatial coords on ``gene``; a categorical ``region`` and a continuous ``score``."""
    rng = np.random.default_rng(0)
    gene_adata.obsm["spatial"] = rng.uniform(0, 100, size=(gene_adata.n_obs, 2))
    gene_adata.obs["region"] = pd.Categorical(
        rng.choice(["A", "B", "C"], size=gene_adata.n_obs), categories=["A", "B", "C"],
    )
    gene_adata.obs["score"] = rng.normal(0, 1, gene_adata.n_obs)
    return LongData({"gene": gene_adata, "transcript": tx_adata})


class TestSmoke:
    @pytest.mark.parametrize("value", ["gene0", "score", "region"])
    def test_returns_axes(self, ldata_spatial, value):
        if value == "gene0":
            value = ldata_spatial.mod["gene"].var_names[0]
        ax = pl.spatial(ldata_spatial, value, show=False)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert ax.get_title() == value

    def test_categorical_legend_and_off(self, ldata_spatial):
        ax = pl.spatial(ldata_spatial, "region", show=False)
        assert len(ax.get_legend().get_texts()) == 3
        ax = pl.spatial(ldata_spatial, "region", legend=False, show=False)
        assert ax.get_legend() is None

    def test_user_ax_title_colorbar_label(self, ldata_spatial, tmp_path):
        _, ax = plt.subplots()
        out = pl.spatial(ldata_spatial, "score", ax=ax, show=False, title="T",
                         size=15, colorbar_label="my label", save=tmp_path / "sp.png")
        assert out is ax
        assert ax.get_title() == "T"
        assert ax.figure.axes[-1].get_ylabel() == "my label"
        assert (tmp_path / "sp.png").stat().st_size > 0

    def test_scanpy_kwargs_pass_through(self, ldata_spatial):
        ax = pl.spatial(ldata_spatial, "score", show=False, cmap="magma", vmin=-0.5,
                        vmax=0.5, frameon=True)
        assert ax.spines["bottom"].get_visible()


class TestDispatch:
    def test_transcript_value_with_layer(self, ldata_spatial):
        tx = ldata_spatial.mod["transcript"]
        tx.layers["log"] = tx.X.copy()
        tx.layers["log"].data = np.log1p(tx.layers["log"].data)
        ax = pl.spatial(ldata_spatial, tx.var_names[0], modality="transcript",
                        layer="log", show=False, spatial_key="spatial")
        assert ax.get_title() == tx.var_names[0]

    @pytest.mark.parametrize(("kwargs", "exc", "match"), [
        ({"value": "anything", "modality": "junction"}, ValueError, "modality"),
        ({"value": "DEFINITELY_NOT_REAL"}, ValueError, "not found"),
        ({"value": "score", "spatial_key": "X_nope"}, KeyError, "X_nope"),
    ])
    def test_bad_inputs_raise(self, ldata_spatial, kwargs, exc, match):
        with pytest.raises(exc, match=match):
            pl.spatial(ldata_spatial, show=False, **kwargs)

    def test_unknown_layer_raises(self, ldata_spatial):
        tx_id = ldata_spatial.mod["transcript"].var_names[0]
        with pytest.raises(KeyError, match="not_a_layer"):
            pl.spatial(ldata_spatial, tx_id, modality="transcript", layer="not_a_layer",
                       show=False)

    def test_custom_spatial_key(self, ldata_spatial):
        gene = ldata_spatial.mod["gene"]
        gene.obsm["X_spatial"] = gene.obsm.pop("spatial")
        ax = pl.spatial(ldata_spatial, "score", spatial_key="X_spatial", show=False)
        assert ax is not None


def _ld_isoforms(n_cells: int, seed: int) -> LongData:
    """G1 has two isoforms; spatial coordinates mirrored onto every modality."""
    ld = make_ldata(n_cells, {"G1": 2, "G2": 1, "G3": 1}, seed=seed)
    pp.normalize_proportion(ld)
    ld.mod["gene"].obsm["spatial"] = np.random.default_rng(seed).uniform(0, 100, (n_cells, 2))
    pp.mirror_obsm(ld, "spatial")
    return ld


class TestSpatialIsoform:
    def test_one_panel_per_isoform(self):
        fig = pl.spatial_isoform(_ld_isoforms(20, seed=10), "G1", show=False)
        titles = [ax.get_title() for ax in fig.axes]
        assert any("G1_0" in t for t in titles)
        assert any("G1_1" in t for t in titles)

    def test_psi_normalize(self):
        fig = pl.spatial_isoform(_ld_isoforms(10, seed=1), "G1", normalize="psi", show=False)
        assert fig.axes

    def test_no_isoforms_raises(self):
        with pytest.raises(ValueError, match="transcripts"):
            pl.spatial_isoform(_ld_isoforms(5, seed=0), "NONEXISTENT_GENE", show=False)

    def test_missing_coords_raises(self):
        ld = _ld_isoforms(5, seed=0)
        for ad in ld.mod.values():
            del ad.obsm["spatial"]
        with pytest.raises(KeyError, match="spatial"):
            pl.spatial_isoform(ld, "G1", show=False)


class TestSpatialIsoformPie:
    def test_draws_wedges(self):
        ax = pl.spatial_isoform_pie(_ld_isoforms(10, seed=1), "G1", show=False)
        assert any(isinstance(p, Wedge) for p in ax.patches)

    def test_top_n_capped(self):
        ld = make_ldata(10, {"G1": 3, "G2": 1}, seed=1)
        pp.normalize_proportion(ld)
        ld.mod["gene"].obsm["spatial"] = np.random.default_rng(1).uniform(0, 100, (10, 2))
        pp.mirror_obsm(ld, "spatial")
        ax = pl.spatial_isoform_pie(ld, "G1", top_n=1, show=False)
        wedges = [p for p in ax.patches if isinstance(p, Wedge)]
        assert len(wedges) > 0
        legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert len(legend_labels) == 2
        assert "_other" in legend_labels
