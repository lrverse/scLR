"""Tests for ``sclr.pl.tracks``, the isoform-summary plots and ``pl.umap``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr import LongData, pl, pp
from sclr.pl._coords import mapper_from_gene
from tests._fixtures.builders import make_catalog, make_ldata


@pytest.fixture
def ldata_with_catalog(gene_adata, tx_adata, minimal_catalog):
    return LongData({"gene": gene_adata, "transcript": tx_adata}, catalog=minimal_catalog)


@pytest.fixture
def ld(ldata_with_catalog):
    """Proportion layer + a two-level 'cluster' column."""
    pp.normalize_proportion(ldata_with_catalog)
    n = ldata_with_catalog.n_obs
    ldata_with_catalog.mod["gene"].obs["cluster"] = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    return ldata_with_catalog


def _gene_with_at_least_n_transcripts(ldata, n: int = 2) -> str:
    counts = ldata.mod["transcript"].var["gene_id"].value_counts()
    eligible = counts[counts >= n].index.tolist()
    assert eligible, f"fixture has no gene with >={n} transcripts"
    return eligible[0]


class TestTracks:
    def test_returns_ggplot(self, ldata_with_catalog):
        from ggplot2_py.plot import GGPlot, ggplot_build
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        p = pl.tracks(ldata_with_catalog, gene=gene)
        assert isinstance(p, GGPlot)
        built = ggplot_build(p)
        assert any((d is not None and not d.empty) for d in built.data)

    def test_no_catalog_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match=r"ldata\.catalog is required"):
            pl.tracks(ld, gene="ENSG00000000")

    def test_unknown_gene_raises(self, ldata_with_catalog):
        with pytest.raises(ValueError, match="not in catalog"):
            pl.tracks(ldata_with_catalog, gene="ENSG_DOES_NOT_EXIST")

    def test_explicit_transcripts_subset(self, ldata_with_catalog):
        from ggplot2_py.plot import ggplot_build
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog, n=2)
        all_tx = ldata_with_catalog.catalog.transcripts.index[
            ldata_with_catalog.catalog.transcripts["gene_id"] == gene
        ].tolist()
        p = pl.tracks(ldata_with_catalog, gene=gene, transcripts=all_tx[:1])
        built = ggplot_build(p)
        ys = set()
        for d in built.data:
            if d is not None and "y" in d.columns:
                ys.update(pd.unique(d["y"]).tolist())
        assert len(ys) == 1

    def test_save_writes_file(self, ldata_with_catalog, tmp_path):
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        out = tmp_path / "track.png"
        pl.tracks(ldata_with_catalog, gene=gene, save=str(out))
        assert out.exists()
        assert out.stat().st_size > 0


    def test_longest_isoform_on_top_and_productivity_suffix(self):
        from ggplot2_py.plot import ggplot_build

        cat = make_catalog(
            {
                "TX_short": [(100, 250), (500, 600)],
                "TX_long": [(100, 250), (500, 600), (700, 800)],
            },
            gene_of={"TX_short": "G", "TX_long": "G"},
        )
        ld = make_ldata(4, {"G": 2}, obs={"cluster": ["A", "A", "B", "B"]}, catalog=cat, seed=0)
        built = ggplot_build(pl.tracks(ld, "G"))
        boxes = pd.concat([d for d in built.data if d is not None and "xmin" in d.columns])
        top = boxes.loc[boxes["xmin"] == boxes["xmin"].max(), "y"]
        assert (top == boxes["y"].max()).all()
        assert boxes["y"].nunique() == 2

        ld.catalog.transcripts["productivity"] = ["PTC", "PRO"]
        p_prod = pl.tracks(ld, "G", productivity_col="productivity")
        assert {str(c) for layer in p_prod.layers for c in layer.data["y"].cat.categories} == {
            "TX_short [PTC]", "TX_long [PRO]",
        }
        p_plain = pl.tracks(ld, "G", productivity_col=None)
        assert {str(c) for layer in p_plain.layers for c in layer.data["y"].cat.categories} == {
            "TX_short", "TX_long",
        }

    def test_mapper_from_gene(self):
        cat = make_catalog({"T1": [(1000, 1199), (3000, 3499), (5000, 5299)]}, gene_of={"T1": "G1"})
        m = mapper_from_gene(cat, "G1", intron_scale=0.1)
        assert m.genomic_extent[0] == 1000
        assert m.display_extent[0] == 0.0


class TestIsoformSummary:
    @pytest.mark.parametrize("fn", [pl.isoform_heatmap, pl.isoform_dotplot, pl.isoform_stacked_bar])
    def test_returns_axes(self, ld, fn):
        gene = _gene_with_at_least_n_transcripts(ld)
        ax = fn(ld, gene, "cluster", show=False)
        assert isinstance(ax, Axes)

    @pytest.mark.parametrize("fn", [pl.isoform_heatmap, pl.isoform_dotplot, pl.isoform_stacked_bar])
    def test_accepts_external_ax(self, ld, fn):
        gene = _gene_with_at_least_n_transcripts(ld)
        _, ax = plt.subplots()
        assert fn(ld, gene, "cluster", ax=ax, show=False) is ax

    def test_violin_returns_fig_and_axes(self, ld):
        gene = _gene_with_at_least_n_transcripts(ld)
        fig, axes = pl.isoform_violin(ld, gene, "cluster", show=False)
        assert isinstance(fig, Figure)
        assert axes
        assert all(isinstance(a, Axes) for a in axes)

    def test_missing_layer_raises(self, ldata_with_catalog):
        ldata_with_catalog.mod["gene"].obs["cluster"] = "A"
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        with pytest.raises(ValueError, match="normalize_proportion"):
            pl.isoform_heatmap(ldata_with_catalog, gene, "cluster", show=False)

    def test_unknown_groupby_raises(self, ld):
        gene = _gene_with_at_least_n_transcripts(ld)
        with pytest.raises(KeyError):
            pl.isoform_heatmap(ld, gene, "not_a_col", show=False)

    def test_bars_sum_to_one_over_detected_cells(self, ld):
        """A cell that never detected the gene is dropped from the mean, so bars sum to 1.

        Such a cell has all-zero proportions.
        """
        gene = _gene_with_at_least_n_transcripts(ld)
        tx = ld.mod["transcript"]
        cols = [i for i, t in enumerate(tx.var_names)
                if t in set(ld.catalog.transcripts_of_gene(gene))]
        P = tx.layers["proportion"]
        P = P.toarray() if hasattr(P, "toarray") else np.asarray(P)
        P[0, cols] = 0.0
        tx.layers["proportion"] = P

        def totals(ax):
            return sum(np.array([b.get_height() for b in c]) for c in ax.containers)

        ax = pl.isoform_stacked_bar(ld, gene, "cluster", show=False)
        assert np.allclose(totals(ax), 1.0, atol=1e-6)
        ax = pl.isoform_stacked_bar(ld, gene, "cluster", undetected="zero", show=False)
        assert totals(ax).min() < 1.0


class TestUmap:
    def test_no_x_umap_raises(self, ldata_with_catalog):
        with pytest.raises(KeyError, match="X_umap"):
            pl.umap(ldata_with_catalog, show=False)

    def test_unknown_modality_raises(self, ldata_with_catalog):
        with pytest.raises(ValueError, match="modality"):
            pl.umap(ldata_with_catalog, modality="nope", show=False)


class TestIsoformHeatmapPerCell:
    @staticmethod
    def _ld():
        ld = make_ldata(3, {"G1": 2, "G2": 2}, seed=0)
        ld.mod["gene"].obs["cluster"] = ["A", "A", "B"]
        pp.normalize_proportion(ld)
        return ld

    def test_renders(self):
        fig = pl.isoform_heatmap_percell(self._ld(), "G1", groupby="cluster", show=False)
        assert isinstance(fig, Figure)

    def test_no_gene_raises(self):
        with pytest.raises(ValueError, match="no transcripts"):
            pl.isoform_heatmap_percell(self._ld(), "NONEXISTENT", groupby="cluster", show=False)
