"""Tests for ``sclr.pl`` — smoke + contract.

These plots are visually rich; testing pixel-fidelity is out of scope.
We verify that:

- Each function runs against the synthetic conftest fixtures without
  raising.
- The returned object has the documented shape (Axes vs Figure-dict).
- The catalog-required functions raise ``ValueError`` when no
  catalog is attached.
- ``save=`` writes a file.
- ``show=False`` returns immediately without calling ``plt.show()``
  (no display required for the tests).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402  — must come before pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest

import sclr.pp as pp
import sclr.pl as pl
from sclr import LongData


@pytest.fixture
def ldata_with_catalog(gene_adata, tx_adata, minimal_catalog):
    """Synthetic LongData wired to the minimal catalog."""
    return LongData(
        {"gene": gene_adata, "transcript": tx_adata},
        catalog=minimal_catalog,
    )


@pytest.fixture
def ldata_ready_for_composed(ldata_with_catalog):
    """LongData with proportion layer + a 'cluster' obs column ready for
    atomic isoform-summary plots."""
    pp.normalize_proportion(ldata_with_catalog)
    n = ldata_with_catalog.n_obs
    ldata_with_catalog.mod["gene"].obs["cluster"] = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    return ldata_with_catalog


def _gene_with_at_least_n_transcripts(ldata, n: int = 2) -> str:
    """Pick a gene that has >=n transcripts in the tx modality."""
    counts = ldata.mod["transcript"].var["gene_id"].value_counts()
    eligible = counts[counts >= n].index.tolist()
    assert eligible, f"fixture has no gene with >={n} transcripts"
    return eligible[0]


# ===========================================================================
# tracks
# ===========================================================================


class TestTracks:
    def test_returns_ggplot(self, ldata_with_catalog):
        from ggplot2_py.plot import GGPlot
        from ggplot2_py.plot import ggplot_build
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        p = pl.tracks(ldata_with_catalog, gene=gene)
        assert isinstance(p, GGPlot)
        built = ggplot_build(p)  # builds without error, draws ≥1 box layer
        assert any((d is not None and not d.empty) for d in built.data)

    def test_no_catalog_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError):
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
        p = pl.tracks(
            ldata_with_catalog, gene=gene, transcripts=all_tx[:1])
        # exactly one transcript row drawn (one distinct y level across layers)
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
        assert out.exists() and out.stat().st_size > 0


# ===========================================================================
# Atomic isoform-summary plots — single-Axes per-group × per-transcript
# views with no embedded tracks panel. Combine with pl.tracks in a 2-row
# gridspec if the tracks-on-top layout is needed.
# ===========================================================================


class TestIsoformHeatmap:
    def test_returns_axes(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        ax = pl.isoform_heatmap(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        # imshow → at least one image on the axes
        assert ax.get_images()
        plt.close(ax.figure)

    def test_accepts_external_ax(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        fig, ax = plt.subplots()
        out = pl.isoform_heatmap(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            ax=ax, cbar=False, show=False,
        )
        assert out is ax
        plt.close(fig)

    def test_missing_layer_raises(self, ldata_with_catalog):
        ldata_with_catalog.mod["gene"].obs["cluster"] = ["A"] * ldata_with_catalog.n_obs
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        with pytest.raises(ValueError, match="not found"):
            pl.isoform_heatmap(
                ldata_with_catalog, gene=gene, groupby="cluster", show=False,
            )

    def test_unknown_groupby_raises(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        with pytest.raises((ValueError, KeyError)):
            pl.isoform_heatmap(
                ldata_ready_for_composed, gene=gene,
                groupby="not_a_col", show=False,
            )


class TestIsoformDotplot:
    def test_returns_axes(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        ax = pl.isoform_dotplot(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        # scatter → at least one PathCollection
        assert ax.collections
        plt.close(ax.figure)


class TestIsoformStackedBar:
    def test_returns_axes(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        ax = pl.isoform_stacked_bar(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        # bar containers populated
        assert len(ax.containers) >= 1
        plt.close(ax.figure)

    def test_bars_sum_to_one_over_detected_cells(self, ldata_ready_for_composed):
        """A composition panel must not be scaled by the detection rate.

        ``pp.normalize_proportion`` writes 0.0 for a cell that never
        detected the gene; averaging those zeros in would make every bar
        sum to the detection rate instead of to 1.
        """
        ld = ldata_ready_for_composed
        gene = _gene_with_at_least_n_transcripts(ld)
        tx = ld.mod["transcript"]
        cols = [
            i for i, t in enumerate(tx.var_names)
            if t in set(ld.catalog.transcripts_of_gene(gene))
        ]
        P = tx.layers["proportion"]
        P = P.toarray() if hasattr(P, "toarray") else np.asarray(P)
        P[0, cols] = 0.0                      # one cell that never saw the gene
        tx.layers["proportion"] = P

        ax = pl.isoform_stacked_bar(ld, gene=gene, groupby="cluster", show=False)
        totals = np.zeros(len(ax.containers[0]))
        for container in ax.containers:
            totals = totals + np.array([b.get_height() for b in container])
        assert np.allclose(totals, 1.0, atol=1e-6)
        plt.close(ax.figure)

        ax = pl.isoform_stacked_bar(
            ld, gene=gene, groupby="cluster", undetected="zero", show=False,
        )
        diluted = np.zeros(len(ax.containers[0]))
        for container in ax.containers:
            diluted = diluted + np.array([b.get_height() for b in container])
        assert diluted.min() < 1.0            # the reading that dilutes
        plt.close(ax.figure)


class TestIsoformViolin:
    def test_returns_fig_and_axes_list(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        fig, axes_list = pl.isoform_violin(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        # one sub-axes per transcript; at least one violin
        assert isinstance(axes_list, list) and len(axes_list) >= 1
        plt.close(fig)


# ===========================================================================
# umap (depends on optional scanpy; just confirm the import error path)
# ===========================================================================


class TestUmap:
    def test_no_x_umap_raises(self, ldata_with_catalog):
        # scanpy is a hard dep; without X_umap obsm, scanpy raises
        with pytest.raises(Exception):
            pl.umap(ldata_with_catalog, show=False)
