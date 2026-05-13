"""Tests for ``sclr.pl`` — smoke + contract.

These plots are visually rich; testing pixel-fidelity is out of scope.
We verify that:

- Each function runs against the synthetic conftest fixtures without
  raising.
- The returned object has the documented shape (Axes vs Figure-dict).
- The catalog-required functions raise ``CatalogError`` when no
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
import pytest

import sclr.pp as pp
import sclr.pl as pl
from sclr import LongData
from sclr._exceptions import CatalogError, ModalityMissingError, ValidationError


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
    composed_* plots."""
    pp.normalize_proportion(ldata_with_catalog)
    n = ldata_with_catalog.n_obs
    ldata_with_catalog.gene.obs["cluster"] = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    return ldata_with_catalog


def _gene_with_at_least_n_transcripts(ldata, n: int = 2) -> str:
    """Pick a gene that has >=n transcripts in the tx modality."""
    counts = ldata.tx.var["gene_id"].value_counts()
    eligible = counts[counts >= n].index.tolist()
    assert eligible, f"fixture has no gene with >={n} transcripts"
    return eligible[0]


# ===========================================================================
# tracks
# ===========================================================================


class TestTracks:
    def test_returns_axes(self, ldata_with_catalog):
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        ax = pl.tracks(ldata_with_catalog, gene=gene, show=False)
        assert ax is not None
        # At least one patch was drawn (exon rectangle)
        assert len(ax.patches) > 0
        plt.close(ax.figure)

    def test_no_catalog_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(CatalogError):
            pl.tracks(ld, gene="ENSG00000000", show=False)

    def test_unknown_gene_raises(self, ldata_with_catalog):
        with pytest.raises(ValidationError, match="not in catalog"):
            pl.tracks(ldata_with_catalog, gene="ENSG_DOES_NOT_EXIST", show=False)

    def test_explicit_transcripts_subset(self, ldata_with_catalog):
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog, n=2)
        all_tx = ldata_with_catalog.catalog.transcripts.index[
            ldata_with_catalog.catalog.transcripts["gene_id"] == gene
        ].tolist()
        ax = pl.tracks(
            ldata_with_catalog, gene=gene, transcripts=all_tx[:1], show=False
        )
        assert len(ax.get_yticklabels()) == 1
        plt.close(ax.figure)

    def test_save_writes_file(self, ldata_with_catalog, tmp_path):
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        out = tmp_path / "track.png"
        pl.tracks(ldata_with_catalog, gene=gene, show=False, save=str(out))
        assert out.exists() and out.stat().st_size > 0


# ===========================================================================
# composed_* (heatmap / dotplot / violin / stacked_bar)
# ===========================================================================


class TestComposedHeatmap:
    def test_returns_fig_and_dict_with_expected_keys(
        self, ldata_ready_for_composed
    ):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        fig, axes = pl.composed_heatmap(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        assert set(axes) == {"tracks", "heatmap", "cbar"}
        plt.close(fig)

    def test_missing_layer_raises(self, ldata_with_catalog):
        ldata_with_catalog.gene.obs["cluster"] = ["A"] * ldata_with_catalog.n_obs
        gene = _gene_with_at_least_n_transcripts(ldata_with_catalog)
        # no normalize_proportion run → no "proportion" layer
        with pytest.raises(ValidationError, match="not found"):
            pl.composed_heatmap(
                ldata_with_catalog, gene=gene, groupby="cluster", show=False
            )

    def test_unknown_groupby_raises(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        with pytest.raises(ValidationError, match="groupby="):
            pl.composed_heatmap(
                ldata_ready_for_composed, gene=gene,
                groupby="not_a_col", show=False,
            )


class TestComposedDotplot:
    def test_returns_dict_with_dotplot_key(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        fig, axes = pl.composed_dotplot(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        assert "dotplot" in axes
        plt.close(fig)


class TestComposedViolin:
    def test_returns_dict_with_violins_list(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        fig, axes = pl.composed_violin(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        assert "violins" in axes and len(axes["violins"]) >= 1
        plt.close(fig)


class TestComposedStackedBar:
    def test_runs(self, ldata_ready_for_composed):
        gene = _gene_with_at_least_n_transcripts(ldata_ready_for_composed)
        fig, axes = pl.composed_stacked_bar(
            ldata_ready_for_composed, gene=gene, groupby="cluster",
            show=False,
        )
        assert "bar" in axes
        plt.close(fig)


# ===========================================================================
# umap (depends on optional scanpy; just confirm the import error path)
# ===========================================================================


class TestUmap:
    def test_no_x_umap_raises(self, ldata_with_catalog):
        # scanpy is a hard dep; without X_umap obsm, scanpy raises
        with pytest.raises(Exception):
            pl.umap(ldata_with_catalog, show=False)
