"""Tests for the side_bar and show_n_reads extensions of pl.tracks."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, TranscriptCatalog
from sclr._exceptions import ValidationError
from sclr.pl.tracks import tracks


CELLS = ["c_0001-1", "c_0002-1", "c_0003-1", "c_0004-1"]


@pytest.fixture
def cat_2tx():
    """1 gene, 2 transcripts with overlapping exons."""
    transcripts = pd.DataFrame({
        "gene_id": ["G", "G"],
        "chrom": ["chr1", "chr1"],
        "start": [100, 100], "end": [600, 800],
        "strand": ["+", "+"],
        "biotype": ["", ""], "length": [301, 301], "novel": [False, False],
    }, index=["TX_short", "TX_long"])
    exons = pd.DataFrame([
        {"tx_id": "TX_short", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 250, "strand": "+"},
        {"tx_id": "TX_short", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 250, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 3, "chrom": "chr1",
         "start": 700, "end": 800, "strand": "+"},
    ])
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [800],
        "strand": ["+"], "biotype": [""], "name": ["G"],
    }, index=["G"])
    juncs = pd.DataFrame([
        {"jid": "chr1:251-499:+", "chrom": "chr1",
         "start": 251, "end": 499, "strand": "+", "motif": "GT-AG",
         "canonical": True, "novel": False,
         "gene_id": "G", "gene_ids_all": "G",
         "donor_site": 251, "acceptor_site": 499},
        {"jid": "chr1:601-699:+", "chrom": "chr1",
         "start": 601, "end": 699, "strand": "+", "motif": "GT-AG",
         "canonical": True, "novel": False,
         "gene_id": "G", "gene_ids_all": "G",
         "donor_site": 601, "acceptor_site": 699},
    ]).set_index("jid")
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=juncs,
        tx2junctions=sp.csr_matrix((2, 2), dtype=bool),
    )


@pytest.fixture
def ld_4cells(cat_2tx):
    """4 cells, 2 clusters (A, B), 2 transcripts."""
    obs = pd.DataFrame(
        {"cluster": ["A", "A", "B", "B"]}, index=CELLS,
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((4, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G"]),
    )
    # Cluster A favours TX_short (counts 12, 10 vs 0, 1)
    # Cluster B favours TX_long  (counts 0, 1 vs 8, 14)
    tx_X = sp.csr_matrix(
        np.array([
            [12, 0],
            [10, 1],
            [0, 8],
            [1, 14],
        ], dtype=np.float32),
    )
    tx_ad = AnnData(
        X=tx_X, obs=obs,
        var=pd.DataFrame({"gene_id": ["G", "G"]},
                        index=["TX_short", "TX_long"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    ld.catalog = cat_2tx
    return ld


# ===========================================================================
# Backward compatibility — no enhancements, returns bare Axes
# ===========================================================================


class TestBackwardCompat:

    def test_returns_axes_when_no_extras(self, ld_4cells):
        ax = tracks(ld_4cells, "G", show=False)
        assert ax is not None
        assert not isinstance(ax, dict)
        plt.close(ax.figure)


# ===========================================================================
# show_n_reads — annotation on the tracks axes
# ===========================================================================


class TestShowNReads:

    def test_annotation_added(self, ld_4cells):
        ax = tracks(
            ld_4cells, "G", show_n_reads=True, show=False,
        )
        # n_reads annotation is text() — count Text children with the
        # expected formatted values.
        text_strings = [t.get_text() for t in ax.texts]
        # TX_short total = 12 + 10 + 0 + 1 = 23
        # TX_long  total = 0 + 1 + 8 + 14 = 23
        assert any("23" in s for s in text_strings)
        plt.close(ax.figure)

    def test_fmt_passed_through(self, ld_4cells):
        ax = tracks(
            ld_4cells, "G", show_n_reads=True,
            n_reads_fmt="N={:d}", show=False,
        )
        text_strings = [t.get_text() for t in ax.texts]
        assert any(s.startswith("N=") for s in text_strings)
        plt.close(ax.figure)


# ===========================================================================
# side_bar — mini-heatmap on the right
# ===========================================================================


class TestSideBar:

    def test_proportion_returns_dict(self, ld_4cells):
        out = tracks(
            ld_4cells, "G",
            side_bar="proportion", side_bar_groupby="cluster",
            show=False,
        )
        assert isinstance(out, dict)
        assert set(out) == {"tracks", "side_bar"}
        plt.close(out["tracks"].figure)

    def test_proportion_values_in_unit_interval(self, ld_4cells):
        out = tracks(
            ld_4cells, "G",
            side_bar="proportion", side_bar_groupby="cluster",
            show=False,
        )
        # The side_bar axes has one imshow; pull its data.
        ax_side = out["side_bar"]
        ims = ax_side.get_images()
        assert ims, "no image on the side bar"
        arr = ims[0].get_array()
        finite = np.asarray(arr)[np.isfinite(np.asarray(arr))]
        assert ((finite >= 0) & (finite <= 1)).all()
        plt.close(out["tracks"].figure)

    def test_counts_kind(self, ld_4cells):
        out = tracks(
            ld_4cells, "G",
            side_bar="counts", side_bar_groupby="cluster",
            show=False,
        )
        ax_side = out["side_bar"]
        arr = ax_side.get_images()[0].get_array()
        # All counts are nonnegative
        finite = np.asarray(arr)[np.isfinite(np.asarray(arr))]
        assert (finite >= 0).all()
        plt.close(out["tracks"].figure)

    def test_logcounts_kind(self, ld_4cells):
        out = tracks(
            ld_4cells, "G",
            side_bar="logcounts", side_bar_groupby="cluster",
            show=False,
        )
        assert isinstance(out, dict)
        plt.close(out["tracks"].figure)

    def test_annotate(self, ld_4cells):
        out = tracks(
            ld_4cells, "G",
            side_bar="counts", side_bar_groupby="cluster",
            side_bar_annotate=True, show=False,
        )
        # Annotated cells produce ax.text() children.
        n_texts = len(out["side_bar"].texts)
        # 2 transcripts × 2 clusters = 4 cells, all with finite counts.
        assert n_texts >= 1
        plt.close(out["tracks"].figure)


# ===========================================================================
# Error / validation paths
# ===========================================================================


class TestValidation:

    def test_side_bar_without_groupby_raises(self, ld_4cells):
        with pytest.raises(ValidationError, match="side_bar_groupby"):
            tracks(ld_4cells, "G", side_bar="proportion", show=False)

    def test_side_bar_with_ax_raises(self, ld_4cells):
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValidationError, match="ax="):
                tracks(
                    ld_4cells, "G",
                    side_bar="proportion", side_bar_groupby="cluster",
                    ax=ax, show=False,
                )
        finally:
            plt.close(fig)

    def test_unknown_side_bar_value_raises(self, ld_4cells):
        with pytest.raises(ValidationError, match="side_bar="):
            tracks(
                ld_4cells, "G",
                side_bar="bogus", side_bar_groupby="cluster",
                show=False,
            )

    def test_side_bar_unknown_groupby_raises(self, ld_4cells):
        # celltype_isoform_matrix will raise from inside.
        with pytest.raises((ValidationError, KeyError)):
            tracks(
                ld_4cells, "G",
                side_bar="proportion", side_bar_groupby="not_a_column",
                show=False,
            )

    def test_show_n_reads_unknown_layer_raises(self, ld_4cells):
        with pytest.raises(ValidationError, match="layer"):
            tracks(
                ld_4cells, "G",
                show_n_reads=True, n_reads_layer="bogus_layer",
                show=False,
            )
