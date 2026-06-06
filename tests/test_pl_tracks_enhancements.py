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
# Grammar rebuild (D7): pl.tracks returns a ggplot. The abundance side bar
# moved to pl.browser; show_n_reads is now a geom_text layer.
# ===========================================================================

from ggplot2_py.plot import GGPlot
from ggplot2_py.plot import ggplot_build


class TestBackwardCompat:

    def test_returns_ggplot_when_no_extras(self, ld_4cells):
        p = tracks(ld_4cells, "G", show=False)
        assert isinstance(p, GGPlot)
        assert not isinstance(p, dict)
        ggplot_build(p)  # builds


class TestShowNReads:

    def test_annotation_layer_added(self, ld_4cells):
        p = tracks(ld_4cells, "G", show_n_reads=True, show=False)
        built = ggplot_build(p)
        labels = []
        for d in built.data:
            if d is not None and "label" in d.columns:
                labels += [str(x) for x in d["label"].tolist()]
        # TX_short total = 12+10+0+1 = 23 ; TX_long = 0+1+8+14 = 23
        assert any("23" in s for s in labels)

    def test_fmt_passed_through(self, ld_4cells):
        p = tracks(ld_4cells, "G", show_n_reads=True, n_reads_fmt="N={:d}", show=False)
        built = ggplot_build(p)
        labels = []
        for d in built.data:
            if d is not None and "label" in d.columns:
                labels += [str(x) for x in d["label"].tolist()]
        assert any(s.startswith("N=") for s in labels)


class TestSideBarMovedToBrowser:

    def test_side_bar_raises_pointing_to_browser(self, ld_4cells):
        # The abundance side bar is now composed in pl.browser as a facet
        # column; pl.tracks rejects it loudly rather than silently ignoring.
        with pytest.raises(NotImplementedError, match="pl.browser"):
            tracks(ld_4cells, "G", side_bar="proportion", show=False)


class TestValidation:

    def test_show_n_reads_unknown_layer_raises(self, ld_4cells):
        with pytest.raises(ValueError, match="layer"):
            tracks(
                ld_4cells, "G",
                show_n_reads=True, n_reads_layer="bogus_layer",
                show=False,
            )
