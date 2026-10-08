"""Tests for ``pl.tracks`` row order and labels on a hand-built catalog."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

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
         "gene_id": "G", "gene_ids_all": ["G"],
         "donor_site": 251, "acceptor_site": 499},
        {"jid": "chr1:601-699:+", "chrom": "chr1",
         "start": 601, "end": 699, "strand": "+", "motif": "GT-AG",
         "canonical": True, "novel": False,
         "gene_id": "G", "gene_ids_all": ["G"],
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


from ggplot2_py.plot import GGPlot, ggplot_build


class TestTracks:

    def test_returns_ggplot(self, ld_4cells):
        p = tracks(ld_4cells, "G")
        assert isinstance(p, GGPlot)
        ggplot_build(p)

    def test_longest_isoform_on_top(self, ld_4cells):
        built = ggplot_build(tracks(ld_4cells, "G"))
        boxes = pd.concat([d for d in built.data if d is not None and "xmin" in d.columns])
        # the exon at 700-800 belongs to TX_long only, which must sit on the top row
        top = boxes.loc[boxes["xmin"] == boxes["xmin"].max(), "y"]
        assert (top == boxes["y"].max()).all()
        assert boxes["y"].nunique() == 2

    def test_productivity_suffix_in_row_labels(self, ld_4cells):
        ld_4cells.catalog.transcripts["productivity"] = ["PTC", "PRO"]
        p = tracks(ld_4cells, "G", productivity_col="productivity")
        levels = {str(c) for layer in p.layers for c in layer.data["y"].cat.categories}
        assert levels == {"TX_short [PTC]", "TX_long [PRO]"}
        p = tracks(ld_4cells, "G", productivity_col=None)
        levels = {str(c) for layer in p.layers for c in layer.data["y"].cat.categories}
        assert levels == {"TX_short", "TX_long"}
