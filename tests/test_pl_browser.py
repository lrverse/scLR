"""Tests for pl.browser — multi-panel IGV-style composite."""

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
from sclr.pl.browser import browser


CELLS = ["c_001-1", "c_002-1", "c_003-1", "c_004-1"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cat():
    """Single gene, 2 transcripts (one short, one long)."""
    transcripts = pd.DataFrame({
        "gene_id": ["G", "G"],
        "chrom": ["chr1", "chr1"],
        "start": [100, 100], "end": [600, 900],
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
         "start": 800, "end": 900, "strand": "+"},
    ])
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [900],
        "strand": ["+"], "biotype": [""], "name": ["G"],
    }, index=["G"])
    juncs = pd.DataFrame([
        {"jid": "chr1:251-499:+", "chrom": "chr1",
         "start": 251, "end": 499, "strand": "+", "motif": "GT-AG",
         "canonical": True, "novel": False,
         "gene_id": "G", "gene_ids_all": "G",
         "donor_site": 251, "acceptor_site": 499},
        {"jid": "chr1:601-799:+", "chrom": "chr1",
         "start": 601, "end": 799, "strand": "+", "motif": "GT-AG",
         "canonical": True, "novel": False,
         "gene_id": "G", "gene_ids_all": "G",
         "donor_site": 601, "acceptor_site": 799},
    ]).set_index("jid")
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=juncs,
        tx2junctions=sp.csr_matrix((2, 2), dtype=bool),
    )


@pytest.fixture
def ld_full(cat):
    """LongData with gene + transcript + junction + apa + editing modalities."""
    obs = pd.DataFrame({"cluster": ["A", "A", "B", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((4, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.array(
            [[5, 0], [4, 1], [0, 6], [1, 5]], dtype=np.float32,
        )),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["G", "G"]},
                        index=["TX_short", "TX_long"]),
    )
    # Junction modality (cells × 2 junctions of G)
    jc_ad = AnnData(
        X=sp.csr_matrix(np.array(
            [[8, 0], [9, 1], [1, 7], [0, 9]], dtype=np.float32,
        )),
        obs=obs,
        var=cat.junctions.copy(),
    )
    # "apa" modality: 3 polyA sites, all on gene G
    apa_var = pd.DataFrame({
        "gene_id": ["G", "G", "G"],
        "chrom": ["chr1", "chr1", "chr1"],
        "polya_position": [620, 850, 900],
        "strand": ["+", "+", "+"],
        "utr_length": [20, 250, 300],
        "ip_motif": [False, False, False],
    }, index=["pa1", "pa2", "pa3"])
    apa_ad = AnnData(
        X=sp.csr_matrix(np.array(
            [[3, 0, 0], [2, 1, 0], [0, 4, 2], [0, 3, 5]],
            dtype=np.float32,
        )),
        obs=obs, var=apa_var,
    )
    # Editing modality: 2 sites in G, dense float32 ratio + NaN
    ed_var = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "pos": [180, 540],
        "strand": ["+", "+"],
        "ref_base": ["A", "A"],
        "alt_base": ["G", "G"],
        "gene_id": ["G", "G"],
        "transcript_ids": ["TX_short|TX_long", "TX_short|TX_long"],
        "region": ["CDS", "CDS"],
        "coverage_min": [3, 3],
    }, index=["chr1:180:+:A>G", "chr1:540:+:A>G"])
    ed_X = np.array([
        [0.10, np.nan],
        [0.20, 0.30],
        [0.80, 0.50],
        [0.70, 0.60],
    ], dtype=np.float32)
    ed_ad = AnnData(
        X=ed_X, obs=obs, var=ed_var,
        layers={
            "edited":   sp.csr_matrix(np.array([[1, 0], [2, 3], [8, 5], [7, 6]], dtype=np.float32)),
            "unedited": sp.csr_matrix(np.array([[9, 0], [8, 7], [2, 5], [3, 4]], dtype=np.float32)),
        },
    )
    ld = LongData({
        "gene": gene_ad, "transcript": tx_ad,
        "junction": jc_ad, "apa": apa_ad, "editing": ed_ad,
    })
    ld.catalog = cat
    return ld


# ===========================================================================
# Default panels
# ===========================================================================



# ===========================================================================
# pl.browser — grammar rebuild: stacks tracks/sashimi/coverage panels into a
# single faceted ggplot over a shared genomic x, with per-track legends.
# ===========================================================================


class TestBrowser:

    def test_sashimi_plus_tracks_returns_ggplot(self, ld_full):
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = browser(ld_full, "G", panels=("sashimi", "tracks"),
                    groupby="cluster", min_junction_reads=0, show=False)
        assert isinstance(p, GGPlot)
        built = ggplot_build(p)
        # two facet rows (sashimi + gene model)
        panels = set()
        for d in built.data:
            if d is not None and "PANEL" in d.columns:
                panels.update(d["PANEL"].unique().tolist())
        assert len(panels) == 2

    def test_tracks_only(self, ld_full):
        from ggplot2_py.plot import GGPlot
        p = browser(ld_full, "G", panels=("tracks",), show=False)
        assert isinstance(p, GGPlot)

    def test_unknown_panel_raises(self, ld_full):
        with pytest.raises(ValueError, match="unknown panel"):
            browser(ld_full, "G", panels=("bogus",), show=False)

    def test_unknown_gene_raises(self, ld_full):
        with pytest.raises(ValueError, match="not in catalog"):
            browser(ld_full, "NOPE", panels=("tracks",), show=False)

    def test_sashimi_without_groupby_raises(self, ld_full):
        with pytest.raises(ValueError, match="groupby"):
            browser(ld_full, "G", panels=("sashimi",), show=False)
