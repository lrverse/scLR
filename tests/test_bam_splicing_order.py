"""Tests for ``sclr.bam.splicing_order`` and the companion
``sclr.pl.splicing_order_arrows`` plot.

Design
------
Synthetic 1-gene catalog with 2 introns:

    Gene G  (chr1, + strand)
      exon1: 100..200
      intron1: 201..499
      exon2: 500..600
      intron2: 601..899
      exon3: 900..1000

A long read spanning the whole transcript can be in one of four states
for the (intron1, intron2) pair:

    (s, s)  CIGAR 101M 299N 101M 299N 101M   — both spliced; not informative
    (s, r)  CIGAR 101M 299N 401M             — intron1 first; informative
    (r, s)  CIGAR 501M 299N 101M             — intron2 first; informative
    (r, r)  CIGAR 901M                       — both retained; not informative

We synthesise:
  - 30 (s, r) reads  → strong evidence that intron 1 is spliced before 2
  -  5 (r, s) reads  → minority opposite
  - 30 (s, s) reads  → uninformative ballast
  -  5 (r, r) reads  → uninformative ballast

Expected: asymmetry = (30 - 5) / (30 + 5) = +0.714; binomial 30/35 is
highly significant against p=0.5.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pysam = pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog, bam, pl
from sclr._exceptions import CatalogError, ValidationError


REF_NAME = "chr1"
REF_LEN = 2000
CELLS = ["c_0001-1", "c_0002-1"]
RAW_BCS = ["c_0001", "c_0002"]


# ---------------------------------------------------------------------------
# Catalog + LongData fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cat_gene_2_introns():
    """1 gene with 1 transcript through 3 exons (= 2 introns)."""
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [1000],
        "strand": ["+"], "biotype": ["pc"], "name": ["G"],
    }, index=pd.Index(["G"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["G"], "chrom": ["chr1"],
        "start": [100], "end": [1000], "strand": ["+"],
        "length": [303], "biotype": ["pc"], "novel": [False],
    }, index=pd.Index(["TX1"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX1", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX1", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "TX1", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
    ])
    junctions = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "start": [201, 601], "end": [499, 899],
        "strand": ["+", "+"],
        "motif": ["GT-AG", "GT-AG"],
        "canonical": [True, True], "novel": [False, False],
        "gene_id": ["G", "G"], "gene_ids_all": ["G", "G"],
        "donor_site": [201, 601], "acceptor_site": [499, 899],
    }, index=pd.Index(["chr1:201-499:+", "chr1:601-899:+"],
                      name="junction_id"))
    tx2j = sp.csr_matrix(np.array([[True, True]]), dtype=bool)
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions, tx2junctions=tx2j,
    )


@pytest.fixture
def ld_2cells(cat_gene_2_introns):
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame({"gene_id": ["G"]}, index=["TX1"]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad},
                    catalog=cat_gene_2_introns)


def _make_header():
    return {"HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": REF_NAME, "LN": REF_LEN}]}


def _q_len(cigar):
    import re
    n = 0
    for m, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        if op in "MIS=X":
            n += int(m)
    return n


def _make_read(name, ref_start_0based, cigar, cb, ub, mapq=40):
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = "A" * _q_len(cigar)
    a.flag = 0
    a.reference_id = 0
    a.reference_start = ref_start_0based
    a.mapping_quality = mapq
    a.cigarstring = cigar
    a.query_qualities = pysam.qualitystring_to_array(
        "I" * len(a.query_sequence),
    )
    a.set_tag("CB", cb)
    a.set_tag("UB", ub)
    return a


@pytest.fixture
def order_bam(tmp_path):
    """Synthesize the four splicing-state populations."""
    # Read CIGARs for each state:
    #   (s, s) : exon1(101bp) N(intron1, 299bp) exon2(101bp) N(intron2, 299bp) exon3(101bp)
    #   (s, r) : exon1(101bp) N(intron1, 299bp) [exon2+intron2+exon3 = 501bp continuous]
    #   (r, s) : [exon1+intron1+exon2 = 501bp continuous] N(intron2, 299bp) exon3(101bp)
    #   (r, r) : 901bp continuous (no splices)
    state_to_cigar = {
        "ss": "101M299N101M299N101M",
        "sr": "101M299N501M",
        "rs": "501M299N101M",
        "rr": "901M",
    }
    state_counts = {"ss": 30, "sr": 30, "rs": 5, "rr": 5}

    reads = []
    umi = 0
    for state, cigar in state_to_cigar.items():
        n = state_counts[state]
        for i in range(n):
            # alternate cells (irrelevant to the kinetic test)
            cb_raw = RAW_BCS[i % 2]
            reads.append(_make_read(
                name=f"{state}_{i}", ref_start_0based=99,
                cigar=cigar, cb=cb_raw, ub=f"UMI{umi:06d}",
            ))
            umi += 1
    reads.sort(key=lambda r: r.reference_start)
    bam_path = tmp_path / "order.bam"
    with pysam.AlignmentFile(str(bam_path), "wb", header=_make_header()) as bf:
        for r in reads:
            bf.write(r)
    sorted_path = tmp_path / "order.sorted.bam"
    pysam.sort("-o", str(sorted_path), str(bam_path))
    pysam.index(str(sorted_path))
    return sorted_path


# ===========================================================================
# Contract
# ===========================================================================


class TestSplicingOrder:
    def test_runs_and_writes_payload(self, ld_2cells, order_bam):
        df = bam.splicing_order(
            ld_2cells, str(order_bam),
            min_reads_per_pair=10, min_informative_per_pair=5,
        )
        assert isinstance(df, pd.DataFrame)
        assert "splicing_order" in ld_2cells.uns
        payload = ld_2cells.uns["splicing_order"]
        assert payload["schema_version"] == "1.0"
        assert payload["feature_axis"] == "intron_pair"
        assert "results" in payload

    def test_asymmetry_matches_designed_direction(self, ld_2cells, order_bam):
        df = bam.splicing_order(
            ld_2cells, str(order_bam),
            min_reads_per_pair=10, min_informative_per_pair=5,
        )
        # 1 gene, 2 introns → exactly 1 pair
        assert len(df) == 1
        row = df.iloc[0]
        assert row["n_sr"] == 30
        assert row["n_rs"] == 5
        assert row["n_ss"] == 30
        assert row["n_rr"] == 5
        # Asymmetry positive (intron1 spliced first), close to +0.714
        assert row["order_asymmetry"] == pytest.approx(25 / 35, abs=1e-6)
        # Highly significant
        assert row["p_value"] < 1e-3
        assert row["p_adj"] < 1e-3

    def test_below_threshold_not_tested(self, ld_2cells, order_bam):
        """Setting min_informative very high → asymmetry / p stays NaN."""
        df = bam.splicing_order(
            ld_2cells, str(order_bam),
            min_reads_per_pair=10, min_informative_per_pair=10_000,
        )
        assert len(df) == 1
        row = df.iloc[0]
        assert np.isnan(row["order_asymmetry"])
        assert np.isnan(row["p_value"])
        assert np.isnan(row["p_adj"])

    def test_below_min_reads_skipped(self, ld_2cells, order_bam):
        df = bam.splicing_order(
            ld_2cells, str(order_bam),
            min_reads_per_pair=10_000,
        )
        assert len(df) == 0

    def test_no_catalog_raises(self, ld_2cells, order_bam):
        del ld_2cells.uns["catalog"]
        with pytest.raises(CatalogError, match="no catalog"):
            bam.splicing_order(ld_2cells, str(order_bam))

    def test_genes_filter_unknown_raises(self, ld_2cells, order_bam):
        with pytest.raises(ValidationError, match="unknown gene_id"):
            bam.splicing_order(
                ld_2cells, str(order_bam),
                genes=["NOT_A_GENE"],
            )

    def test_bad_min_reads_per_pair_raises(self, ld_2cells, order_bam):
        with pytest.raises(ValidationError, match="min_reads_per_pair"):
            bam.splicing_order(
                ld_2cells, str(order_bam), min_reads_per_pair=0,
            )

    def test_strand_minus_reverses_intron_order(
        self, ld_2cells, order_bam,
    ):
        """Flip the gene strand → intron order labels should flip but the
        count buckets should map symmetrically."""
        ld_2cells.catalog.genes.loc["G", "strand"] = "-"
        df = bam.splicing_order(
            ld_2cells, str(order_bam),
            min_reads_per_pair=10, min_informative_per_pair=5,
        )
        assert len(df) == 1
        row = df.iloc[0]
        # When the gene is on '-' strand, intron at chr1:601-899 is now
        # listed first (it's the 5' intron in mRNA orientation), so n_sr
        # is the count of "601-899 spliced AND 201-499 retained" — which
        # corresponds to our designed (r, s) bucket = 5.
        assert row["n_sr"] == 5
        assert row["n_rs"] == 30
        # Asymmetry should be negative now
        assert row["order_asymmetry"] < 0


# ===========================================================================
# pl.splicing_order_arrows
# ===========================================================================


class TestArrowsPlot:
    def _run(self, ld, bam_path):
        bam.splicing_order(
            ld, str(bam_path),
            min_reads_per_pair=10, min_informative_per_pair=5,
        )
        return ld

    def test_plot_renders(self, ld_2cells, order_bam):
        self._run(ld_2cells, order_bam)
        ax = pl.splicing_order_arrows(ld_2cells, "G", show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_no_payload_raises(self, ld_2cells):
        with pytest.raises(ValidationError, match="not found"):
            pl.splicing_order_arrows(ld_2cells, "G", show=False)

    def test_unknown_gene_raises(self, ld_2cells, order_bam):
        self._run(ld_2cells, order_bam)
        with pytest.raises(ValidationError, match="not in results"):
            pl.splicing_order_arrows(ld_2cells, "BOGUS", show=False)

    def test_show_insignificant_doesnt_crash(self, ld_2cells, order_bam):
        self._run(ld_2cells, order_bam)
        ax = pl.splicing_order_arrows(
            ld_2cells, "G",
            show_insignificant=True,
            annotate_pvals=True,
            show=False,
        )
        plt.close(ax.figure)
