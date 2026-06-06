"""Tests for BAM-driven plotting (T2.1, T2.2, T2.3, T2.4, T2.5).

Uses the same tiny indexed-BAM fixture pattern as ``test_bam_recovery.py``.
We check:

  - ``pl.coverage`` produces non-trivial density per cluster
  - ``pl.read_stack`` lays out reads per cluster_by mode
  - ``pp.coverage_profile`` + ``pl.gene_body_coverage`` aggregate
    correctly per transcript
  - ``pl.protein_domains`` renders without error on a synthetic
    catalog + domain table
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pysam = pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog  # noqa: E402
import sclr.pl as pl  # noqa: E402
import sclr.pp as pp  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures: catalog + ldata + BAM
# ---------------------------------------------------------------------------


REF_NAME = "chr1"
REF_LEN = 2000
CELLS = ["cell_0001-1", "cell_0002-1", "cell_0003-1"]


@pytest.fixture
def catalog_gene1():
    """1 gene, 2 transcripts (alt last exon)."""
    # Transcripts share exons 1 + 2 (100-200, 500-600); Tx_A has exon 3 at
    # 900-1000, Tx_B has exon 3 at 800-900.
    transcripts = pd.DataFrame({
        "gene_id": ["GENE1", "GENE1"],
        "chrom": ["chr1", "chr1"],
        "start": [100, 100],
        "end": [1000, 900],
        "strand": ["+", "+"],
        "biotype": ["", ""], "length": [303, 303], "novel": [False, False],
    }, index=["Tx_A", "Tx_B"])
    exons = pd.DataFrame([
        {"tx_id": "Tx_A", "exon_number": 1, "chrom": "chr1", "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Tx_A", "exon_number": 2, "chrom": "chr1", "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Tx_A", "exon_number": 3, "chrom": "chr1", "start": 900, "end": 1000, "strand": "+"},
        {"tx_id": "Tx_B", "exon_number": 1, "chrom": "chr1", "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Tx_B", "exon_number": 2, "chrom": "chr1", "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Tx_B", "exon_number": 3, "chrom": "chr1", "start": 800, "end": 900, "strand": "+"},
    ])
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [1000],
        "strand": ["+"], "biotype": [""], "name": ["GENE1"],
    }, index=["GENE1"])
    juncs = pd.DataFrame([
        {"jid": "chr1:201-499:+", "chrom": "chr1", "start": 201, "end": 499,
         "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False,
         "gene_id": "GENE1", "gene_ids_all": "GENE1",
         "donor_site": 201, "acceptor_site": 499},
        {"jid": "chr1:601-899:+", "chrom": "chr1", "start": 601, "end": 899,
         "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False,
         "gene_id": "GENE1", "gene_ids_all": "GENE1",
         "donor_site": 601, "acceptor_site": 899},
        {"jid": "chr1:601-799:+", "chrom": "chr1", "start": 601, "end": 799,
         "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False,
         "gene_id": "GENE1", "gene_ids_all": "GENE1",
         "donor_site": 601, "acceptor_site": 799},
    ]).set_index("jid")
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=juncs,
        tx2junctions=sp.csr_matrix((2, 3), dtype=bool),
    )


@pytest.fixture
def ldata_gene1(catalog_gene1, bam_two_clusters):
    obs = pd.DataFrame({"cluster": ["A", "A", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["GENE1"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.array([[5, 0], [4, 0], [0, 6]], dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["GENE1", "GENE1"]}, index=["Tx_A", "Tx_B"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    ld.catalog = catalog_gene1
    # The synthetic BAM in bam_two_clusters uses raw barcodes
    # cell_0001, cell_0002, cell_0003 (no -1 suffix).
    ld.obs["raw_barcode"] = ["cell_0001", "cell_0002", "cell_0003"]
    ld.add_bam(str(bam_two_clusters), sample_name="sample1")
    return ld


_CIGAR_QUERY_CONSUMING = {"M", "I", "S", "=", "X"}


def _query_len_from_cigar(cigar: str) -> int:
    """Compute query-base count from a CIGAR string."""
    import re
    n = 0
    for m, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        if op in _CIGAR_QUERY_CONSUMING:
            n += int(m)
    return n


def _make_read(*, name, ref_start_0based, cigar, cb, ub,
               is_reverse=False, mapq=40):
    a = pysam.AlignedSegment()
    seq_len = _query_len_from_cigar(cigar)
    a.query_name = name
    a.query_sequence = "A" * seq_len
    a.flag = 16 if is_reverse else 0
    a.reference_id = 0
    a.reference_start = ref_start_0based
    a.mapping_quality = mapq
    a.cigarstring = cigar
    a.query_qualities = pysam.qualitystring_to_array("I" * seq_len)
    a.set_tag("CB", cb)
    a.set_tag("UB", ub)
    return a


def _write_bam(path, reads_data):
    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": REF_NAME, "LN": REF_LEN}]}
    reads = [_make_read(**rd) for rd in reads_data]
    reads.sort(key=lambda r: r.reference_start)
    with pysam.AlignmentFile(str(path), "wb", header=header) as bf:
        for r in reads:
            bf.write(r)
    pysam.sort("-o", str(path) + ".sorted.bam", str(path))
    pysam.index(str(path) + ".sorted.bam")
    return Path(str(path) + ".sorted.bam")


@pytest.fixture
def bam_two_clusters(tmp_path):
    """Cluster A cells (0001, 0002): 5 reads through Tx_A.
    Cluster B cells (0003): 3 reads through Tx_B."""
    reads = []
    for i in range(5):
        # Spliced reads matching Tx_A: 100-200 + 500-600 + 900-1000
        reads.append(dict(
            name=f"a{i}", ref_start_0based=99,
            cigar="101M300N101M300N101M",
            cb=f"cell_{(i % 2) + 1:04d}", ub=f"UA{i}",
        ))
    for i in range(3):
        # Spliced reads matching Tx_B: 100-200 + 500-600 + 800-900
        reads.append(dict(
            name=f"b{i}", ref_start_0based=99,
            cigar="101M300N101M200N101M",
            cb="cell_0003", ub=f"UB{i}",
        ))
    return _write_bam(tmp_path / "two_clusters.bam", reads)


# ---------------------------------------------------------------------------
# pl.coverage
# ---------------------------------------------------------------------------


def _n_panels(p):
    """Distinct facet panels in a grammar-track ggplot (faceting → PANEL)."""
    from ggplot2_py.plot import ggplot_build
    built = ggplot_build(p)
    panels = set()
    for d in built.data:
        if d is not None and "PANEL" in d.columns:
            panels.update(pd.unique(d["PANEL"]).tolist())
    return len(panels)


class TestCoverage:
    def test_groupby_partition(self, ldata_gene1, bam_two_clusters):
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.coverage(ldata_gene1, "GENE1", groupby="cluster", show=False)
        assert isinstance(p, GGPlot)
        assert _n_panels(p) == 2  # two cluster panels
        # the area layer (aes y=depth) carries positive coverage
        built = ggplot_build(p)
        area = next((d for d in built.data if d is not None and "y" in d.columns
                     and "PANEL" in d.columns), None)
        assert area is not None and (area["y"] > 0).any()

    def test_per_sample_default(self, ldata_gene1, bam_two_clusters):
        # Default (groupby=None) → one panel per sample in ldata.bams.
        p = pl.coverage(ldata_gene1, "GENE1", show=False)
        assert _n_panels(p) == 1

    def test_normalize_cpm_normalizes_per_panel(self, ldata_gene1, bam_two_clusters):
        from ggplot2_py.plot import ggplot_build
        p = pl.coverage(ldata_gene1, "GENE1", groupby="cluster", normalize="cpm", show=False)
        built = ggplot_build(p)
        area = next((d for d in built.data if d is not None and "y" in d.columns
                     and "PANEL" in d.columns), None)
        assert area is not None and _n_panels(p) == 2
        # cpm normalizes each panel independently -> both panels reach a
        # comparable scale (per-panel totals within an order of magnitude),
        # unlike raw counts which would differ with library size.
        totals = {pid: float(sub["y"].sum()) for pid, sub in area.groupby("PANEL")}
        assert all(t > 0 for t in totals.values())
        lo, hi = min(totals.values()), max(totals.values())
        assert hi / lo < 10.0


# ---------------------------------------------------------------------------
# pl.read_stack
# ---------------------------------------------------------------------------


class TestReadStack:
    def test_clusters_by_intron_chain(self, ldata_gene1, bam_two_clusters):
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.read_stack(ldata_gene1, "GENE1", cluster_by="intron_chain", show=False)
        assert isinstance(p, GGPlot)
        ggplot_build(p)  # real BAM → aligned_blocks → grammar render, builds

    def test_cluster_by_tss(self, ldata_gene1, bam_two_clusters):
        from ggplot2_py.plot import GGPlot
        p = pl.read_stack(ldata_gene1, "GENE1", cluster_by="tss", show=False)
        assert isinstance(p, GGPlot)

    def test_groupby_makes_n_panels(self, ldata_gene1, bam_two_clusters):
        p = pl.read_stack(ldata_gene1, "GENE1", groupby="cluster", show=False)
        assert _n_panels(p) == 2  # two clusters

    def test_max_reads_per_cluster(self, ldata_gene1, bam_two_clusters):
        from ggplot2_py.plot import GGPlot
        p = pl.read_stack(
            ldata_gene1, "GENE1",
            cluster_by="intron_chain", max_reads_per_cluster=2, show=False,
        )
        assert isinstance(p, GGPlot)


# ---------------------------------------------------------------------------
# pp.coverage_profile + pl.gene_body_coverage
# ---------------------------------------------------------------------------


class TestCoverageProfile:
    def test_round_trip(self, ldata_gene1, bam_two_clusters):
        df = pp.coverage_profile(
            ldata_gene1,
            n_bins=10, min_counts=1,
        )
        # Both Tx_A and Tx_B should appear with non-zero counts.
        seen = set(df["tx_id"].unique())
        assert "Tx_A" in seen
        assert "Tx_B" in seen
        for col in ("tx_id", "bin", "depth", "length_quartile"):
            assert col in df.columns
        # Written to uns.
        assert "coverage_profile" in ldata_gene1.uns

    def test_plot_single_curve(self, ldata_gene1, bam_two_clusters):
        pp.coverage_profile(
            ldata_gene1,
            n_bins=10, min_counts=1,
        )
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.gene_body_coverage(ldata_gene1, show=False)
        assert isinstance(p, GGPlot)
        built = ggplot_build(p)
        ys = [v for d in built.data if d is not None and "y" in d.columns for v in d["y"]]
        assert any(v > 0 for v in ys)

    def test_plot_detailed_curves(self, ldata_gene1, bam_two_clusters):
        pp.coverage_profile(
            ldata_gene1,
            n_bins=10, min_counts=1,
        )
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.gene_body_coverage(ldata_gene1, detailed=True, show=False)
        assert isinstance(p, GGPlot)
        ggplot_build(p)  # 1+ quartile curves; never crashes


# ---------------------------------------------------------------------------
# pl.protein_domains
# ---------------------------------------------------------------------------


class TestProteinDomains:
    def test_basic(self, catalog_gene1):
        # Attach a CDS table.
        catalog_gene1.cds = pd.DataFrame([
            {"tx_id": "Tx_A", "chrom": "chr1", "start": 100, "end": 200,
             "strand": "+", "frame": 0},
            {"tx_id": "Tx_A", "chrom": "chr1", "start": 500, "end": 600,
             "strand": "+", "frame": 0},
            {"tx_id": "Tx_A", "chrom": "chr1", "start": 900, "end": 999,
             "strand": "+", "frame": 0},
        ])
        # Build a LongData wrapper just so require_catalog works.
        gene_ad = AnnData(
            X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=CELLS),
            var=pd.DataFrame(index=["GENE1"]),
        )
        tx_ad = AnnData(
            X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32)),
            obs=pd.DataFrame(index=CELLS),
            var=pd.DataFrame({"gene_id": ["GENE1", "GENE1"]}, index=["Tx_A", "Tx_B"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        ld.catalog = catalog_gene1
        domains = pd.DataFrame([
            {"tx_id": "Tx_A", "name": "Kinase", "start_aa": 10, "end_aa": 70},
            {"tx_id": "Tx_A", "name": "Other", "start_aa": 80, "end_aa": 100},
        ])
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.protein_domains(ld, ["Tx_A"], domains, show=False)
        # One backbone line + 2 domain rectangles = 3 children added.
        assert isinstance(p, GGPlot)
        built = ggplot_build(p)
        # two domain boxes drawn (geom_range layer has 2 rows)
        n = sum(len(d) for d in built.data if d is not None and "xmin" in d.columns)
        assert n >= 2

    def test_missing_cds_raises(self, catalog_gene1):
        gene_ad = AnnData(
            X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=CELLS),
            var=pd.DataFrame(index=["GENE1"]),
        )
        tx_ad = AnnData(
            X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=CELLS),
            var=pd.DataFrame({"gene_id": ["GENE1"]}, index=["Tx_A"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        ld.catalog = catalog_gene1  # cds is None by default
        with pytest.raises(ValueError, match="CDS"):
            pl.protein_domains(
                ld, ["Tx_A"],
                pd.DataFrame([{"tx_id": "Tx_A", "name": "X",
                               "start_aa": 1, "end_aa": 10}]),
                show=False,
            )


