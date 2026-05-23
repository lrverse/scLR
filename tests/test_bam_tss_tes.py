"""Tests for ``sclr.bam.recover_tss_tes_from_bam``.

Build a synthetic indexed BAM where two genes are placed in the
reference with known TSS / TES geometry:

  - ``GENE_PLUS`` on chr1:100..1000 (+ strand)
      transcripts span the gene; reads from cluster A start at ~150,
      cluster B reads start at ~700 → two distinct TSS peaks.
  - ``GENE_MINUS`` on chr1:1500..2400 (- strand)
      transcripts on the negative strand; reads from cluster A end at
      ~2350 (= 5' end of the - strand transcript), cluster B reads
      end at ~1800 → two distinct TSS peaks on the - strand.

The strand-handling test specifically checks that the - strand gene's
5' end is the genomic-rightmost position, not the leftmost.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pysam = pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog, bam
from sclr._constants import TSS, TES


REF_NAME = "chr1"
REF_LEN = 3000
CELLS = ["c_0001-1", "c_0002-1", "c_0003-1", "c_0004-1"]
RAW_BCS = ["c_0001", "c_0002", "c_0003", "c_0004"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cat_2genes():
    genes = pd.DataFrame({
        "chrom":   ["chr1", "chr1"],
        "start":   [100,    1500],
        "end":     [1000,   2400],
        "strand":  ["+",    "-"],
        "biotype": ["pc",   "pc"],
        "name":    ["GENE_PLUS", "GENE_MINUS"],
    }, index=pd.Index(["GENE_PLUS", "GENE_MINUS"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["GENE_PLUS", "GENE_MINUS"],
        "chrom":   ["chr1", "chr1"],
        "start":   [100, 1500],
        "end":     [1000, 2400],
        "strand":  ["+", "-"],
        "length":  [901, 901],
        "biotype": ["pc", "pc"],
        "novel":   [False, False],
    }, index=pd.Index(["TX_PLUS", "TX_MINUS"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX_PLUS",  "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 1000, "strand": "+"},
        {"tx_id": "TX_MINUS", "exon_number": 1, "chrom": "chr1",
         "start": 1500, "end": 2400, "strand": "-"},
    ])
    junctions = pd.DataFrame(
        {
            "chrom": pd.Series([], dtype=str),
            "start": pd.Series([], dtype=int),
            "end":   pd.Series([], dtype=int),
            "strand": pd.Series([], dtype=str),
            "motif": pd.Series([], dtype=str),
            "canonical": pd.Series([], dtype=bool),
            "novel": pd.Series([], dtype=bool),
            "gene_id": pd.Series([], dtype=str),
            "gene_ids_all": pd.Series([], dtype=str),
            "donor_site": pd.Series([], dtype=int),
            "acceptor_site": pd.Series([], dtype=int),
        },
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions,
        tx2junctions=sp.csr_matrix((2, 0), dtype=bool),
    )


@pytest.fixture
def ld_4cells(cat_2genes):
    obs = pd.DataFrame({"cluster": ["A", "A", "B", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((4, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["GENE_PLUS", "GENE_MINUS"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((4, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(
            {"gene_id": ["GENE_PLUS", "GENE_MINUS"]},
            index=["TX_PLUS", "TX_MINUS"],
        ),
    )
    return LongData(
        {"gene": gene_ad, "transcript": tx_ad}, catalog=cat_2genes,
    )


def _make_header():
    return {"HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": REF_NAME, "LN": REF_LEN}]}


def _query_len(cigar: str) -> int:
    import re
    n = 0
    for m, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        if op in "MIS=X":
            n += int(m)
    return n


def _make_read(*, name, ref_start_0based, cigar, cb, ub, is_reverse=False,
               mapq=40):
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = "A" * _query_len(cigar)
    a.flag = 16 if is_reverse else 0
    a.reference_id = 0
    a.reference_start = ref_start_0based
    a.mapping_quality = mapq
    a.cigarstring = cigar
    a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
    a.set_tag("CB", cb)
    a.set_tag("UB", ub)
    return a


@pytest.fixture
def synthetic_bam(tmp_path):
    """20 reads per gene per peak; 2 peaks per gene; ± strand genes."""
    reads = []
    umi_counter = 0
    # GENE_PLUS, + strand: 5' end = read.reference_start + 1
    #   peak1 @ position 150 (reads start at ref0 = 149 → 1-based start 150)
    #   peak2 @ position 700
    # Cluster A uses peak1 heavily; cluster B uses peak2.
    for cell, cb_raw, peak_pos_for_cell in (
        (CELLS[0], RAW_BCS[0], 150),
        (CELLS[1], RAW_BCS[1], 150),
        (CELLS[2], RAW_BCS[2], 700),
        (CELLS[3], RAW_BCS[3], 700),
    ):
        for i in range(20):
            ref_start = peak_pos_for_cell - 1 + (i % 3 - 1)  # ±1 bp jitter
            cigar = "400M"
            reads.append(_make_read(
                name=f"plus_{cb_raw}_{i}",
                ref_start_0based=ref_start,
                cigar=cigar, cb=cb_raw, ub=f"UMI{umi_counter:06d}",
            ))
            umi_counter += 1

    # GENE_MINUS, - strand: 5' end = read.reference_end
    #   For - strand, "5' end" is genomic-rightmost.
    #   peak1 @ position 2350 (read aligns 1950..2349 → reference_end = 2350)
    #   peak2 @ position 1800
    # Cluster A uses peak1 (= position 2350); cluster B uses peak2.
    for cell, cb_raw, peak_pos_for_cell in (
        (CELLS[0], RAW_BCS[0], 2350),
        (CELLS[1], RAW_BCS[1], 2350),
        (CELLS[2], RAW_BCS[2], 1800),
        (CELLS[3], RAW_BCS[3], 1800),
    ):
        for i in range(20):
            # We want reference_end = peak_pos_for_cell (1-based inclusive).
            # pysam reference_end is 0-based exclusive — equals 1-based incl
            # last, so we set ref_start so that start + len(read) == peak_pos.
            jitter = i % 3 - 1
            cigar = "400M"
            ref_start = peak_pos_for_cell - 400 + jitter
            reads.append(_make_read(
                name=f"minus_{cb_raw}_{i}",
                ref_start_0based=ref_start,
                cigar=cigar, cb=cb_raw, ub=f"UMI{umi_counter:06d}",
                is_reverse=True,
            ))
            umi_counter += 1

    reads.sort(key=lambda r: r.reference_start)
    bam_path = tmp_path / "tss_tes.bam"
    with pysam.AlignmentFile(str(bam_path), "wb", header=_make_header()) as bf:
        for r in reads:
            bf.write(r)
    sorted_path = tmp_path / "tss_tes.sorted.bam"
    pysam.sort("-o", str(sorted_path), str(bam_path))
    pysam.index(str(sorted_path))
    return sorted_path


# ---------------------------------------------------------------------------
# Recovery contract
# ---------------------------------------------------------------------------


class TestRecovery:
    def test_returns_anndata_and_attaches_mod(self, ld_4cells, synthetic_bam):
        ad = bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            cluster_window=50, min_reads_per_peak=5, min_reads_per_umi=1,
        )
        assert isinstance(ad, AnnData)
        assert TSS in ld_4cells.mod
        # 2 genes × 2 peaks = 4 sites
        assert ad.n_vars == 4
        assert ad.n_obs == 4

    def test_var_schema_complete(self, ld_4cells, synthetic_bam):
        bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        from sclr._constants import VAR_TSS_COLS
        for col in VAR_TSS_COLS:
            assert col in ld_4cells.tss.var.columns, f"missing {col!r}"

    def test_layers_populated(self, ld_4cells, synthetic_bam):
        bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        assert "counts" in ld_4cells.tss.layers
        assert "proportion" in ld_4cells.tss.layers

    def test_peak_centres_match_design(self, ld_4cells, synthetic_bam):
        """De-novo peak calling should find peaks at ~150 / ~700 (+ gene)
        and ~2350 / ~1800 (- gene)."""
        bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        var = ld_4cells.tss.var
        plus_peaks = sorted(
            var.loc[var["gene_id"] == "GENE_PLUS", "tss_position"].astype(int)
        )
        minus_peaks = sorted(
            var.loc[var["gene_id"] == "GENE_MINUS", "tss_position"].astype(int)
        )
        # Allow ±2 bp jitter.
        assert any(abs(p - 150) <= 2 for p in plus_peaks), plus_peaks
        assert any(abs(p - 700) <= 2 for p in plus_peaks), plus_peaks
        assert any(abs(p - 1800) <= 2 for p in minus_peaks), minus_peaks
        assert any(abs(p - 2350) <= 2 for p in minus_peaks), minus_peaks

    def test_strand_handling_minus_gene_5p_is_rightmost(
        self, ld_4cells, synthetic_bam,
    ):
        """For - strand gene, 5' end MUST be the genomic-rightmost position,
        NOT the leftmost. Sanity-check by comparing 5p vs 3p recovery on
        the minus gene."""
        bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        tss_var = ld_4cells.tss.var
        minus_5p = sorted(
            tss_var.loc[tss_var["gene_id"] == "GENE_MINUS", "tss_position"].astype(int)
        )

        # Re-run for 3p; expect MINUS peaks at the LEFT (ref start side).
        bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="3p",
            cluster_window=50, min_reads_per_peak=5,
        )
        tes_var = ld_4cells.tes.var
        minus_3p = sorted(
            tes_var.loc[tes_var["gene_id"] == "GENE_MINUS", "tes_position"].astype(int)
        )

        # 5' peak centres of minus gene are large genomic positions (1800, 2350)
        # 3' peak centres of minus gene are small genomic positions (~1551, ~1401)
        assert min(minus_5p) > 1500
        assert max(minus_3p) < 2000

    def test_proportion_layer_sums_to_one_per_gene_per_cell(
        self, ld_4cells, synthetic_bam,
    ):
        bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        prop = ld_4cells.tss.layers["proportion"].toarray()
        gene_ids = ld_4cells.tss.var["gene_id"].astype(str).to_numpy()
        for g in pd.unique(gene_ids):
            cols = np.where(gene_ids == g)[0]
            per_cell_sum = prop[:, cols].sum(axis=1)
            # Each cell with non-zero counts at this gene → sums to 1.
            mask = per_cell_sum > 0
            np.testing.assert_allclose(
                per_cell_sum[mask], 1.0, atol=1e-5,
            )


# ---------------------------------------------------------------------------
# Annotated mode
# ---------------------------------------------------------------------------


class TestAnnotatedMode:
    def test_assigns_to_provided_sites(self, ld_4cells, synthetic_bam):
        sites = pd.DataFrame({
            "gene_id":  ["GENE_PLUS", "GENE_PLUS",
                         "GENE_MINUS", "GENE_MINUS"],
            "chrom":    ["chr1"] * 4,
            "position": [150, 700, 1800, 2350],
            "strand":   ["+", "+", "-", "-"],
        })
        bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            sites=sites, cluster_window=20, min_reads_per_peak=1,
        )
        assert ld_4cells.tss.n_vars == 4


# ---------------------------------------------------------------------------
# Validation paths
# ---------------------------------------------------------------------------


class TestValidation:
    def test_bad_end_raises(self, ld_4cells, synthetic_bam):
        from sclr._exceptions import ValidationError
        with pytest.raises(ValidationError, match="end="):
            bam.recover_tss_tes_from_bam(
                ld_4cells, str(synthetic_bam), end="middle",
            )

    def test_no_catalog_raises(self, ld_4cells, synthetic_bam):
        from sclr._exceptions import CatalogError
        del ld_4cells.uns["catalog"]
        with pytest.raises(CatalogError, match="no catalog"):
            bam.recover_tss_tes_from_bam(
                ld_4cells, str(synthetic_bam), end="5p",
            )

    def test_zero_cluster_window_raises(self, ld_4cells, synthetic_bam):
        from sclr._exceptions import ValidationError
        with pytest.raises(ValidationError, match="cluster_window"):
            bam.recover_tss_tes_from_bam(
                ld_4cells, str(synthetic_bam), end="5p",
                cluster_window=0,
            )

    def test_min_reads_per_peak_floor(self, ld_4cells, synthetic_bam):
        """With min_reads_per_peak=100 (above any cluster's support),
        no peaks should survive → empty AnnData."""
        ad = bam.recover_tss_tes_from_bam(
            ld_4cells, str(synthetic_bam), end="5p",
            cluster_window=50, min_reads_per_peak=100,
        )
        assert ad.n_vars == 0
