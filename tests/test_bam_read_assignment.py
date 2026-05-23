"""Tests for ``sclr.bam.assign_reads_to_transcripts``.

Design
------
One gene with **two annotated transcripts** sharing the first and
last exons but differing in the middle:

  Gene G (chr1, +)
    TX_short  uses exons E1 + E2_short + E4   → introns {(201-499), (601-899)}
    TX_long   uses exons E1 + E2_long  + E4   → introns {(201-399), (701-899)}

Synthesise reads:
  - 20 with TX_short's CIGAR  → should assign to TX_short, score 1.0
  - 20 with TX_long's  CIGAR  → should assign to TX_long,  score 1.0
  - 10 with a novel intron set (single intron 250-450 not in either)
    → should be marked is_novel=True
  - 5 with TX_short's CIGAR but ALSO a novel intron → is_novel=True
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
from sclr._exceptions import CatalogError, ValidationError


REF_NAME = "chr1"
REF_LEN = 2000
CELLS = ["c_0001-1", "c_0002-1"]
RAW_BCS = ["c_0001", "c_0002"]


@pytest.fixture
def cat_two_tx():
    """2 transcripts sharing E1+E4 but differing in middle exons.

    TX_short:  E1(100-200) + E2s(500-600) + E4(900-1000)
               → introns {(201-499), (601-899)}
    TX_long:   E1(100-200) + E2l(400-700) + E4(900-1000)
               → introns {(201-399), (701-899)}
    """
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [1000],
        "strand": ["+"], "biotype": ["pc"], "name": ["G"],
    }, index=pd.Index(["G"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["G", "G"],
        "chrom": ["chr1", "chr1"], "start": [100, 100], "end": [1000, 1000],
        "strand": ["+", "+"], "length": [303, 503],
        "biotype": ["pc", "pc"], "novel": [False, False],
    }, index=pd.Index(["TX_short", "TX_long"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX_short", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX_short", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "TX_short", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 2, "chrom": "chr1",
         "start": 400, "end": 700, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
    ])
    # 4 distinct catalog junctions
    juncs = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr1", "chr1"],
        "start": [201, 601, 201, 701],
        "end":   [499, 899, 399, 899],
        "strand": ["+", "+", "+", "+"],
        "motif": ["GT-AG"] * 4, "canonical": [True] * 4, "novel": [False] * 4,
        "gene_id": ["G"] * 4, "gene_ids_all": ["G"] * 4,
        "donor_site": [201, 601, 201, 701],
        "acceptor_site": [499, 899, 399, 899],
    }, index=pd.Index([
        "chr1:201-499:+", "chr1:601-899:+",
        "chr1:201-399:+", "chr1:701-899:+",
    ], name="junction_id"))
    # tx2junctions: row = tx, col = junction (in junctions.index order)
    # TX_short uses (201-499) + (601-899)  → cols 0, 1
    # TX_long  uses (201-399) + (701-899)  → cols 2, 3
    tx2j = sp.csr_matrix(np.array([
        [True,  True,  False, False],
        [False, False, True,  True],
    ]), dtype=bool)
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=juncs, tx2junctions=tx2j,
    )


@pytest.fixture
def ld_2cells(cat_two_tx):
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["G", "G"]},
                        index=["TX_short", "TX_long"]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad},
                    catalog=cat_two_tx)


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
def assignment_bam(tmp_path):
    """Synthetic BAM with reads in 4 categories."""
    # CIGAR for each category:
    #   TX_short — 101M 299N 101M 299N 101M  (introns 201-499 & 601-899)
    #   TX_long  — 101M 199N 301M 199N 101M  (introns 201-399 & 701-899)
    #   novel    — 101M 200N 600M            (single intron 251-450 ≈ 251-450)
    #     Actually: ref_start=99, 101M -> covers 100-200, then 200N covers
    #     201-400, then 600M covers 401-1000. So intron is 201-400 → not
    #     in catalog (catalog has 201-399 and 201-499). The intron 201-400
    #     is NOT in either tx.
    #   novel+TX_short_pattern — 101M 299N 50M 50N 50M 199N 101M  (extra spurious N)
    reads = []
    umi = 0

    def add(state, cigar, n):
        nonlocal umi
        for i in range(n):
            cb_raw = RAW_BCS[i % 2]
            reads.append(_make_read(
                name=f"{state}_{i}", ref_start_0based=99,
                cigar=cigar, cb=cb_raw, ub=f"UMI{umi:06d}",
            ))
            umi += 1

    add("TX_short",   "101M299N101M299N101M", 20)
    add("TX_long",    "101M199N301M199N101M", 20)
    add("novel_only", "101M200N600M",         10)
    # ↑ creates an intron at 201..400 (1-based incl) — not in catalog.
    #   Pure novel: r_set = {(201, 400)}; gene_pool = {(201,499), (601,899),
    #   (201,399), (701,899)} → novel_introns = {(201,400)} → is_novel=True.
    add("TX_short_plus_novel",
        "101M199N50M250N50M199N101M", 5)
    # ↑ introns at 201..399 (matches catalog!), 450..699 (NOVEL), and
    #   750..899 (NOT in catalog either). So r_set has 1 catalog intron and
    #   2 novel introns. Best match would be TX_long (201-399 in common =
    #   Jaccard 1/4), but the novel introns trigger is_novel.

    reads.sort(key=lambda r: r.reference_start)
    bam_path = tmp_path / "assign.bam"
    with pysam.AlignmentFile(str(bam_path), "wb", header=_make_header()) as bf:
        for r in reads:
            bf.write(r)
    sorted_path = tmp_path / "assign.sorted.bam"
    pysam.sort("-o", str(sorted_path), str(bam_path))
    pysam.index(str(sorted_path))
    return sorted_path


# ===========================================================================
# Assignment contract
# ===========================================================================


class TestAssign:
    def test_tx_short_correctly_assigned(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(
            ld_2cells, str(assignment_bam),
        )
        # Use regex to exclude TX_short_plus_novel_*
        short = df[df["read_id"].str.match(r"^TX_short_\d+$")]
        assert len(short) == 20
        # Every TX_short read should get tx_id == TX_short, score 1.0
        assert (short["tx_id"] == "TX_short").all()
        assert (short["match_score"] >= 0.99).all()
        assert (~short["is_novel"]).all()

    def test_tx_long_correctly_assigned(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(
            ld_2cells, str(assignment_bam),
        )
        lon = df[df["read_id"].str.match(r"^TX_long_\d+$")]
        assert len(lon) == 20
        assert (lon["tx_id"] == "TX_long").all()
        assert (lon["match_score"] >= 0.99).all()

    def test_novel_flag_set(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(
            ld_2cells, str(assignment_bam),
        )
        novel = df[df["read_id"].str.startswith("novel_only_")]
        assert len(novel) == 10
        assert novel["is_novel"].all()
        # Their tx_id should be ""
        assert (novel["tx_id"] == "").all()

    def test_mixed_novel_flag_set(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(
            ld_2cells, str(assignment_bam),
        )
        mixed = df[df["read_id"].str.startswith("TX_short_plus_novel_")]
        assert len(mixed) == 5
        # Has novel introns → is_novel=True
        assert mixed["is_novel"].all()

    def test_write_to_uns(self, ld_2cells, assignment_bam):
        bam.assign_reads_to_transcripts(
            ld_2cells, str(assignment_bam), write=True,
        )
        assert "read_tx_assignment" in ld_2cells.uns
        payload = ld_2cells.uns["read_tx_assignment"]
        assert payload["schema_version"] == "1.0"
        assert payload["summary"]["n_reads_assigned"] >= 55

    def test_bad_min_match_score_raises(self, ld_2cells, assignment_bam):
        with pytest.raises(ValidationError, match="min_match_score"):
            bam.assign_reads_to_transcripts(
                ld_2cells, str(assignment_bam),
                min_match_score=1.5,
            )

    def test_no_catalog_raises(self, ld_2cells, assignment_bam):
        del ld_2cells.uns["catalog"]
        with pytest.raises(CatalogError, match="no catalog"):
            bam.assign_reads_to_transcripts(
                ld_2cells, str(assignment_bam),
            )

    def test_unknown_gene_raises(self, ld_2cells, assignment_bam):
        with pytest.raises(ValidationError, match="unknown gene_id"):
            bam.assign_reads_to_transcripts(
                ld_2cells, str(assignment_bam), genes=["BOGUS"],
            )

    def test_dedupe_umi_false_keeps_duplicates(
        self, ld_2cells, assignment_bam,
    ):
        # In our synthetic BAM every UMI is unique already, so the
        # rowcount should match either way — this test confirms the
        # arg doesn't crash.
        df_dedup = bam.assign_reads_to_transcripts(
            ld_2cells, str(assignment_bam), dedupe_umi=True,
        )
        df_nodedup = bam.assign_reads_to_transcripts(
            ld_2cells, str(assignment_bam), dedupe_umi=False,
        )
        assert len(df_dedup) == len(df_nodedup) == 55
