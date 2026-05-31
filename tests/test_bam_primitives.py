"""Tests for ``sclr.bam`` pure-Python primitives.

These tests don't open a BAM — they exercise:

  - :func:`sclr.bam.build_chrom_map` — UCSC↔Ensembl normalization
  - :func:`sclr.bam.build_bam_bc_to_cell` — barcode plumbing
  - :func:`sclr.bam.umi_majority_vote` + :func:`collect_umi_evidence`
    — the DESIGN Principle 4 primitive

The BAM-backed primitives (open_bam / iter_reads / pileup / recover_*)
are exercised in ``test_bam_recovery.py``, which synthesizes a tiny
BAM with pysam.
"""

from __future__ import annotations

import pytest

from sclr.bam import (
    UmiVoteResult,
    build_bam_bc_to_cell,
    build_chrom_map,
    collect_umi_evidence,
    umi_majority_vote,
)


# ---------------------------------------------------------------------------
# chrom map
# ---------------------------------------------------------------------------


class TestBuildChromMap:
    def test_exact_match(self):
        m = build_chrom_map(["chr1", "chr2", "chrM"], ["chr1", "chr2"])
        assert m == {"chr1": "chr1", "chr2": "chr2"}

    def test_strip_chr_prefix(self):
        # BAM uses Ensembl-style (no chr); user supplies UCSC-style.
        m = build_chrom_map(["1", "2", "MT"], ["chr1", "chr2"])
        assert m == {"chr1": "1", "chr2": "2"}

    def test_add_chr_prefix(self):
        # BAM uses UCSC-style; user supplies Ensembl-style.
        m = build_chrom_map(["chr1", "chr2"], ["1", "2"])
        assert m == {"1": "chr1", "2": "chr2"}

    def test_chrm_to_mt(self):
        m = build_chrom_map(["1", "MT"], ["chrM"])
        assert m == {"chrM": "MT"}

    def test_mt_to_chrm(self):
        m = build_chrom_map(["chr1", "chrM"], ["MT"])
        assert m == {"MT": "chrM"}

    def test_unmapped_chrom_is_none_not_raise(self):
        # Intergenic / spike-in chroms legitimately have no BAM counterpart;
        # return None, do NOT raise. Caller decides what to do.
        m = build_chrom_map(["chr1"], ["chrUn_gl000001"])
        assert m == {"chrUn_gl000001": None}

    def test_handles_duplicates(self):
        m = build_chrom_map(["chr1"], ["chr1", "chr1", "chr1"])
        assert m == {"chr1": "chr1"}


# ---------------------------------------------------------------------------
# barcode plumbing
# ---------------------------------------------------------------------------


class TestBuildBamBcToCell:
    def test_pairs_cells_with_raw_barcodes(self):
        m = build_bam_bc_to_cell(
            ["cell0", "cell1", "cell2"],
            ["AAAA-1", "CCCC-1", "GGGG-2"],
        )
        assert m == {
            "AAAA-1": "cell0",
            "CCCC-1": "cell1",
            "GGGG-2": "cell2",
        }

    def test_obs_names_can_equal_raw_barcodes(self):
        # When the canonical cell names ARE the BAM barcodes, the
        # mapping is the identity.
        m = build_bam_bc_to_cell(["AAAA", "CCCC"], ["AAAA", "CCCC"])
        assert m == {"AAAA": "AAAA", "CCCC": "CCCC"}

    def test_collision_raises(self):
        # Two distinct cells share a raw barcode → refuse to pick.
        with pytest.raises(ValueError, match="collision"):
            build_bam_bc_to_cell(["c0", "c1"], ["AAAA-1", "AAAA-1"])

    def test_blank_raw_barcode_raises(self):
        # A cell with a missing raw_barcode is a contract violation —
        # readers must populate every row.
        with pytest.raises(ValueError, match="raw_barcode"):
            build_bam_bc_to_cell(["c0", "c1"], ["AAAA-1", ""])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="align by position"):
            build_bam_bc_to_cell(["c0", "c1"], ["AAAA"])


# ---------------------------------------------------------------------------
# UMI majority vote
# ---------------------------------------------------------------------------


class TestUmiMajorityVote:
    def test_clear_winner(self):
        # cell A, umi U1: A appears 5 times, G 1 time → unedited wins (A).
        # cell A, umi U2: G appears 3 times, A 0 → edited wins (G).
        evidence = {
            ("A", "U1"): {"A": 5, "G": 1},
            ("A", "U2"): {"G": 3},
        }
        result = umi_majority_vote(evidence)
        assert isinstance(result, UmiVoteResult)
        assert result.counts[("A", "A")] == 1
        assert result.counts[("A", "G")] == 1
        assert result.metrics["umi_voted"] == 2
        assert result.metrics["n_umis"] == 2
        assert result.metrics.get("umi_ambiguous", 0) == 0

    def test_tie_is_ambiguous(self):
        evidence = {("A", "U1"): {"A": 2, "G": 2}}
        result = umi_majority_vote(evidence)
        assert result.counts == {}  # tied UMIs contribute zero counts
        assert result.metrics["umi_ambiguous"] == 1

    def test_empty_outcomes(self):
        # A UMI cluster where every read had a deletion at the site:
        # 0 callable bases (`outcomes={}`), but RN > 0 from deletion
        # reads contributing to the molecule total. We must supply
        # `umi_read_totals` to model this — without it, RN sums to 0
        # and the UMI hits the `min_reads_per_umi` filter first.
        evidence = {("A", "U1"): {}}
        rn = {("A", "U1"): 4}
        result = umi_majority_vote(evidence, umi_read_totals=rn)
        assert result.counts == {}
        assert result.metrics["umi_empty"] == 1

    def test_min_reads_per_umi_filters(self):
        # RN = 2 (sum of outcome counts); min=3 rejects.
        evidence = {("A", "U1"): {"A": 1, "G": 1}}
        r = umi_majority_vote(evidence, min_reads_per_umi=3)
        assert r.metrics["umi_below_min_reads"] == 1
        assert r.counts == {}

    def test_external_rn_counts_deletion_toward_min_reads(self):
        # Two reads have callable bases (1 A, 1 G — tied → ambiguous WITHOUT
        # the RN filter); RN=3 because a third read had a deletion at the
        # site. With min_reads_per_umi=3 and umi_read_totals=3, the UMI
        # survives the RN filter, then the tie produces ambiguous.
        evidence = {("A", "U1"): {"A": 1, "G": 1}}
        rn = {("A", "U1"): 3}
        r = umi_majority_vote(evidence, min_reads_per_umi=3, umi_read_totals=rn)
        assert r.metrics.get("umi_below_min_reads", 0) == 0
        assert r.metrics["umi_ambiguous"] == 1

    def test_collect_umi_evidence_skips_empty_umi(self):
        # Reads with empty UMI tag MUST NOT be counted.
        triples = [
            ("cell1", "U1", "A"),
            ("cell1", "U1", "A"),
            ("cell1", "", "G"),  # dropped
            ("cell2", "U2", "G"),
        ]
        ev = collect_umi_evidence(triples)
        assert ev == {("cell1", "U1"): {"A": 2}, ("cell2", "U2"): {"G": 1}}
