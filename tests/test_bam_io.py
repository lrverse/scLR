"""Tests for ``sclr.bam._io``: the gene walk (read strand, gene-by-gene order) and the UMI collapse."""

from __future__ import annotations

from itertools import groupby
from operator import itemgetter

import pandas as pd
import pytest

pytest.importorskip("pysam")

from sclr.bam._io import collapse_umis, iter_gene_reads
from sclr.bam._resolve import BamContext
from tests._fixtures.bam import write_bam


def _ctx(*bam_paths):
    """One cell per BAM, each BAM calling its cell ``BC1`` (barcodes recycled across samples)."""
    paths = [str(p) for p in bam_paths]
    cells = [f"c{i + 1}" for i in range(len(paths))]
    return BamContext(paths=paths, cells=cells, cell_to_idx={c: i for i, c in enumerate(cells)}, n_cells=len(cells),
                      bc_by_path={p: {"BC1": c} for p, c in zip(paths, cells, strict=True)})


def _genes(strand="+"):
    return pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [900], "strand": [strand]}, index=["G"])


def _read(name, start, cigar, umi, is_reverse=False):
    return {"name": name, "ref_start_0based": start, "cigar": cigar, "cb": "BC1", "ub": umi, "is_reverse": is_reverse}


@pytest.fixture
def mixed_bam(tmp_path):
    """Two molecules on each strand; molecule F2 / R2 is read twice, a short read first."""
    reads = [_read("f1", 199, "300M", "F1"), _read("f2_short", 199, "100M", "F2"), _read("f2_long", 199, "500M", "F2"),
             _read("r1", 199, "300M", "R1", True), _read("r2_short", 199, "100M", "R2", True),
             _read("r2_long", 199, "500M", "R2", True),
             # an antisense read sharing F1's UMI: dropped before the collapse, it cannot stand in for F1
             _read("f1_anti_long", 150, "700M", "F1", True)]
    return write_bam(tmp_path / "mixed.bam", reads)


def _names(ctx, genes, **kw):
    return sorted(read.query_name for _g, read, _c, _u in iter_gene_reads(ctx, genes, **kw))


def _collapsed(ctx, genes, *, metrics=None, **kw):
    """Names of the reads standing for the molecules of a one-gene walk, in the order collapse_umis gives them."""
    reads = iter_gene_reads(ctx, genes, metrics=metrics, **kw)
    return [name for _c, _u, name in collapse_umis(reads, lambda read: read.query_name, metrics=metrics)]


class TestStrand:
    def test_forward_keeps_the_gene_strand(self, mixed_bam):
        m: dict = {}
        assert _names(_ctx(mixed_bam), _genes("+"), strand="forward", metrics=m) == ["f1", "f2_long", "f2_short"]
        assert m["reads_wrong_strand"] == 4
        # on a '-' gene the reverse-mapped reads are the sense ones, F1's antisense read among them
        assert _names(_ctx(mixed_bam), _genes("-"), strand="forward") == ["f1_anti_long", "r1", "r2_long", "r2_short"]

    def test_reverse_keeps_the_opposite_strand(self, mixed_bam):
        assert _names(_ctx(mixed_bam), _genes("+"), strand="reverse") == ["f1_anti_long", "r1", "r2_long", "r2_short"]

    def test_none_keeps_both(self, mixed_bam):
        assert len(_names(_ctx(mixed_bam), _genes("+"), strand=None)) == 7

    def test_bad_strand_raises(self, mixed_bam):
        with pytest.raises(ValueError, match="strand="):
            _names(_ctx(mixed_bam), _genes("+"), strand="+")

    def test_gene_without_strand_raises(self, mixed_bam):
        with pytest.raises(ValueError, match="no '\\+'/'-' strand"):
            _names(_ctx(mixed_bam), _genes("."), strand="forward")
        assert _names(_ctx(mixed_bam), _genes("."), strand=None)          # fine when strand is not used

    def test_missing_strand_column_raises(self, mixed_bam):
        with pytest.raises(ValueError, match="no 'strand' column"):
            _names(_ctx(mixed_bam), _genes("+").drop(columns="strand"), strand="forward")


class TestGeneOrder:
    def test_a_genes_reads_come_together_across_bams(self, tmp_path):
        two_genes = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [100, 1100], "end": [900, 1900],
                                  "strand": ["+", "+"]}, index=["G1", "G2"])
        reads = [_read("g1", 199, "300M", "U1"), _read("g2", 1199, "300M", "U2")]
        bam_a = write_bam(tmp_path / "a.bam", reads)
        bam_b = write_bam(tmp_path / "b.bam", reads)
        got = [(g, cell) for g, _read_, cell, _u in iter_gene_reads(_ctx(bam_a, bam_b), two_genes, strand="forward")]
        assert got == [("G1", "c1"), ("G1", "c2"), ("G2", "c1"), ("G2", "c2")]
        assert [g for g, _grp in groupby(got, key=itemgetter(0))] == ["G1", "G2"]


class TestCollapseUmis:
    def test_the_longest_read_stands_for_its_molecule(self, mixed_bam):
        m: dict = {}
        assert _collapsed(_ctx(mixed_bam), _genes("+"), strand="forward", metrics=m) == ["f1", "f2_long"]
        assert m["reads_umi_dup"] == 1

    def test_the_strand_check_runs_before_the_collapse(self, mixed_bam):
        # with both strands kept, F1's longest read is the antisense one
        got = _collapsed(_ctx(mixed_bam), _genes("+"), strand=None)
        assert sorted(got) == ["f1_anti_long", "f2_long", "r1", "r2_long"]

    def test_each_read_is_walked_once(self, mixed_bam):
        m: dict = {}
        _collapsed(_ctx(mixed_bam), _genes("+"), strand="forward", metrics=m)
        assert m["reads_total"] == 7
        assert m["reads_wrong_strand"] == 4

    def test_molecules_come_in_the_file_order_of_their_reads(self, tmp_path):
        reads = [_read(f"r{i}", 100 + 10 * i, "300M", f"U{i}") for i in range(5)]
        reads.append(_read("r1_longer", 105, "600M", "U1"))
        bam_path = write_bam(tmp_path / "order.bam", reads)
        assert _collapsed(_ctx(bam_path), _genes("+"), strand="forward") == ["r0", "r1_longer", "r2", "r3", "r4"]

    def test_a_tie_keeps_the_first_read(self, tmp_path):
        bam_path = write_bam(tmp_path / "tie.bam", [_read("first", 199, "300M", "U"), _read("second", 249, "300M", "U")])
        assert _collapsed(_ctx(bam_path), _genes("+"), strand="forward") == ["first"]

    def test_reads_without_a_umi_are_molecules_of_their_own(self, tmp_path):
        bam_path = write_bam(tmp_path / "no_umi.bam", [_read("a", 199, "300M", ""), _read("b", 199, "300M", "")])
        assert _collapsed(_ctx(bam_path), _genes("+"), strand="forward") == ["a", "b"]
        assert _collapsed(_ctx(bam_path), _genes("+"), strand="forward", drop_no_umi=True) == []

    def test_only_the_extract_is_kept(self, mixed_bam):
        reads = iter_gene_reads(_ctx(mixed_bam), _genes("+"), strand="forward")
        got = collapse_umis(reads, lambda read: (read.reference_start, read.reference_end))
        assert got == [("c1", "F1", (199, 499)), ("c1", "F2", (199, 699))]
