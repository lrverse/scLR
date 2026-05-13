"""Unit tests for ``sclr.core.gtf.parse_gtf``."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from sclr import TranscriptCatalog
from sclr._exceptions import ValidationError
from sclr.core.gtf import parse_gtf


# ---------------------------------------------------------------------------
# Tiny handcrafted GTF
# ---------------------------------------------------------------------------


def _write_gtf(text: str, path: Path) -> Path:
    """Write GTF text to disk; gzipped if path has .gz suffix."""
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as fh:
            fh.write(text)
    else:
        path.write_text(text)
    return path


# A toy GTF with:
# - 1 gene (ENSG_X) on + strand, chr1
# - 2 transcripts: TX_A (3 exons), TX_B (2 exons, skips middle exon of A)
# Coordinates chosen so SE detection works.
SIMPLE_GTF = """\
chr1\ttest\tgene\t100\t1000\t.\t+\t.\tgene_id "ENSG_X"; gene_name "X"; gene_biotype "protein_coding";
chr1\ttest\ttranscript\t100\t1000\t.\t+\t.\tgene_id "ENSG_X"; transcript_id "TX_A"; transcript_biotype "protein_coding";
chr1\ttest\texon\t100\t200\t.\t+\t.\tgene_id "ENSG_X"; transcript_id "TX_A"; exon_number "1";
chr1\ttest\texon\t400\t500\t.\t+\t.\tgene_id "ENSG_X"; transcript_id "TX_A"; exon_number "2";
chr1\ttest\texon\t800\t1000\t.\t+\t.\tgene_id "ENSG_X"; transcript_id "TX_A"; exon_number "3";
chr1\ttest\ttranscript\t100\t1000\t.\t+\t.\tgene_id "ENSG_X"; transcript_id "TX_B"; transcript_biotype "protein_coding";
chr1\ttest\texon\t100\t200\t.\t+\t.\tgene_id "ENSG_X"; transcript_id "TX_B"; exon_number "1";
chr1\ttest\texon\t800\t1000\t.\t+\t.\tgene_id "ENSG_X"; transcript_id "TX_B"; exon_number "2";
"""


class TestSimpleParse:
    @pytest.fixture
    def parsed(self, tmp_path):
        gtf = _write_gtf(SIMPLE_GTF, tmp_path / "simple.gtf")
        return parse_gtf(gtf)

    def test_returns_expected_keys(self, parsed):
        for k in ("genes", "transcripts", "exons", "junctions", "tx2junctions"):
            assert k in parsed

    def test_one_gene_two_transcripts(self, parsed):
        assert len(parsed["genes"]) == 1
        assert "ENSG_X" in parsed["genes"].index
        assert len(parsed["transcripts"]) == 2
        assert set(parsed["transcripts"].index) == {"TX_A", "TX_B"}

    def test_exon_count(self, parsed):
        assert len(parsed["exons"]) == 5

    def test_strand_preserved(self, parsed):
        assert (parsed["transcripts"]["strand"] == "+").all()

    def test_junctions_correctly_derived(self, parsed):
        j = parsed["junctions"]
        # Expect three unique junctions:
        # TX_A: 201-399 (E1→E2), 501-799 (E2→E3)
        # TX_B: 201-799 (E1→E3, skips middle) — exclusion junction
        expected = {"chr1:201-399:+", "chr1:501-799:+", "chr1:201-799:+"}
        assert set(j.index) == expected

    def test_tx2junctions_shape_and_values(self, parsed):
        j = parsed["junctions"]
        m = parsed["tx2junctions"]
        n_tx = len(parsed["transcripts"])
        n_jc = len(j)
        assert m.shape == (n_tx, n_jc)
        assert m.dtype == bool
        # TX_A uses 2 junctions, TX_B uses 1
        per_tx_counts = m.sum(axis=1).A1
        assert sorted(per_tx_counts.tolist()) == [1, 2]

    def test_junction_donor_acceptor_on_plus_strand(self, parsed):
        j = parsed["junctions"].loc["chr1:201-399:+"]
        # + strand: donor = intron start (201), acceptor = intron end (399)
        assert j["donor_site"] == 201
        assert j["acceptor_site"] == 399

    def test_id_base_strips_version(self, parsed):
        # parse_gtf produces id_base (the part before the first ".")
        # Our toy IDs have no version, so id_base == tx_id
        assert (parsed["transcripts"]["id_base"] == parsed["transcripts"].index).all()


class TestMinusStrand:
    @pytest.fixture
    def parsed(self, tmp_path):
        gtf_minus = SIMPLE_GTF.replace("\t+\t", "\t-\t")
        gtf = _write_gtf(gtf_minus, tmp_path / "minus.gtf")
        return parse_gtf(gtf)

    def test_donor_acceptor_flipped_on_minus(self, parsed):
        j = parsed["junctions"].loc["chr1:201-399:-"]
        # - strand: donor = intron_end (399), acceptor = intron_start (201)
        assert j["donor_site"] == 399
        assert j["acceptor_site"] == 201


class TestGzipped:
    def test_reads_gzipped(self, tmp_path):
        gtf = _write_gtf(SIMPLE_GTF, tmp_path / "simple.gtf.gz")
        parsed = parse_gtf(gtf)
        assert len(parsed["transcripts"]) == 2


class TestStrictness:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_gtf(tmp_path / "nope.gtf")

    def test_malformed_line_raises(self, tmp_path):
        bad = SIMPLE_GTF + "chr1\ttest\texon\tNOT_INT\t200\t.\t+\t.\tjunk;\n"
        gtf = _write_gtf(bad, tmp_path / "bad.gtf")
        with pytest.raises(ValidationError, match="non-integer coordinate"):
            parse_gtf(gtf)

    def test_wrong_field_count_raises(self, tmp_path):
        bad = SIMPLE_GTF + "chr1\ttoo\tfew\tfields\n"
        gtf = _write_gtf(bad, tmp_path / "bad.gtf")
        with pytest.raises(ValidationError, match="expected 9"):
            parse_gtf(gtf)

    def test_transcript_missing_gene_id_raises(self, tmp_path):
        bad = (
            'chr1\ttest\ttranscript\t100\t1000\t.\t+\t.\t'
            'transcript_id "TX_ORPHAN";\n'
            'chr1\ttest\texon\t100\t200\t.\t+\t.\t'
            'transcript_id "TX_ORPHAN";\n'
        )
        gtf = _write_gtf(bad, tmp_path / "bad.gtf")
        with pytest.raises(ValidationError, match="gene_id"):
            parse_gtf(gtf)

    def test_no_transcripts_raises(self, tmp_path):
        gtf = _write_gtf(
            'chr1\ttest\tgene\t100\t1000\t.\t+\t.\tgene_id "ENSG_X";\n',
            tmp_path / "no_tx.gtf",
        )
        with pytest.raises(ValidationError, match="no transcript rows"):
            parse_gtf(gtf)

    def test_overlapping_exons_raise(self, tmp_path):
        bad = (
            'chr1\ttest\ttranscript\t100\t500\t.\t+\t.\t'
            'gene_id "ENSG_X"; transcript_id "TX_OVERLAP";\n'
            'chr1\ttest\texon\t100\t300\t.\t+\t.\t'
            'gene_id "ENSG_X"; transcript_id "TX_OVERLAP";\n'
            'chr1\ttest\texon\t200\t500\t.\t+\t.\t'
            'gene_id "ENSG_X"; transcript_id "TX_OVERLAP";\n'
        )
        gtf = _write_gtf(bad, tmp_path / "overlap.gtf")
        with pytest.raises(ValidationError, match="overlapping"):
            parse_gtf(gtf)


# ---------------------------------------------------------------------------
# Catalog integration
# ---------------------------------------------------------------------------


class TestCatalogFromGtf:
    def test_constructs_valid_catalog(self, tmp_path):
        gtf = _write_gtf(SIMPLE_GTF, tmp_path / "simple.gtf")
        cat = TranscriptCatalog.from_gtf(gtf)
        assert isinstance(cat, TranscriptCatalog)
        assert len(cat.transcripts) == 2
        assert len(cat.junctions) == 3
        # query API works
        assert sorted(cat.get_junctions("TX_A")) == [
            "chr1:201-399:+", "chr1:501-799:+",
        ]


# ---------------------------------------------------------------------------
# Real FLAMES Day55 mini GTF
# ---------------------------------------------------------------------------


MINI_GTF = Path(__file__).parent / "data" / "flames_day55_mini.gtf.gz"


@pytest.mark.skipif(
    not MINI_GTF.exists(),
    reason="fixture GTF not built; run tests/data/build_fixture.py",
)
class TestRealGTF:
    @pytest.fixture(scope="class")
    def cat(self):
        return TranscriptCatalog.from_gtf(MINI_GTF)

    def test_loads(self, cat):
        assert len(cat.transcripts) > 0
        assert len(cat.junctions) > 0
        assert len(cat.genes) > 0

    def test_tx2junctions_consistent(self, cat):
        assert cat.tx2junctions.shape == (len(cat.transcripts), len(cat.junctions))

    def test_versioned_ids_preserved(self, cat):
        # Real Ensembl IDs include version (.N)
        assert any("." in t for t in list(cat.transcripts.index)[:50])
