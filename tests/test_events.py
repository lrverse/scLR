"""Unit tests for ``TranscriptCatalog.detect_events``."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from sclr import TranscriptCatalog


def _write_gtf(text: str, path: Path) -> Path:
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as fh:
            fh.write(text)
    else:
        path.write_text(text)
    return path


# ---------------------------------------------------------------------------
# Hand-crafted GTFs targeting individual event types
# ---------------------------------------------------------------------------


def _build_gtf(rows: list[tuple]) -> str:
    """Build a GTF string from a list of (chrom, feat, start, end, strand, attrs)."""
    return "".join(
        f"{c}\ttest\t{f}\t{s}\t{e}\t.\t{st}\t.\t{a}\n"
        for c, f, s, e, st, a in rows
    )


def _attr(**kw) -> str:
    return "".join(f'{k} "{v}"; ' for k, v in kw.items())


# ============================ SE event ====================================
#  TX_A: exon 100-200, exon 400-500, exon 800-1000  (includes middle)
#  TX_B: exon 100-200, exon 800-1000                (skips middle)
GTF_SE = _build_gtf([
    ("chr1", "transcript", 100, 1000, "+", _attr(gene_id="G1", transcript_id="TX_A")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
    ("chr1", "exon", 400, 500, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="2")),
    ("chr1", "exon", 800, 1000, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="3")),
    ("chr1", "transcript", 100, 1000, "+", _attr(gene_id="G1", transcript_id="TX_B")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="1")),
    ("chr1", "exon", 800, 1000, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="2")),
])


# ============================ A5SS event (+ strand) =======================
# Two transcripts share an acceptor (downstream exon start) but the upstream
# exon ends differ → alternative donor → A5SS on + strand.
# TX_A: exon 100-200, exon 400-500
# TX_B: exon 100-300, exon 400-500    (upstream exon longer → donor shifted)
GTF_A5SS = _build_gtf([
    ("chr1", "transcript", 100, 500, "+", _attr(gene_id="G1", transcript_id="TX_A")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
    ("chr1", "exon", 400, 500, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="2")),
    ("chr1", "transcript", 100, 500, "+", _attr(gene_id="G1", transcript_id="TX_B")),
    ("chr1", "exon", 100, 300, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="1")),
    ("chr1", "exon", 400, 500, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="2")),
])


# ============================ A3SS event (+ strand) =======================
# Same donor (upstream exon end), different acceptors (downstream exon starts)
# TX_A: 100-200, 400-500
# TX_B: 100-200, 350-500
GTF_A3SS = _build_gtf([
    ("chr1", "transcript", 100, 500, "+", _attr(gene_id="G1", transcript_id="TX_A")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
    ("chr1", "exon", 400, 500, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="2")),
    ("chr1", "transcript", 100, 500, "+", _attr(gene_id="G1", transcript_id="TX_B")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="1")),
    ("chr1", "exon", 350, 500, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="2")),
])


# ============================ RI event ====================================
# TX_A: one exon 100-1000 (retains the intron implicitly)
# TX_B: 100-300, 700-1000  (junction 301-699 → retained inside TX_A's exon)
GTF_RI = _build_gtf([
    ("chr1", "transcript", 100, 1000, "+", _attr(gene_id="G1", transcript_id="TX_A")),
    ("chr1", "exon", 100, 1000, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
    ("chr1", "transcript", 100, 1000, "+", _attr(gene_id="G1", transcript_id="TX_B")),
    ("chr1", "exon", 100, 300, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="1")),
    ("chr1", "exon", 700, 1000, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="2")),
])


# ============================ MX event ====================================
# Two transcripts sharing flanking U and D, but using mutually exclusive
# middle exons.
# TX_A: U(100-200), M1(300-400), D(700-800)
# TX_B: U(100-200), M2(500-600), D(700-800)
GTF_MX = _build_gtf([
    ("chr1", "transcript", 100, 800, "+", _attr(gene_id="G1", transcript_id="TX_A")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
    ("chr1", "exon", 300, 400, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="2")),
    ("chr1", "exon", 700, 800, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="3")),
    ("chr1", "transcript", 100, 800, "+", _attr(gene_id="G1", transcript_id="TX_B")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="1")),
    ("chr1", "exon", 500, 600, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="2")),
    ("chr1", "exon", 700, 800, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="3")),
])


# ============================ AF event ====================================
# Different first exons sharing a common second exon (500-600).
# TX_A: 100-200, 500-600
# TX_B: 250-350, 500-600
GTF_AF = _build_gtf([
    ("chr1", "transcript", 100, 600, "+", _attr(gene_id="G1", transcript_id="TX_A")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
    ("chr1", "exon", 500, 600, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="2")),
    ("chr1", "transcript", 250, 600, "+", _attr(gene_id="G1", transcript_id="TX_B")),
    ("chr1", "exon", 250, 350, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="1")),
    ("chr1", "exon", 500, 600, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="2")),
])


# ============================ AL event ====================================
# Different last exons sharing a common penultimate exon.
# TX_A: 100-200, 400-500
# TX_B: 100-200, 600-700
GTF_AL = _build_gtf([
    ("chr1", "transcript", 100, 500, "+", _attr(gene_id="G1", transcript_id="TX_A")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
    ("chr1", "exon", 400, 500, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="2")),
    ("chr1", "transcript", 100, 700, "+", _attr(gene_id="G1", transcript_id="TX_B")),
    ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="1")),
    ("chr1", "exon", 600, 700, "+", _attr(gene_id="G1", transcript_id="TX_B", exon_number="2")),
])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _cat(tmp_path: Path, gtf_text: str, name: str) -> TranscriptCatalog:
    p = tmp_path / f"{name}.gtf"
    p.write_text(gtf_text)
    return TranscriptCatalog.from_gtf(p)


class TestSE:
    def test_detects_se(self, tmp_path):
        cat = _cat(tmp_path, GTF_SE, "se")
        ev = cat.detect_events(types=["SE"])
        assert len(ev) == 1
        eid = ev.index[0]
        assert eid.startswith("G1;SE:chr1:")
        # event must reference the middle exon's region
        assert ev.loc[eid, "alt_region"] == "chr1:400-500"
        assert ev.loc[eid, "strand"] == "+"
        assert len(ev.loc[eid, "inclusion_junctions"]) == 2
        assert len(ev.loc[eid, "exclusion_junctions"]) == 1

    def test_no_se_when_no_exclusion_junction(self, tmp_path):
        # Single transcript: no alternative form exists
        only_a = _build_gtf([
            ("chr1", "transcript", 100, 1000, "+", _attr(gene_id="G1", transcript_id="TX_A")),
            ("chr1", "exon", 100, 200, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="1")),
            ("chr1", "exon", 400, 500, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="2")),
            ("chr1", "exon", 800, 1000, "+", _attr(gene_id="G1", transcript_id="TX_A", exon_number="3")),
        ])
        cat = _cat(tmp_path, only_a, "single")
        ev = cat.detect_events(types=["SE"])
        assert len(ev) == 0


class TestA5SS:
    def test_detects_a5ss_on_plus_strand(self, tmp_path):
        cat = _cat(tmp_path, GTF_A5SS, "a5ss")
        ev = cat.detect_events(types=["A5SS"])
        assert len(ev) == 1
        eid = ev.index[0]
        assert eid.startswith("G1;A5SS:")
        assert ev.loc[eid, "strand"] == "+"
        # GTF_A5SS:
        #   TX_A intron 201..399 → donor at 201
        #   TX_B intron 301..399 → donor at 301 (acceptor shared at 399)
        # bases ambiguous between the two forms = [201, 300]
        # (intronic in TX_A; exonic in TX_B because its upstream exon ends at 300)
        assert ev.loc[eid, "alt_region"] == "chr1:201-300"

    def test_a5ss_alt_region_excludes_unambiguously_exonic_bases(self, tmp_path):
        """Regression: pre-fix code returned chr1:200-300; base 200 is exonic
        in *both* forms (TX_A exon 100-200, TX_B exon 100-300) so must not
        appear in alt_region."""
        cat = _cat(tmp_path, GTF_A5SS, "a5ss_regress")
        ev = cat.detect_events(types=["A5SS"])
        alt = ev["alt_region"].iloc[0]
        chrom, span = alt.split(":")
        lo, hi = map(int, span.split("-"))
        assert lo == 201  # NOT 200
        assert hi == 300


class TestA3SS:
    def test_detects_a3ss_on_plus_strand(self, tmp_path):
        cat = _cat(tmp_path, GTF_A3SS, "a3ss")
        ev = cat.detect_events(types=["A3SS"])
        assert len(ev) == 1
        eid = ev.index[0]
        assert eid.startswith("G1;A3SS:")
        # GTF_A3SS:
        #   TX_A intron 201..399 → acceptor at 399
        #   TX_B intron 201..349 → acceptor at 349 (donor shared at 201)
        # bases ambiguous = [350, 399]
        # (exonic in TX_B because downstream exon starts at 350; intronic in TX_A)
        assert ev.loc[eid, "alt_region"] == "chr1:350-399"

    def test_a3ss_alt_region_excludes_unambiguously_exonic_bases(self, tmp_path):
        """Regression: pre-fix code returned chr1:350-400; base 400 is exonic
        in *both* forms (TX_A exon 400-500, TX_B exon 350-500) so must not
        appear in alt_region."""
        cat = _cat(tmp_path, GTF_A3SS, "a3ss_regress")
        ev = cat.detect_events(types=["A3SS"])
        alt = ev["alt_region"].iloc[0]
        chrom, span = alt.split(":")
        lo, hi = map(int, span.split("-"))
        assert lo == 350
        assert hi == 399  # NOT 400


class TestRI:
    def test_detects_ri(self, tmp_path):
        cat = _cat(tmp_path, GTF_RI, "ri")
        ev = cat.detect_events(types=["RI"])
        assert len(ev) >= 1
        ri_rows = ev[ev["event_type"] == "RI"]
        assert len(ri_rows) >= 1


class TestMX:
    def test_detects_mx(self, tmp_path):
        cat = _cat(tmp_path, GTF_MX, "mx")
        ev = cat.detect_events(types=["MX"])
        assert len(ev) >= 1
        assert (ev["event_type"] == "MX").all()


class TestAF:
    def test_detects_af(self, tmp_path):
        cat = _cat(tmp_path, GTF_AF, "af")
        ev = cat.detect_events(types=["AF"])
        assert len(ev) == 1
        assert ev["event_type"].iloc[0] == "AF"


class TestAL:
    def test_detects_al(self, tmp_path):
        cat = _cat(tmp_path, GTF_AL, "al")
        ev = cat.detect_events(types=["AL"])
        assert len(ev) == 1
        assert ev["event_type"].iloc[0] == "AL"


class TestEntryPoint:
    def test_unknown_type_raises(self, tmp_path):
        cat = _cat(tmp_path, GTF_SE, "se")
        with pytest.raises(ValueError, match="Unknown event types"):
            cat.detect_events(types=["NOT_A_TYPE"])

    def test_default_types_returns_combined(self, tmp_path):
        cat = _cat(tmp_path, GTF_SE, "se")
        ev = cat.detect_events()
        # SE present, others should be absent (this gene only has SE)
        assert "SE" in set(ev["event_type"])

    def test_idempotent(self, tmp_path):
        cat = _cat(tmp_path, GTF_SE, "se")
        ev1 = cat.detect_events()
        ev2 = cat.detect_events()
        assert ev1.equals(ev2)


# ---------------------------------------------------------------------------
# Real FLAMES Day55 mini GTF
# ---------------------------------------------------------------------------


MINI_GTF = Path(__file__).parent / "data" / "flames_day55_mini.gtf.gz"


@pytest.mark.skipif(
    not MINI_GTF.exists(),
    reason="fixture GTF not built; run tests/data/build_fixture.py",
)
class TestRealEvents:
    @pytest.fixture(scope="class")
    def events(self):
        cat = TranscriptCatalog.from_gtf(MINI_GTF)
        return cat.detect_events()

    def test_detects_some_events(self, events):
        assert len(events) > 0

    def test_event_id_format(self, events):
        # All event IDs follow `<gene>;<TYPE>:<chrom>:...:<strand>`
        for eid in events.index[:50]:
            assert ";" in eid
            assert ":" in eid

    def test_event_types_present(self, events):
        types = set(events["event_type"])
        assert types.issubset({"SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL"})
        # Real annotated transcriptome should hit at least 3 types
        assert len(types) >= 3
