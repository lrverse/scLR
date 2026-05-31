"""Integration tests using real FLAMES Day 55 output.

These tests exercise ``LongData`` on a small subset of the FLAMESv2 tutorial
dataset (50 cells × 5000 genes × 1000 transcripts), confirming that real-shape
data — versioned Ensembl IDs, sparse counts, GTF-derived ``gene_id`` mapping —
flows through the data structure without surprises.

The fixture is built by ``tests/data/build_fixture.py``. The resulting h5mu
is committed to the repo (~2.5 MB); rebuild it manually only when the upstream
FLAMES output changes.

NOTE: no junction modality and no catalog yet — those depend on Open Question
#9 (junction-source decision) and on TranscriptCatalog.from_gtf implementation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sclr import LongData

FIXTURE = Path(__file__).parent / "data" / "flames_day55_mini.h5mu"

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(),
    reason=(
        "real-data fixture not built; run "
        "`python tests/data/build_fixture.py` first"
    ),
)


@pytest.fixture(scope="module")
def real_ld() -> LongData:
    return sclr.read_h5lr(str(FIXTURE))


# ---------------------------------------------------------------------------
# Modality contract on real data
# ---------------------------------------------------------------------------


class TestRealModalities:
    def test_loads_as_longdata(self, real_ld):
        assert isinstance(real_ld, LongData)

    def test_has_expected_modalities(self, real_ld):
        # transcript is required, so it's always present; verify the rest
        assert "transcript" in real_ld.mod
        assert ("junction" in real_ld.mod) is False
        assert ("event" in real_ld.mod) is False
        assert (real_ld.catalog is not None) is False

    def test_expected_dimensions(self, real_ld):
        assert real_ld.n_obs == 50
        assert real_ld.mod["gene"].n_vars == 5000
        assert real_ld.mod["transcript"].n_vars == 1000

    def test_cell_obs_aligned_across_modalities(self, real_ld):
        assert list(real_ld.mod["gene"].obs_names) == list(real_ld.mod["transcript"].obs_names)

    def test_transcript_var_carries_gene_id(self, real_ld):
        assert "gene_id" in real_ld.mod["transcript"].var.columns
        gene_ids = real_ld.mod["transcript"].var["gene_id"]
        # every transcript in the FLAMES annotated GTF has a parent gene
        assert gene_ids.notna().all()
        assert (gene_ids != "").all()

    def test_transcript_ids_carry_version_suffix(self, real_ld):
        # FLAMES/Ensembl IDs come with ".N" — verify we don't silently strip
        assert any("." in tx for tx in real_ld.mod["transcript"].var_names[:50])


# ---------------------------------------------------------------------------
# require() against real data
# ---------------------------------------------------------------------------


class TestRealRequire:
    def test_require_transcript_passes(self, real_ld):
        real_ld.require("transcript")  # no raise

    def test_require_junction_raises_with_hint(self, real_ld):

        with pytest.raises(ValueError) as exc:
            real_ld.require("junction", _caller="pl.sashimi")
        msg = str(exc.value)
        assert "junction" in msg
        # hint must name a real way to provide junctions, not a kwarg that
        # `read_flames` does not accept
        assert "read_sicelore" in msg
        assert "load_junctions=True" not in msg


# ---------------------------------------------------------------------------
# h5mu round-trip on real data
# ---------------------------------------------------------------------------


class TestRealRoundTrip:
    def test_write_then_read_preserves_shapes(self, real_ld, tmp_path):
        out = tmp_path / "roundtrip.h5mu"
        sclr.write_h5lr(str(out), real_ld)
        reloaded = sclr.read_h5lr(str(out))

        assert reloaded.n_obs == real_ld.n_obs
        assert reloaded.mod["gene"].n_vars == real_ld.mod["gene"].n_vars
        assert reloaded.mod["transcript"].n_vars == real_ld.mod["transcript"].n_vars
        assert "transcript" in reloaded.mod
        assert not reloaded.has_junctions

    def test_write_then_read_preserves_data(self, real_ld, tmp_path):
        out = tmp_path / "roundtrip.h5mu"
        sclr.write_h5lr(str(out), real_ld)
        reloaded = sclr.read_h5lr(str(out))

        # gene-level X equality
        np.testing.assert_array_equal(
            real_ld.mod["gene"].X.toarray(), reloaded.mod["gene"].X.toarray()
        )
        # transcript-level X equality
        np.testing.assert_array_equal(
            real_ld.mod["transcript"].X.toarray(), reloaded.mod["transcript"].X.toarray()
        )

    def test_write_then_read_preserves_var(self, real_ld, tmp_path):
        out = tmp_path / "roundtrip.h5mu"
        sclr.write_h5lr(str(out), real_ld)
        reloaded = sclr.read_h5lr(str(out))

        assert list(reloaded.mod["gene"].var_names) == list(real_ld.mod["gene"].var_names)
        assert list(reloaded.mod["transcript"].var_names) == list(real_ld.mod["transcript"].var_names)
        # var["gene_id"] on transcript modality survives
        assert (
            reloaded.mod["transcript"].var["gene_id"].tolist()
            == real_ld.mod["transcript"].var["gene_id"].tolist()
        )

    def test_write_then_read_preserves_obs_names(self, real_ld, tmp_path):
        out = tmp_path / "roundtrip.h5mu"
        sclr.write_h5lr(str(out), real_ld)
        reloaded = sclr.read_h5lr(str(out))

        assert list(reloaded.mod["gene"].obs_names) == list(real_ld.mod["gene"].obs_names)
        assert list(reloaded.mod["transcript"].obs_names) == list(real_ld.mod["transcript"].obs_names)


# ---------------------------------------------------------------------------
# Realistic data properties (sanity checks; not contract enforcement)
# ---------------------------------------------------------------------------


class TestRealDataSanity:
    def test_gene_counts_are_sparse(self, real_ld):
        from scipy.sparse import issparse

        assert issparse(real_ld.mod["gene"].X)

    def test_transcript_counts_have_nonzero_signal(self, real_ld):
        # the fixture builder selected the top 1000 transcripts; they should
        # all have at least one read across the cell pool
        col_sums = np.asarray(real_ld.mod["transcript"].X.sum(axis=0)).ravel()
        assert (col_sums > 0).all()

    def test_gene_ids_use_ensembl_format(self, real_ld):
        # ENSG.../version
        assert all(g.startswith("ENSG") for g in real_ld.mod["gene"].var_names[:20])


# ---------------------------------------------------------------------------
# Catalog + events on the real subsetted GTF
# ---------------------------------------------------------------------------


MINI_GTF = Path(__file__).parent / "data" / "flames_day55_mini.gtf.gz"


@pytest.mark.skipif(
    not MINI_GTF.exists(),
    reason="fixture GTF not built; run tests/data/build_fixture.py",
)
class TestRealCatalogAndEvents:
    @pytest.fixture(scope="class")
    def cat(self):
        from sclr import TranscriptCatalog

        return TranscriptCatalog.from_gtf(MINI_GTF)

    def test_catalog_contains_fixture_transcripts(self, real_ld, cat):
        # The transcripts in the fixture's transcript modality should be a
        # subset of the catalog (which also includes sibling transcripts).
        fixture_tx = set(real_ld.mod["transcript"].var_names)
        cat_tx = set(cat.transcripts.index)
        missing = fixture_tx - cat_tx
        assert not missing, (
            f"{len(missing)} fixture transcripts not in catalog (e.g. "
            f"{sorted(missing)[:3]})"
        )

    def test_catalog_gene_ids_match_fixture(self, real_ld, cat):
        # Every transcript in fixture has a gene_id that points to a
        # gene in the catalog.
        for gid in real_ld.mod["transcript"].var["gene_id"].unique():
            assert gid in cat.genes.index, f"gene {gid} missing from catalog"

    def test_detect_events_on_real_catalog(self, cat):
        ev = cat.detect_events()
        # The subset of multi-transcript genes should produce events.
        assert len(ev) > 0
        types = set(ev["event_type"])
        # We expect multiple event types — real isoform-rich annotation
        assert len(types) >= 3

    def test_event_id_format_is_suppa2(self, cat):
        ev = cat.detect_events()
        for eid in ev.index[:30]:
            # `<gene>;<TYPE>:<chrom>:...:<strand>`
            assert ";" in eid
            parts = eid.split(";", 1)
            assert parts[0].startswith("ENSG")
            assert ":" in parts[1]
            assert eid.endswith(":+") or eid.endswith(":-")

    def test_full_load_with_catalog(self, real_ld):
        from sclr import TranscriptCatalog

        cat = TranscriptCatalog.from_gtf(MINI_GTF)
        # Reassemble LongData with catalog and verify queries work
        real_ld.catalog = cat
        assert (real_ld.catalog is not None)
        # Spot-check: query junctions for a fixture transcript
        any_tx = real_ld.mod["transcript"].var_names[0]
        if any_tx in cat.transcripts.index:
            _ = cat.get_junctions(any_tx)  # no raise
        # Reset to keep fixture clean for other tests
        if "catalog" in real_ld.uns:
            ldata_for_coupling.catalog = None

    def test_h5mu_round_trip_with_real_catalog(self, real_ld, tmp_path):
        """End-to-end: build catalog from the real mini GTF, detect events,
        write to .h5mu (catalog included), read back, and verify the
        catalog survived intact at production scale."""
        from sclr import LongData, TranscriptCatalog

        cat = TranscriptCatalog.from_gtf(MINI_GTF)
        cat.detect_events()
        assert cat.events is not None and len(cat.events) > 0

        # Build a fresh LongData (don't mutate the module-scoped fixture)
        ld = LongData(
            {"gene": real_ld.mod["gene"].copy(), "transcript": real_ld.mod["transcript"].copy()},
            catalog=cat,
        )
        out = tmp_path / "with_real_catalog.h5mu"
        sclr.write_h5lr(str(out), ld)  # default on_catalog="serialize"
        assert out.exists()

        # Round-trip
        reloaded = sclr.read_h5lr(str(out))
        assert reloaded.has_catalog
        rc = reloaded.catalog
        # Tables shapes match
        assert len(rc.genes) == len(cat.genes)
        assert len(rc.transcripts) == len(cat.transcripts)
        assert len(rc.exons) == len(cat.exons)
        assert len(rc.junctions) == len(cat.junctions)
        assert len(rc.events) == len(cat.events)
        # Specific transcripts / junctions survive
        assert list(rc.transcripts.index) == list(cat.transcripts.index)
        assert list(rc.junctions.index) == list(cat.junctions.index)
        # Sparse map preserved
        assert (rc.tx2junctions != cat.tx2junctions).nnz == 0
        # List-of-str event cols preserved
        sample_event = cat.events.index[0]
        assert (
            rc.events.loc[sample_event, "inclusion_junctions"]
            == cat.events.loc[sample_event, "inclusion_junctions"]
        )
