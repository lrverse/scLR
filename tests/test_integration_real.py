"""Tests on the real FLAMES Day 55 subset and its matching mini GTF.

The fixture (50 cells × 5000 genes × 1000 transcripts) is built by
``tests/data/build_fixture.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import issparse

import sclr
from sclr import LongData, TranscriptCatalog

FIXTURE = Path(__file__).parent / "data" / "flames_day55_mini.h5lr"
MINI_GTF = Path(__file__).parent / "data" / "flames_day55_mini.gtf.gz"

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(),
    reason="real-data fixture not built; run `python tests/data/build_fixture.py`",
)


@pytest.fixture(scope="module")
def real_ld() -> LongData:
    return sclr.read_h5lr(str(FIXTURE))


@pytest.fixture(scope="module")
def reloaded(real_ld, tmp_path_factory) -> LongData:
    out = tmp_path_factory.mktemp("real") / "roundtrip.h5lr"
    sclr.write_h5lr(str(out), real_ld)
    return sclr.read_h5lr(str(out))


class TestRealModalities:
    def test_loads_as_longdata(self, real_ld):
        assert isinstance(real_ld, LongData)

    def test_has_expected_modalities(self, real_ld):
        assert "transcript" in real_ld.mod
        assert "junction" not in real_ld.mod
        assert "event" not in real_ld.mod
        assert real_ld.catalog is None

    def test_expected_dimensions(self, real_ld):
        assert real_ld.n_obs == 50
        assert real_ld.mod["gene"].n_vars == 5000
        assert real_ld.mod["transcript"].n_vars == 1000

    def test_cell_obs_aligned_across_modalities(self, real_ld):
        assert list(real_ld.mod["gene"].obs_names) == list(real_ld.mod["transcript"].obs_names)

    def test_transcript_var_carries_gene_id(self, real_ld):
        gene_ids = real_ld.mod["transcript"].var["gene_id"]
        assert gene_ids.notna().all()
        assert (gene_ids != "").all()

    def test_ids_are_versioned_ensembl(self, real_ld):
        assert any("." in tx for tx in real_ld.mod["transcript"].var_names[:50])
        assert all(g.startswith("ENSG") for g in real_ld.mod["gene"].var_names[:20])

    def test_counts_sparse_with_signal(self, real_ld):
        assert issparse(real_ld.mod["gene"].X)
        col_sums = np.asarray(real_ld.mod["transcript"].X.sum(axis=0)).ravel()
        assert (col_sums > 0).all()


class TestRealRoundTrip:
    def test_preserves_shapes_and_modalities(self, real_ld, reloaded):
        assert reloaded.n_obs == real_ld.n_obs
        assert reloaded.mod["gene"].n_vars == real_ld.mod["gene"].n_vars
        assert reloaded.mod["transcript"].n_vars == real_ld.mod["transcript"].n_vars
        assert "junction" not in reloaded.mod

    def test_preserves_data(self, real_ld, reloaded):
        for mod in ("gene", "transcript"):
            np.testing.assert_array_equal(
                real_ld.mod[mod].X.toarray(), reloaded.mod[mod].X.toarray()
            )

    def test_preserves_var(self, real_ld, reloaded):
        for mod in ("gene", "transcript"):
            assert list(reloaded.mod[mod].var_names) == list(real_ld.mod[mod].var_names)
        assert (
            reloaded.mod["transcript"].var["gene_id"].tolist()
            == real_ld.mod["transcript"].var["gene_id"].tolist()
        )

    def test_preserves_obs_names(self, real_ld, reloaded):
        for mod in ("gene", "transcript"):
            assert list(reloaded.mod[mod].obs_names) == list(real_ld.mod[mod].obs_names)


@pytest.mark.skipif(
    not MINI_GTF.exists(),
    reason="fixture GTF not built; run tests/data/build_fixture.py",
)
class TestRealCatalogAndEvents:
    @pytest.fixture(scope="class")
    def cat(self):
        return TranscriptCatalog.from_gtf(MINI_GTF)

    @pytest.fixture(scope="class")
    def events(self, cat):
        return cat.detect_events()

    def test_loads_consistent_tables(self, cat):
        assert len(cat.genes) > 0
        assert len(cat.transcripts) > 0
        assert len(cat.junctions) > 0
        assert cat.tx2junctions.shape == (len(cat.transcripts), len(cat.junctions))
        assert any("." in t for t in list(cat.transcripts.index)[:50])

    def test_catalog_contains_fixture_transcripts(self, real_ld, cat):
        missing = set(real_ld.mod["transcript"].var_names) - set(cat.transcripts.index)
        assert not missing, f"{len(missing)} fixture transcripts not in catalog"

    def test_catalog_gene_ids_match_fixture(self, real_ld, cat):
        missing = set(real_ld.mod["transcript"].var["gene_id"].unique()) - set(cat.genes.index)
        assert not missing

    def test_detects_events(self, events):
        assert len(events) > 0
        types = set(events["event_type"])
        assert types <= {"SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL"}
        assert len(types) >= 3

    def test_event_id_format_is_suppa2(self, events):
        for eid in events.index[:30]:
            gene, rest = eid.split(";", 1)
            assert gene.startswith("ENSG")
            assert ":" in rest
            assert eid.endswith((":+", ":-"))

    def test_attach_catalog_to_copy(self, real_ld, cat):
        ld = real_ld.copy()
        ld.catalog = cat
        assert ld.catalog is cat
        cat.get_junctions(ld.mod["transcript"].var_names[0])
        assert real_ld.catalog is None

    def test_h5lr_round_trip_with_real_catalog(self, real_ld, cat, events, tmp_path):
        ld = LongData(
            {"gene": real_ld.mod["gene"].copy(), "transcript": real_ld.mod["transcript"].copy()},
            catalog=cat,
        )
        out = tmp_path / "with_real_catalog.h5lr"
        sclr.write_h5lr(str(out), ld)
        rc = sclr.read_h5lr(str(out)).catalog
        assert rc is not None
        assert list(rc.transcripts.index) == list(cat.transcripts.index)
        assert list(rc.junctions.index) == list(cat.junctions.index)
        assert len(rc.genes) == len(cat.genes)
        assert len(rc.exons) == len(cat.exons)
        assert len(rc.events) == len(events)
        assert (rc.tx2junctions != cat.tx2junctions).nnz == 0
        eid = events.index[0]
        assert rc.events.loc[eid, "inclusion_junctions"] == events.loc[eid, "inclusion_junctions"]
