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
def real_cat() -> TranscriptCatalog:
    if not MINI_GTF.exists():
        pytest.skip("fixture GTF not built; run tests/data/build_fixture.py")
    return TranscriptCatalog.from_gtf(MINI_GTF)


def test_real_h5lr_schema_and_counts(real_ld):
    assert isinstance(real_ld, LongData)
    assert "transcript" in real_ld.mod
    assert "junction" not in real_ld.mod
    assert "event" not in real_ld.mod
    assert real_ld.catalog is None
    assert real_ld.n_obs == 50
    assert real_ld.mod["gene"].n_vars == 5000
    assert real_ld.mod["transcript"].n_vars == 1000
    assert list(real_ld.mod["gene"].obs_names) == list(real_ld.mod["transcript"].obs_names)
    gene_ids = real_ld.mod["transcript"].var["gene_id"]
    assert gene_ids.notna().all()
    assert (gene_ids != "").all()
    assert any("." in tx for tx in real_ld.mod["transcript"].var_names[:50])
    assert all(g.startswith("ENSG") for g in real_ld.mod["gene"].var_names[:20])
    assert issparse(real_ld.mod["gene"].X)
    assert (np.asarray(real_ld.mod["transcript"].X.sum(axis=0)).ravel() > 0).all()


def test_real_h5lr_round_trip(real_ld, tmp_path):
    out = tmp_path / "roundtrip.h5lr"
    sclr.write_h5lr(str(out), real_ld)
    reloaded = sclr.read_h5lr(str(out))
    assert reloaded.n_obs == real_ld.n_obs
    assert "junction" not in reloaded.mod
    for mod in ("gene", "transcript"):
        assert reloaded.mod[mod].n_vars == real_ld.mod[mod].n_vars
        np.testing.assert_array_equal(
            real_ld.mod[mod].X.toarray(), reloaded.mod[mod].X.toarray(),
        )
        assert list(reloaded.mod[mod].var_names) == list(real_ld.mod[mod].var_names)
        assert list(reloaded.mod[mod].obs_names) == list(real_ld.mod[mod].obs_names)
    assert (
        reloaded.mod["transcript"].var["gene_id"].tolist()
        == real_ld.mod["transcript"].var["gene_id"].tolist()
    )


def test_real_catalog_events_and_round_trip(real_ld, real_cat, tmp_path):
    assert len(real_cat.genes) > 0
    assert len(real_cat.transcripts) > 0
    assert len(real_cat.junctions) > 0
    assert real_cat.tx2junctions.shape == (len(real_cat.transcripts), len(real_cat.junctions))
    assert any("." in t for t in list(real_cat.transcripts.index)[:50])
    assert not (set(real_ld.mod["transcript"].var_names) - set(real_cat.transcripts.index))
    assert not (set(real_ld.mod["transcript"].var["gene_id"].unique()) - set(real_cat.genes.index))

    events = real_cat.detect_events()
    assert len(events) > 0
    types = set(events["event_type"])
    assert types <= {"SE", "A5SS", "A3SS", "RI", "MX", "AF", "AL"}
    assert len(types) >= 3
    for eid in events.index[:30]:
        gene, rest = eid.split(";", 1)
        assert gene.startswith("ENSG")
        assert ":" in rest
        assert eid.endswith((":+", ":-"))

    ld = LongData(
        {"gene": real_ld.mod["gene"].copy(), "transcript": real_ld.mod["transcript"].copy()},
        catalog=real_cat,
    )
    assert real_ld.catalog is None
    real_cat.get_junctions(ld.mod["transcript"].var_names[0])

    out = tmp_path / "with_real_catalog.h5lr"
    sclr.write_h5lr(str(out), ld)
    rc = sclr.read_h5lr(str(out)).catalog
    assert rc is not None
    assert list(rc.transcripts.index) == list(real_cat.transcripts.index)
    assert list(rc.junctions.index) == list(real_cat.junctions.index)
    assert len(rc.genes) == len(real_cat.genes)
    assert len(rc.exons) == len(real_cat.exons)
    assert len(rc.events) == len(events)
    assert (rc.tx2junctions != real_cat.tx2junctions).nnz == 0
    eid = events.index[0]
    assert rc.events.loc[eid, "inclusion_junctions"] == events.loc[eid, "inclusion_junctions"]
