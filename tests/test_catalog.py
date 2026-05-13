"""Tests for ``TranscriptCatalog`` construction, validation, and queries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sclr import TranscriptCatalog
from sclr._exceptions import ValidationError


# ---------------------------------------------------------------------------
# Construction & validation
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_minimal_constructs(self, minimal_catalog):
        cat = minimal_catalog
        assert len(cat.genes) > 0
        assert len(cat.transcripts) > 0
        assert len(cat.exons) > 0
        assert len(cat.junctions) > 0
        assert cat.events is None

    def test_repr_shape_summary(self, minimal_catalog):
        s = repr(minimal_catalog)
        assert "TranscriptCatalog" in s
        assert f"{len(minimal_catalog.transcripts)} transcripts" in s

    def test_tx2junctions_wrong_shape_raises(self, minimal_catalog):
        bad = sp.csr_matrix((3, 5), dtype=bool)
        with pytest.raises(ValidationError, match="tx2junctions shape"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=minimal_catalog.transcripts,
                exons=minimal_catalog.exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=bad,
            )

    def test_non_sparse_mapping_raises(self, minimal_catalog):
        bad = np.zeros((len(minimal_catalog.transcripts), len(minimal_catalog.junctions)))
        with pytest.raises(ValidationError, match="scipy.sparse"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=minimal_catalog.transcripts,
                exons=minimal_catalog.exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=bad,
            )

    def test_missing_gene_id_column_raises(self, minimal_catalog):
        txs = minimal_catalog.transcripts.drop(columns=["gene_id"])
        with pytest.raises(ValidationError, match="gene_id"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=txs,
                exons=minimal_catalog.exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=minimal_catalog.tx2junctions,
            )

    def test_dangling_gene_id_raises(self, minimal_catalog):
        txs = minimal_catalog.transcripts.copy()
        txs.iloc[0, txs.columns.get_loc("gene_id")] = "ENSG_NOT_IN_TABLE"
        with pytest.raises(ValidationError, match="not present in"):
            TranscriptCatalog(
                genes=minimal_catalog.genes,
                transcripts=txs,
                exons=minimal_catalog.exons,
                junctions=minimal_catalog.junctions,
                tx2junctions=minimal_catalog.tx2junctions,
            )


# ---------------------------------------------------------------------------
# Query API
# ---------------------------------------------------------------------------


class TestQueries:
    def test_get_exons_known(self, minimal_catalog):
        tx_id = minimal_catalog.transcripts.index[0]
        out = minimal_catalog.get_exons(tx_id)
        assert (out["tx_id"] == tx_id).all()

    def test_get_exons_unknown_raises(self, minimal_catalog):
        with pytest.raises(KeyError):
            minimal_catalog.get_exons("ENST_NOT_REAL")

    def test_get_junctions_returns_list_of_str(self, minimal_catalog):
        tx_id = minimal_catalog.transcripts.index[0]
        out = minimal_catalog.get_junctions(tx_id)
        assert isinstance(out, list)
        for j in out:
            assert isinstance(j, str)
            assert j in minimal_catalog.junctions.index

    def test_txs_containing_round_trip(self, minimal_catalog):
        tx_id = minimal_catalog.transcripts.index[0]
        for j in minimal_catalog.get_junctions(tx_id):
            assert tx_id in minimal_catalog.txs_containing(j)

    def test_get_cds_no_table_returns_empty(self, minimal_catalog):
        out = minimal_catalog.get_cds(minimal_catalog.transcripts.index[0])
        assert len(out) == 0


# ---------------------------------------------------------------------------
# h5 round-trip
# ---------------------------------------------------------------------------


def _assert_catalog_equal(a: TranscriptCatalog, b: TranscriptCatalog) -> None:
    """Compare two catalogs cell-by-cell (column dtypes are normalized on read,
    so we compare values via DataFrame.equals where possible and elementwise
    for list-of-str columns)."""
    pd.testing.assert_frame_equal(a.genes, b.genes, check_dtype=False)
    pd.testing.assert_frame_equal(a.transcripts, b.transcripts, check_dtype=False)
    pd.testing.assert_frame_equal(a.exons, b.exons, check_dtype=False)
    pd.testing.assert_frame_equal(a.junctions, b.junctions, check_dtype=False)
    if a.cds is None:
        assert b.cds is None
    else:
        pd.testing.assert_frame_equal(a.cds, b.cds, check_dtype=False)
    if a.utr is None:
        assert b.utr is None
    else:
        pd.testing.assert_frame_equal(a.utr, b.utr, check_dtype=False)
    if a.events is None:
        assert b.events is None
    else:
        # list-of-str cols need elementwise comparison; DataFrame.equals
        # handles that fine because both sides have object dtype with list values.
        assert a.events.equals(b.events), (
            f"events tables differ\n{a.events}\n---\n{b.events}"
        )
    # sparse matrix equality: shape + same nonzero pattern + same data
    assert a.tx2junctions.shape == b.tx2junctions.shape
    assert (a.tx2junctions != b.tx2junctions).nnz == 0


class TestH5RoundTrip:
    def test_minimal_catalog_round_trip(self, minimal_catalog, tmp_path):
        import h5py

        path = tmp_path / "catalog.h5"
        with h5py.File(path, "w") as f:
            minimal_catalog.to_h5(f.create_group("catalog"))
        with h5py.File(path, "r") as f:
            recovered = TranscriptCatalog.from_h5(f["catalog"])
        _assert_catalog_equal(minimal_catalog, recovered)

    def test_catalog_with_events_round_trip(self, tmp_path):
        """Build a catalog from a small GTF that produces events with
        list-of-str inclusion/exclusion junction columns, then round-trip."""
        import h5py

        gtf = tmp_path / "se.gtf"
        gtf.write_text(
            "chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id \"G\"; transcript_id \"A\";\n"
            "chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id \"G\"; transcript_id \"A\";\n"
            "chr1\tt\texon\t400\t500\t.\t+\t.\tgene_id \"G\"; transcript_id \"A\";\n"
            "chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id \"G\"; transcript_id \"A\";\n"
            "chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id \"G\"; transcript_id \"B\";\n"
            "chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id \"G\"; transcript_id \"B\";\n"
            "chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id \"G\"; transcript_id \"B\";\n"
        )
        cat = TranscriptCatalog.from_gtf(gtf)
        cat.detect_events()
        assert cat.events is not None and len(cat.events) >= 1
        # round-trip
        path = tmp_path / "cat.h5"
        with h5py.File(path, "w") as f:
            cat.to_h5(f.create_group("catalog"))
        with h5py.File(path, "r") as f:
            recovered = TranscriptCatalog.from_h5(f["catalog"])
        _assert_catalog_equal(cat, recovered)
        # specifically verify list-of-str columns survive
        eid = cat.events.index[0]
        assert (
            recovered.events.loc[eid, "inclusion_junctions"]
            == cat.events.loc[eid, "inclusion_junctions"]
        )

    def test_empty_events_round_trip(self, tmp_path):
        """A catalog whose detect_events returns no events (single-tx gene)
        should still round-trip with an empty events DataFrame."""
        import h5py

        gtf = tmp_path / "single.gtf"
        gtf.write_text(
            "chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id \"G\"; transcript_id \"A\";\n"
            "chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id \"G\"; transcript_id \"A\";\n"
            "chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id \"G\"; transcript_id \"A\";\n"
        )
        cat = TranscriptCatalog.from_gtf(gtf)
        cat.detect_events()
        assert cat.events is not None and len(cat.events) == 0

        path = tmp_path / "empty_events.h5"
        with h5py.File(path, "w") as f:
            cat.to_h5(f.create_group("catalog"))
        with h5py.File(path, "r") as f:
            recovered = TranscriptCatalog.from_h5(f["catalog"])
        assert recovered.events is not None
        assert len(recovered.events) == 0

    def test_round_trip_preserves_optional_tables(self, minimal_catalog, tmp_path):
        """cds/utr present-or-absent should round-trip correctly."""
        import h5py
        import scipy.sparse as sp

        # add tiny cds + utr tables
        cds = pd.DataFrame({
            "tx_id": [minimal_catalog.transcripts.index[0]],
            "chrom": ["chr1"],
            "start": [1200],
            "end": [1500],
            "strand": ["+"],
            "frame": ["0"],
        })
        utr = pd.DataFrame({
            "tx_id": [minimal_catalog.transcripts.index[0]],
            "side": ["5p"],
            "chrom": ["chr1"],
            "start": [1000],
            "end": [1199],
        })
        cat_with_opt = TranscriptCatalog(
            genes=minimal_catalog.genes,
            transcripts=minimal_catalog.transcripts,
            exons=minimal_catalog.exons,
            junctions=minimal_catalog.junctions,
            tx2junctions=minimal_catalog.tx2junctions,
            cds=cds,
            utr=utr,
        )
        path = tmp_path / "opt.h5"
        with h5py.File(path, "w") as f:
            cat_with_opt.to_h5(f.create_group("catalog"))
        with h5py.File(path, "r") as f:
            recovered = TranscriptCatalog.from_h5(f["catalog"])
        _assert_catalog_equal(cat_with_opt, recovered)
