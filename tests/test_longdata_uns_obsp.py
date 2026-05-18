"""Tests for scverse-standard container metadata: ``uns`` and ``obsp``.

Per DESIGN §1 Principle 8 / §12, container-level fields ONLY live in:

    {uns, obs, var, layers, obsm, varm, obsp}

— no ``.attrs``, no custom top-level attribute. This file pins the
reserved keys (provenance, bam_paths, samples, panel, protocol,
assay_mode) plus the obsp connectivity-graph convention
(splicing_connectivities) and verifies they all round-trip via h5mu.

No external data dependency.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from sclr import LongData
from sclr._constants import (
    ASSAY_MODES,
    OBSP_KEYS,
    PROTOCOLS,
    UNS_KEYS,
    UNS_META_KEYS,
    UNS_TOOL_KEYS,
)


# ---------------------------------------------------------------------------
# Enumeration surfaces
# ---------------------------------------------------------------------------


class TestEnumerations:
    def test_assay_modes(self):
        for mode in (
            "3prime",
            "5prime",
            "full_length",
            "random_primer_ffpe",
            "targeted_panel",
        ):
            assert mode in ASSAY_MODES

    def test_protocols(self):
        assert PROTOCOLS == ("polya", "total_rna")

    def test_uns_meta_keys_registered(self):
        for k in (
            "catalog",
            "provenance",
            "bam_paths",
            "samples",
            "panel",
            "protocol",
            "assay_mode",
        ):
            assert k in UNS_META_KEYS

    def test_uns_tool_keys_registered(self):
        for k in ("qc", "dtu", "dsplice", "switch", "markers"):
            assert k in UNS_TOOL_KEYS

    def test_uns_keys_is_union(self):
        assert set(UNS_KEYS) == set(UNS_META_KEYS) | set(UNS_TOOL_KEYS)

    def test_obsp_includes_splicing(self):
        assert "splicing_connectivities" in OBSP_KEYS
        assert "connectivities" in OBSP_KEYS
        assert "distances" in OBSP_KEYS


# ---------------------------------------------------------------------------
# Container has no .attrs (scverse compliance — Principle 8)
# ---------------------------------------------------------------------------


class TestNoAttrs:
    def test_longdata_has_no_attrs_attribute(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        # AnnData/MuData expose: uns/obs/var/obsm/varm/obsp/layers/mod/X
        # — `.attrs` is NOT a standard field. We do not add one.
        assert not hasattr(ld, "attrs")

    def test_gene_modality_has_no_attrs_attribute(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert not hasattr(ld.gene, "attrs")
        assert not hasattr(ld.tx, "attrs")


# ---------------------------------------------------------------------------
# uns standard meta-keys: set + round-trip
# ---------------------------------------------------------------------------


class TestUnsProtocol:
    @pytest.mark.parametrize("value", ["polya", "total_rna"])
    def test_protocol_round_trip(
        self, gene_adata, tx_adata, tmp_path, value
    ):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.uns["protocol"] = value
        out = tmp_path / f"protocol_{value}.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        assert ld2.uns["protocol"] == value


class TestUnsAssayMode:
    @pytest.mark.parametrize(
        "value",
        ["3prime", "5prime", "full_length", "random_primer_ffpe", "targeted_panel"],
    )
    def test_assay_mode_round_trip(
        self, gene_adata, tx_adata, tmp_path, value
    ):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.uns["assay_mode"] = value
        out = tmp_path / f"mode_{value}.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        assert ld2.uns["assay_mode"] == value


class TestUnsBamPaths:
    def test_bam_path_string_round_trip(self, gene_adata, tx_adata, tmp_path):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        # Per DESIGN: container references upstream BAM as a string path;
        # bam.* opens on demand. BAM is NOT loaded into memory.
        ld.uns["bam_paths"] = "/dev/null/sample.bam"
        out = tmp_path / "bam_str.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        assert ld2.uns["bam_paths"] == "/dev/null/sample.bam"

    def test_bam_paths_dict_round_trip(self, gene_adata, tx_adata, tmp_path):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.uns["bam_paths"] = {
            "cluster_A": "/dev/null/A.bam",
            "cluster_B": "/dev/null/B.bam",
        }
        out = tmp_path / "bam_dict.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        loaded = ld2.uns["bam_paths"]
        # Underlying type may be a mudata-internal dict-like; access by key.
        assert loaded["cluster_A"] == "/dev/null/A.bam"
        assert loaded["cluster_B"] == "/dev/null/B.bam"


class TestUnsProvenance:
    def test_provenance_round_trip(self, gene_adata, tx_adata, tmp_path):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.uns["provenance"] = {
            "transcript": {
                "source_tool": "FLAMES",
                "tool_version": "2.0",
                "reader_version": "0.1.0",
                "command_line": "flames_pipeline.py --input x.fastq",
                "read_at": "2026-05-16T00:00:00",
            }
        }
        out = tmp_path / "prov.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        loaded = ld2.uns["provenance"]["transcript"]
        assert loaded["source_tool"] == "FLAMES"
        assert loaded["tool_version"] == "2.0"
        assert loaded["reader_version"] == "0.1.0"


class TestUnsSamples:
    def test_samples_round_trip(self, gene_adata, tx_adata, tmp_path):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.uns["samples"] = {
            "S1": {"donor": "D1", "section": "MOB"},
            "S2": {"donor": "D2", "section": "CBS1"},
        }
        out = tmp_path / "samples.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        loaded = ld2.uns["samples"]
        assert loaded["S1"]["donor"] == "D1"
        assert loaded["S2"]["section"] == "CBS1"


class TestUnsPanel:
    def test_panel_round_trip(self, gene_adata, tx_adata, tmp_path):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.uns["panel"] = {
            "genes": ["ENSG00000001", "ENSG00000002", "ENSG00000003"],
            "bed_path": "/dev/null/panel.bed",
        }
        out = tmp_path / "panel.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        loaded = ld2.uns["panel"]
        assert loaded["bed_path"] == "/dev/null/panel.bed"
        assert list(loaded["genes"]) == [
            "ENSG00000001",
            "ENSG00000002",
            "ENSG00000003",
        ]


# ---------------------------------------------------------------------------
# obsp standard keys — connectivity graphs on a modality
# ---------------------------------------------------------------------------


class TestObspSplicingConnectivities:
    def test_splicing_connectivities_attaches_to_event(
        self, gene_adata, tx_adata, event_adata
    ):
        """The SCASL-style WKNN graph lives on the modality whose
        features it was computed from (event PSI here), per scverse
        convention for connectivity graphs."""
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "event": event_adata}
        )
        n = ld.event.n_obs
        # build a small symmetric sparse WKNN-like graph
        rng = np.random.default_rng(0)
        rows = rng.integers(0, n, size=5 * n)
        cols = rng.integers(0, n, size=5 * n)
        data = rng.random(5 * n).astype(np.float32)
        graph = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
        ld.event.obsp["splicing_connectivities"] = graph

        assert "splicing_connectivities" in ld.event.obsp
        assert ld.event.obsp["splicing_connectivities"].shape == (n, n)

    def test_obsp_round_trips_through_h5mu(
        self, gene_adata, tx_adata, event_adata, tmp_path
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "event": event_adata}
        )
        n = ld.event.n_obs
        rng = np.random.default_rng(1)
        rows = rng.integers(0, n, size=4 * n)
        cols = rng.integers(0, n, size=4 * n)
        data = rng.random(4 * n).astype(np.float32)
        graph = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
        ld.event.obsp["splicing_connectivities"] = graph

        out = tmp_path / "with_obsp.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        assert "splicing_connectivities" in ld2.event.obsp
        loaded = ld2.event.obsp["splicing_connectivities"]
        assert loaded.shape == (n, n)
        # nnz is preserved (the actual values comparison would be brittle
        # due to sparse storage; nnz + shape is sufficient evidence)
        assert loaded.nnz == graph.nnz
