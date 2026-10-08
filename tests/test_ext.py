"""Tests for ``sclr.ext.export_ucsc`` and ``sclr.ext.scisox_bridge``."""

from __future__ import annotations

import pandas as pd
import pytest

from sclr import ext
from tests._fixtures.bam import write_bam
from tests._fixtures.builders import make_catalog, make_ldata


def _ld():
    """Three cells; G1 and G2 with two isoforms each."""
    return make_ldata(3, {"G1": 2, "G2": 2}, seed=0)


class TestExportUcsc:
    def test_bedgraph_and_bed12(self, tmp_path):
        pytest.importorskip("pysam")
        bam_path = write_bam(tmp_path / "tiny.bam", [
            {"name": "r0", "ref_start_0based": 100, "cigar": "100M", "cb": "BC", "ub": "UMI1"},
        ])
        ld = _ld()
        ld.catalog = make_catalog({
            "G1_0": [(100, 200), (500, 600), (900, 1000)],
            "G1_1": [(100, 200), (900, 1000)],
        })
        ld.obs["raw_barcode"] = ["BC", "c2", "c3"]
        ld.add_bam(str(bam_path), sample_name="S1")

        outputs = ext.export_ucsc(
            ld, tmp_path / "ucsc_out", formats=("bedgraph", "bed"), normalize="raw",
        )
        paths = outputs["all"]
        assert any(p.suffix == ".bed" for p in paths)
        bg_path = next(p for p in paths if p.suffix == ".bedgraph")
        assert bg_path.stat().st_size > 0

    def test_a_molecule_counts_once_per_bin(self, tmp_path):
        pytest.importorskip("pysam")
        # a 20-bp and a 10-bp block around a 10-bp intron: both fall in the bin [100, 150)
        bam_path = write_bam(tmp_path / "spliced.bam", [
            {"name": "r0", "ref_start_0based": 105, "cigar": "20M10N10M", "cb": "BC", "ub": "UMI1"},
        ])
        ld = _ld()
        ld.catalog = make_catalog({"G1_0": [(100, 200)], "G1_1": [(100, 200)]})
        ld.obs["raw_barcode"] = ["BC", "c2", "c3"]
        ld.add_bam(str(bam_path), sample_name="S1")
        paths = ext.export_ucsc(ld, tmp_path / "out", formats=("bedgraph",), normalize="raw", bin_size=50)["all"]
        bg = pd.read_csv(paths[0], sep="\t", header=None, names=["chrom", "start", "end", "value"])
        assert bg["value"].tolist() == [1.0]


class TestScisoxBridge:
    def test_writes_all_files(self, tmp_path):
        ld = _ld()
        ld.mod["gene"].obs["cluster"] = ["A", "A", "B"]
        paths = ext.scisox_bridge(ld, tmp_path)
        for key in ("counts", "metadata", "transcripts", "loader"):
            assert paths[key].exists()
        counts = pd.read_csv(paths["counts"], sep="\t", index_col=0, compression="gzip")
        assert counts.shape == (4, 3)  # transcripts x cells

    def test_missing_modality_raises(self, tmp_path):
        with pytest.raises(ValueError, match="event"):
            ext.scisox_bridge(_ld(), tmp_path, modality="event")
