"""Tests for ``sclr.ext`` (``export_ucsc``, ``scisox_bridge``, and ``hsic_test``)."""

from __future__ import annotations

import gzip
import sys
import types

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr import ext
from tests._fixtures.bam import write_bam
from tests._fixtures.builders import make_catalog, make_ldata


def _ld():
    """Three cells; G1 and G2 with two isoforms each."""
    return make_ldata(3, {"G1": 2, "G2": 2}, seed=0)


class TestExportUcsc:
    def test_bedgraph_and_shared_bed12_coding_vs_noncoding_and_sorted(self, tmp_path):
        pytest.importorskip("pysam")
        bam_path = write_bam(tmp_path / "tiny.bam", [
            {"name": "r0", "ref_start_0based": 100, "cigar": "100M", "cb": "BC1", "ub": "UMI1"},
            {"name": "r1", "ref_start_0based": 100, "cigar": "100M", "cb": "BC2", "ub": "UMI2"},
        ])
        gtf = tmp_path / "cat.gtf"
        gtf.write_text(
            # Unsorted order on purpose (chr2 before chr1) + coding vs non-coding + unstranded
            'chr2\tT\tgene\t101\t300\t.\t.\t.\tgene_id "G_NC"; gene_name "LNC1";\n'
            'chr2\tT\ttranscript\t101\t300\t.\t.\t.\tgene_id "G_NC"; transcript_id "T_NC";\n'
            'chr2\tT\texon\t101\t300\t.\t.\t.\tgene_id "G_NC"; transcript_id "T_NC"; exon_number "1";\n'
            'chr1\tT\tgene\t101\t1000\t.\t+\t.\tgene_id "G_COD"; gene_name "COD1";\n'
            'chr1\tT\ttranscript\t101\t1000\t.\t+\t.\tgene_id "G_COD"; transcript_id "T_COD";\n'
            'chr1\tT\texon\t101\t200\t.\t+\t.\tgene_id "G_COD"; transcript_id "T_COD"; exon_number "1";\n'
            'chr1\tT\tCDS\t151\t200\t.\t+\t0\tgene_id "G_COD"; transcript_id "T_COD";\n'
            'chr1\tT\texon\t501\t600\t.\t+\t.\tgene_id "G_COD"; transcript_id "T_COD"; exon_number "2";\n'
            'chr1\tT\tCDS\t501\t550\t.\t+\t0\tgene_id "G_COD"; transcript_id "T_COD";\n'
        )
        ld = _ld()
        ld.catalog = TranscriptCatalog.from_gtf(gtf)
        ld.obs["raw_barcode"] = ["BC1", "BC2", "BC3"]
        ld.mod["gene"].obs["ct"] = ["T/NK", "B cell", None]
        ld.add_bam(str(bam_path), sample_name="S1")

        out_dir = tmp_path / "ucsc_out"
        outputs = ext.export_ucsc(
            ld, out_dir, groupby="ct", formats=("bedgraph", "bed"), normalize="raw",
        )
        # NaN cell dropped (no "nan" track); unsafe labels sanitized; single shared transcripts.bed.
        assert set(outputs.keys()) == {"T/NK", "B cell", "transcripts"}
        assert outputs["T/NK"][0].name == "T_NK.coverage.bedgraph"
        assert outputs["B cell"][0].name == "B_cell.coverage.bedgraph"
        bed_path = outputs["transcripts"][0]
        assert bed_path.name == "transcripts.bed"

        rows = [line.split("\t") for line in bed_path.read_text().splitlines()]
        assert [r[0] for r in rows] == ["chr1", "chr2"]  # sorted by (chrom, start, end)
        # Coding transcript: thickStart=150, thickEnd=550 (0-based half-open), no trailing commas
        assert (rows[0][1], rows[0][2], rows[0][3], rows[0][5]) == ("100", "600", "T_COD", "+")
        assert (rows[0][6], rows[0][7]) == ("150", "550")
        assert (rows[0][10], rows[0][11]) == ("100,100", "0,400")
        # Non-coding transcript: thickStart == thickEnd == chromStart, strand == "."
        assert (rows[1][1], rows[1][2], rows[1][3], rows[1][5]) == ("100", "300", "T_NC", ".")
        assert (rows[1][6], rows[1][7]) == ("100", "100")

    def test_molecule_cpm_invariant_to_bin_size_and_read_length(self, tmp_path):
        pytest.importorskip("pysam")
        # 2 distinct molecules: 1 short 20-bp read in [100, 120) and 1 long 120-bp read in [200, 320)
        bam_path = write_bam(tmp_path / "len.bam", [
            {"name": "r0", "ref_start_0based": 100, "cigar": "20M", "cb": "BC1", "ub": "U1"},
            {"name": "r1", "ref_start_0based": 200, "cigar": "120M", "cb": "BC1", "ub": "U2"},
        ])
        ld = _ld()
        ld.obs["raw_barcode"] = ["BC1", "BC2", "BC3"]
        ld.add_bam(str(bam_path), sample_name="S1")

        for bsz in (25, 50):
            bg_path = ext.export_ucsc(
                ld, tmp_path / f"cpm_{bsz}", formats=("bedgraph",), normalize="cpm", bin_size=bsz,
            )["all"][0]
            bg = pd.read_csv(bg_path, sep="\t", header=None, names=["chrom", "start", "end", "value"])
            # Each bin hit by 1 of 2 molecules must be exactly 500,000 CPM regardless of bin_size.
            assert bg["value"].tolist() == pytest.approx([500_000.0] * len(bg))

    def test_last_bin_clamped_and_per_chrom_umi_and_once_per_bin(self, tmp_path):
        pytest.importorskip("pysam")
        # ref_len = 225 (not divisible by 50): read covering 205..225 must clamp to [200, 225).
        # Also test spliced read in one bin + same (BC, UMI) on two different chroms.
        bam_path = write_bam(
            tmp_path / "edge.bam",
            [
                {"name": "r0", "reference_id": 0, "ref_start_0based": 105, "cigar": "20M10N10M", "cb": "BC", "ub": "U1"},
                {"name": "r1", "reference_id": 0, "ref_start_0based": 205, "cigar": "20M", "cb": "BC", "ub": "U2"},
                {"name": "r2", "reference_id": 1, "ref_start_0based": 10, "cigar": "20M", "cb": "BC", "ub": "U1"},
            ],
            refs={"chr1": 225, "chr2": 200},
        )
        ld = _ld()
        ld.obs["raw_barcode"] = ["BC", "c2", "c3"]
        ld.add_bam(str(bam_path), sample_name="S1")
        bg_path = ext.export_ucsc(
            ld, tmp_path / "out", formats=("bedgraph",), normalize="raw", bin_size=50,
        )["all"][0]
        bg = pd.read_csv(bg_path, sep="\t", header=None, names=["chrom", "start", "end", "value"])
        assert list(bg.itertuples(index=False, name=None)) == [
            ("chr1", 100, 150, 1.0),
            ("chr1", 200, 225, 1.0),
            ("chr2", 0, 50, 1.0),
        ]

    def test_bigwig_writer_strict_header_order_and_clamping(self, tmp_path, monkeypatch):
        pytest.importorskip("pysam")
        bam_path = write_bam(
            tmp_path / "bw.bam",
            [
                {"name": "r0", "reference_id": 0, "ref_start_0based": 205, "cigar": "20M", "cb": "BC", "ub": "U1"},
                {"name": "r1", "reference_id": 1, "ref_start_0based": 10, "cigar": "20M", "cb": "BC", "ub": "U2"},
            ],
            refs={"chr1": 225, "chr2": 200},
        )
        ld = _ld()
        ld.obs["raw_barcode"] = ["BC", "c2", "c3"]
        ld.add_bam(str(bam_path), sample_name="S1")

        # Fake pyBigWig enforcing pyBigWig.c invariants: header order, float values, end <= chrom_len.
        recorded: dict[str, list] = {"header": [], "entries": []}

        class _FakeBW:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def addHeader(self, cl):
                recorded["header"] = list(cl)
                self._order = {c: (i, n) for i, (c, n) in enumerate(cl)}
                self._last_tid = -1

            def addEntries(self, chroms, starts, *, ends, values):
                assert len(chroms) > 0
                assert all(isinstance(v, float) for v in values)
                for c, s, e in zip(chroms, starts, ends, strict=True):
                    tid, clen = self._order[c]
                    assert tid >= self._last_tid
                    assert 0 <= s < e <= clen
                    self._last_tid = tid
                recorded["entries"].append((chroms, starts, ends, values))

        fake_mod = types.SimpleNamespace(open=lambda _p, _m: _FakeBW())
        monkeypatch.setitem(sys.modules, "pyBigWig", fake_mod)

        # Pass chromsizes in REVERSED order vs BAM header (chr2 before chr1) and shorter chr1!
        out = ext.export_ucsc(
            ld,
            tmp_path / "bw_out",
            formats=("bigwig",),
            normalize="raw",
            bin_size=50,
            chromsizes={"chr2": 200, "chr1": 215},
        )
        assert out["all"][0].suffix == ".bw"
        assert recorded["header"] == [("chr2", 200), ("chr1", 215)]
        assert [e[0][0] for e in recorded["entries"]] == ["chr2", "chr1"]
        assert recorded["entries"][1][2] == [215]  # clamped to chromsizes["chr1"]

    def test_fail_fast_validation_before_mkdir(self, tmp_path):
        ld = _ld()
        ld.catalog = make_catalog({"G1_0": [(100, 200)]})
        out = tmp_path / "should_not_exist"
        with pytest.raises(ValueError, match="bare string"):
            ext.export_ucsc(ld, out, formats="bed")
        with pytest.raises(ValueError, match="non-empty"):
            ext.export_ucsc(ld, out, formats=())
        with pytest.raises(ValueError, match="unknown formats"):
            ext.export_ucsc(ld, out, formats=("bigbed",))
        with pytest.raises(ValueError, match="bin_size"):
            ext.export_ucsc(ld, out, formats=("bed",), bin_size=0)
        with pytest.raises(ValueError, match="chromsizes"):
            ext.export_ucsc(ld, out, formats=("bed",), chromsizes={})
        assert not out.exists()

        # Filename stem collision ("T/NK" vs "T_NK") raises before mkdir.
        pytest.importorskip("pysam")
        ld.mod["gene"].obs["ct"] = ["T/NK", "T_NK", "B"]
        with pytest.raises(ValueError, match="same filename stem"):
            ext.export_ucsc(ld, out, groupby="ct", formats=("bedgraph",))
        assert not out.exists()


class TestScisoxBridge:
    def test_sparse_bundle_required_columns_and_scisox_loader(self, tmp_path):
        ld = _ld()
        ld.mod["gene"].obs["cluster"] = ["Neuron", "Neuron", "Glia"]
        # Empty gene_name must coalesce to gene_id so ScIsoX doesn't crash on [[""]].
        ld.mod["gene"].var["gene_name"] = pd.Categorical([None, "Actb"])

        paths = ext.scisox_bridge(ld, tmp_path, prefix="demo", groupby="cluster")
        expected_keys = ("gene_counts", "genes", "transcript_counts", "transcript_info", "cell_info", "loader")
        for key in expected_keys:
            assert paths[key].exists()

        with gzip.open(paths["gene_counts"], "rb") as fh:
            g_mtx = scipy.io.mmread(fh)
        with gzip.open(paths["transcript_counts"], "rb") as fh:
            t_mtx = scipy.io.mmread(fh)
        assert g_mtx.shape == (2, 3)  # genes x cells
        assert t_mtx.shape == (4, 3)  # transcripts x cells

        tx_info = pd.read_csv(paths["transcript_info"], sep="\t", compression="gzip")
        assert list(tx_info.columns[:4]) == ["transcript_id", "transcript_name", "gene_id", "gene_name"]
        assert (tx_info["gene_name"].astype(str) != "").all()
        assert (tx_info["transcript_name"].astype(str) != "").all()
        assert tx_info.loc[tx_info["gene_id"] == "G1", "gene_name"].tolist() == ["G1", "G1"]
        assert tx_info.loc[tx_info["gene_id"] == "G2", "gene_name"].tolist() == ["Actb", "Actb"]

        cell_info = pd.read_csv(paths["cell_info"], sep="\t", compression="gzip")
        assert cell_info.columns[0] == "cell_id"
        assert list(cell_info["cell_id"]) == list(ld.mod["gene"].obs_names)
        assert list(cell_info["cell_type"]) == ["Neuron", "Neuron", "Glia"]

        loader = paths["loader"].read_text(encoding="utf-8")
        assert "Seurat" not in loader
        assert "calculate_complexity(" not in loader
        assert "ScIsoX::create_scht(" in loader
        assert "ScIsoX::calculate_isoform_complexity_metrics(" in loader
        assert 'methods::as(' in loader
        assert '"CsparseMatrix"' in loader
        assert "require_cell_type = TRUE" in loader

    def test_rejects_log1p_without_counts_layer_and_reorders_cells(self, tmp_path):
        ld = _ld()
        ld.mod["gene"].layers["counts"] = ld.mod["gene"].X.copy()
        ld.mod["transcript"].layers["counts"] = ld.mod["transcript"].X.copy()
        ld.mod["gene"].X = sp.csr_matrix(np.log1p(ld.mod["gene"].X.toarray()))
        ld.mod["transcript"].X = sp.csr_matrix(np.log1p(ld.mod["transcript"].X.toarray()))

        bad_out = tmp_path / "should_not_exist"
        with pytest.raises(ValueError, match="non-integer"):
            ext.scisox_bridge(ld, bad_out)
        assert not bad_out.exists()

        # Reorder transcript cells relative to gene cells and export raw counts via counts_layer.
        ld.mod["transcript"] = ld.mod["transcript"][::-1, :].copy()
        paths = ext.scisox_bridge(ld, tmp_path / "ok", counts_layer="counts")
        with gzip.open(paths["transcript_counts"], "rb") as fh:
            t_mtx = scipy.io.mmread(fh).toarray().T
        expected = ld.mod["transcript"][ld.mod["gene"].obs_names].layers["counts"].toarray()
        np.testing.assert_array_equal(t_mtx, expected)

    def test_missing_transcript_modality_fails_before_mkdir(self, tmp_path):
        g = AnnData(
            X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
            obs=pd.DataFrame(index=["c0", "c1"]),
            var=pd.DataFrame(index=["G1", "G2"]),
        )
        ld = LongData({"gene": g})
        out = tmp_path / "no_dir"
        with pytest.raises(ValueError, match="transcript"):
            ext.scisox_bridge(ld, out)
        assert not out.exists()


class TestSplisosmWrapper:
    def test_validation_and_missing_package_error(self, monkeypatch):
        ad = AnnData(
            X=sp.csr_matrix(np.ones((6, 2), dtype=np.float32)),
            obs=pd.DataFrame(index=[f"c{i}" for i in range(6)]),
            var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["T1", "T2"]),
            obsm={"spatial": np.arange(12, dtype=np.float64).reshape(6, 2)},
        )
        with pytest.raises(ValueError, match="method="):
            ext.hsic_test(ad, method="bad")
        with pytest.raises(ValueError, match="rho="):
            ext.hsic_test(ad, rho=1.0)
        with pytest.raises(ValueError, match="n_jobs="):
            ext.hsic_test(ad, n_jobs=0)

        monkeypatch.setitem(sys.modules, "splisosm", None)
        with pytest.raises(ImportError, match="splisosm"):
            ext.hsic_test(ad, method="hsic-ir")

    def test_real_splisosm_non_mutating_sparse_kernels(self):
        pytest.importorskip("splisosm")
        n_side = 10
        xs, ys = np.meshgrid(np.arange(n_side, dtype=float), np.arange(n_side, dtype=float))
        coords = np.column_stack([xs.ravel(), ys.ravel()])
        n = coords.shape[0]
        top = coords[:, 1] >= (n_side / 2)
        mat = np.zeros((n, 4), dtype=np.float32)
        mat[top, 0] = 10
        mat[top, 1] = 1
        mat[~top, 0] = 1
        mat[~top, 1] = 10
        mat[:, 2] = 5
        mat[:, 3] = 5
        ad = AnnData(
            X=sp.csr_matrix(mat),
            obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
            var=pd.DataFrame({"gene_id": ["G_SV", "G_SV", "G_FLAT", "G_FLAT"]}, index=["T1", "T2", "T3", "T4"]),
            obsm={"spatial": coords},
        )
        res_ir = ext.hsic_test(ad, method="hsic-ir", k_neighbors=4, n_jobs=1)
        assert list(res_ir.columns) == ["gene", "statistic", "pvalue", "pvalue_adj"]
        assert "counts" not in ad.layers  # caller AnnData untouched
        assert res_ir.set_index("gene").loc["G_SV", "pvalue"] < 1e-5
        res_gc = ext.hsic_test(ad, method="hsic-gc", k_neighbors=4, n_jobs=1)
        assert res_gc.set_index("gene").loc["G_SV", "pvalue"] == pytest.approx(1.0)
