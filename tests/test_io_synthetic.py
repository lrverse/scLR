"""Upstream-faithful tests for pipeline readers and ``sclr.concat``."""

from __future__ import annotations

import gzip
import io as _io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
import zstandard

import sclr


def _make_counts(n_rows: int, n_cols: int, seed: int) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    return sp.csr_matrix(rng.poisson(1.5, size=(n_rows, n_cols)).astype(np.float32))


def _write_mtx_gz(path: Path, mat: sp.csr_matrix) -> None:
    buf = _io.BytesIO()
    scipy.io.mmwrite(buf, mat)
    with gzip.open(path, "wb") as fh:
        fh.write(buf.getvalue())


def _write_mtx_plain(path: Path, mat: sp.csr_matrix) -> None:
    scipy.io.mmwrite(str(path), mat)


def _write_lines_gz(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def _zstd_compress(data: bytes) -> bytes:
    return zstandard.ZstdCompressor().compress(data)


def _write_mini_gtf(path: Path, *, include_duplicate_name: bool = False) -> Path:
    lines = [
        'chr1\tT\tgene\t1\t500\t.\t+\t.\tgene_id "ENSG00000001"; gene_name "MT-ND1";',
        'chr1\tT\ttranscript\t1\t500\t.\t+\t.\tgene_id "ENSG00000001"; transcript_id "ENST00000001";',
        'chr1\tT\texon\t1\t500\t.\t+\t.\tgene_id "ENSG00000001"; transcript_id "ENST00000001"; exon_number "1";',
        'chr1\tT\tgene\t1000\t2000\t.\t+\t.\tgene_id "ENSG00000002"; gene_name "ACTB";',
        'chr1\tT\ttranscript\t1000\t2000\t.\t+\t.\tgene_id "ENSG00000002"; transcript_id "ENST00000002";',
        'chr1\tT\texon\t1000\t2000\t.\t+\t.\tgene_id "ENSG00000002"; transcript_id "ENST00000002"; exon_number "1";',
    ]
    if include_duplicate_name:
        lines.extend([
            'chr2\tT\tgene\t1\t100\t.\t+\t.\tgene_id "ENSG00000003"; gene_name "Y_RNA";',
            'chr2\tT\ttranscript\t1\t100\t.\t+\t.\tgene_id "ENSG00000003"; transcript_id "ENST00000003";',
            'chr2\tT\texon\t1\t100\t.\t+\t.\tgene_id "ENSG00000003"; transcript_id "ENST00000003"; exon_number "1";',
            'chr3\tT\tgene\t1\t100\t.\t+\t.\tgene_id "ENSG00000004"; gene_name "Y_RNA";',
            'chr3\tT\ttranscript\t1\t100\t.\t+\t.\tgene_id "ENSG00000004"; transcript_id "ENST00000004";',
            'chr3\tT\texon\t1\t100\t.\t+\t.\tgene_id "ENSG00000004"; transcript_id "ENST00000004"; exon_number "1";',
        ])
    path.write_text("\n".join(lines) + "\n")
    return path


# ===========================================================================
# IsoQuant (v3.7–v3.10 flat & v3.11–v4.x subdir + strategy + discovered)
# ===========================================================================


def _make_isoquant_v4_dir(
    tmp_path: Path, prefix: str = "S1", strategy: str = "barcode", *, use_mtx: bool = True,
) -> Path:
    root = tmp_path / f"iq_{prefix}_{strategy}"
    d = root / prefix
    d.mkdir(parents=True, exist_ok=True)
    barcodes = ["BC_000", "BC_001", "NA"]
    genes = ["ENSG00000001", "ENSG00000002"]
    txs = ["ENST00000001", "ENST00000002"]
    if use_mtx:
        for kind, feats, seed in (("gene", genes, 1), ("transcript", txs, 2)):
            base = f"{prefix}.{kind}_grouped_{strategy}_counts"
            _write_mtx_plain(d / f"{base}.matrix.mtx", _make_counts(len(feats), len(barcodes), seed))
            _write_lines(d / f"{base}.features.tsv", [f"{f}\t{f}" for f in feats])
            _write_lines(d / f"{base}.barcodes.tsv", barcodes)
            # Upstream stats/usable sidecars must NOT interfere with detection.
            (d / f"{base}.linear.tsv.stats").write_text("__ambiguous\t0\n")
    else:
        for kind, feats in (("gene", genes), ("transcript", txs)):
            base = f"{prefix}.{kind}_grouped_{strategy}_counts"
            rows = ["#feature_id\tgroup_id\tcount"]
            for i, f in enumerate(feats):
                for j, bc in enumerate(barcodes):
                    rows.append(f"{f}\t{bc}\t{float(i + j + 1):.2f}")
            _write_lines(d / f"{base}.linear.tsv", rows)
    return root


def _make_isoquant_linear_dir(tmp_path: Path, label: str = "S1") -> Path:
    d = tmp_path / f"isoquant_{label}"
    d.mkdir()
    for kind in ("gene", "transcript"):
        prefix_id = "G" if kind == "gene" else "T"
        rows = ["feature_id\tgroup_id\tcount"]
        for i in range(3):
            for c in range(5):
                rows.append(f"{prefix_id}{i:03d}\tCB_{c:03d}\t{(i + c) * 2}")
        _write_lines(d / f"{label}.{kind}_grouped_counts.linear.tsv", rows)
    return d


class TestIsoQuant:
    def test_v4_subdir_strategy_mtx_and_linear_preserve_na_group(self, tmp_path):
        root_mtx = _make_isoquant_v4_dir(tmp_path, prefix="RUN1", strategy="barcode", use_mtx=True)
        ld_mtx = sclr.read_isoquant(root_mtx)
        assert ld_mtx.shape == (3, 4)
        assert set(ld_mtx.obs_names) == {"BC_000", "BC_001", "NA"}

        root_lin = _make_isoquant_v4_dir(tmp_path, prefix="RUN2", strategy="barcode_spot", use_mtx=False)
        ld_lin = sclr.read_isoquant(root_lin)
        assert set(ld_lin.obs_names) == {"BC_000", "BC_001", "NA"}
        assert "nan" not in set(ld_lin.obs_names)

    def test_multiple_strategies_disambiguated(self, tmp_path):
        root = _make_isoquant_v4_dir(tmp_path, prefix="S1", strategy="barcode", use_mtx=True)
        d = root / "S1"
        for kind, feats in (("gene", ["G1"]), ("transcript", ["T1"])):
            base = f"S1.{kind}_grouped_barcode_spot_counts"
            _write_lines(d / f"{base}.linear.tsv", ["feature_id\tgroup_id\tcount", f"{feats[0]}\tBC_000\t2.0"])
        with pytest.raises(ValueError, match="multiple IsoQuant"):
            sclr.read_isoquant(root)
        ld = sclr.read_isoquant(root, strategy="barcode_spot")
        assert ld.n_obs == 1

    def test_discovered_models_and_wide_tsv_and_auto_gtf(self, tmp_path):
        d = tmp_path / "iq_disc"
        d.mkdir()
        pd.DataFrame({"BC1": [5, 2], "BC2": [1, 4]}, index=["ENSG00000001", "ENSG00000002"]).to_csv(
            d / "S1.discovered_gene_grouped_barcode_counts.tsv", sep="\t",
        )
        pd.DataFrame({"BC1": [5, 2], "BC2": [1, 4]}, index=["ENST00000001", "ENST00000002"]).to_csv(
            d / "S1.discovered_transcript_grouped_barcode_counts.tsv", sep="\t",
        )
        _write_mini_gtf(d / "S1.extended_annotation.gtf")
        ld = sclr.read_isoquant(d, discovered=True, build_catalog=True)
        assert ld.catalog is not None
        assert list(ld.mod["gene"].var["gene_name"]) == ["MT-ND1", "ACTB"]
        assert list(ld.mod["transcript"].var["gene_id"]) == ["ENSG00000001", "ENSG00000002"]


# ===========================================================================
# wf-single-cell (v2.3 unprefixed, v2.4+ prefixed, Visium HD bin_size, mito QC)
# ===========================================================================


def _make_wf_dir(
    tmp_path: Path,
    *,
    alias: str = "S1",
    prefixed: bool = True,
    bin_size: str | None = None,
    with_mito_sidecar: bool = False,
    with_per_read_summary: bool = False,
) -> tuple[Path, Path]:
    root = tmp_path / f"wf_{alias}_{prefixed}_{bin_size}"
    sdir = root / alias
    sdir.mkdir(parents=True)
    gtf = _write_mini_gtf(tmp_path / f"wf_{alias}_{prefixed}_{bin_size}.gtf", include_duplicate_name=True)

    bcs = ["AAAC-1", "AAAG-1", "AAAT-1"]
    genes = ["MT-ND1", "ACTB", "Y_RNA"]
    txs = ["ENST00000001", "ENST00000002", "ENST00000003"]
    suf = f"_{bin_size}" if bin_size else ""
    pfx = f"{alias}." if prefixed else ""

    for kind, feats, seed in (("gene", genes, 3), ("transcript", txs, 4)):
        mdir = sdir / f"{pfx}{kind}_raw_feature_bc_matrix{suf}"
        mdir.mkdir()
        _write_mtx_gz(mdir / "matrix.mtx.gz", _make_counts(len(feats), len(bcs), seed))
        _write_lines_gz(mdir / "barcodes.tsv.gz", bcs)
        _write_lines_gz(
            mdir / "features.tsv.gz",
            [f"unknown_{i:05d}\t{f}\tGene Expression" for i, f in enumerate(feats)],
        )

    if with_mito_sidecar:
        fname = f"{alias}.gene_expression_mito_per_cell.tsv" if prefixed else "gene_expression.mito-per-cell.tsv"
        _write_lines(sdir / fname, ["CB\tmito_pct", "AAAC\t5.2", "AAAG\t1.1", "AAAT\t0.4"])
    if with_per_read_summary:
        # Multi-GB upstream per-read table keyed by read_id must NEVER be read as a per-cell sidecar.
        _write_lines(sdir / "read_summary.tsv", ["read_id\tcorrected_barcode", "READ_001\tAAAC"])
    return root, gtf


class TestWfSingleCell:
    def test_v24_prefixed_ambiguous_gene_name_and_mito_sidecar(self, tmp_path):
        root, gtf = _make_wf_dir(tmp_path, with_mito_sidecar=True, with_per_read_summary=True)
        ld = sclr.read_wf_single_cell(root, build_catalog=True, gtf=gtf)
        assert list(ld.mod["gene"].var_names) == ["ENSG00000001", "ENSG00000002", "Y_RNA"]
        assert list(ld.mod["gene"].var["gene_name"]) == ["MT-ND1", "ACTB", "Y_RNA"]
        assert list(ld.mod["gene"].var["ambiguous_gene_name"]) == [False, False, True]
        assert list(ld.obs["raw_barcode"]) == ["AAAC", "AAAG", "AAAT"]
        assert ld.mod["gene"].obs.loc["AAAC-1", "upstream_mito_pct"] == pytest.approx(5.2)
        assert "upstream_corrected_barcode" not in ld.mod["gene"].obs.columns

    def test_v23_unprefixed_and_visium_hd_bin_size(self, tmp_path):
        root23, gtf23 = _make_wf_dir(tmp_path, alias="V23", prefixed=False, with_mito_sidecar=True)
        ld23 = sclr.read_wf_single_cell(root23, build_catalog=True, gtf=gtf23)
        assert ld23.n_obs == 3
        assert ld23.mod["gene"].obs.loc["AAAC-1", "upstream_mito_pct"] == pytest.approx(5.2)

        root_hd, gtf_hd = _make_wf_dir(tmp_path, alias="HD", prefixed=True, bin_size="8um")
        ld_hd = sclr.read_wf_single_cell(root_hd, bin_size="8um", build_catalog=True, gtf=gtf_hd)
        assert ld_hd.n_obs == 3

    def test_requires_catalog_early(self, tmp_path):
        root, gtf = _make_wf_dir(tmp_path, alias="NO_CAT")
        with pytest.raises(ValueError, match="needs the annotation"):
            sclr.read_wf_single_cell(root)
        with pytest.raises(ValueError, match="go together"):
            sclr.read_wf_single_cell(root, gtf=gtf)


# ===========================================================================
# Scywalker (.tsv.zst with geneid, .weighed_count.10x col 1, cellinfo)
# ===========================================================================


class TestScywalker:
    def test_tsv_zst_real_columns_comments_hyphen_sample_and_cellinfo(self, tmp_path):
        d = tmp_path / "scywalker_zst"
        d.mkdir()
        tag = "isoquant_sc-sminimap2_splice-PT1-tumor"
        gene_txt = (
            "# genomecomb header comment\n"
            "chromosome\tbegin\tend\tstrand\tgene\tgeneid\tcell\tcount\tnicount\n"
            "chr1\t1\t500\t+\tMT-ND1\tENSG00000001\tBC1\t5\t9\n"
            "chr1\t1000\t2000\t+\tACTB\tENSG00000002\tBC2\t3\t7\n"
        )
        iso_txt = (
            "chromosome\tbegin\tend\tstrand\texonStarts\texonEnds\ttranscript\tgene\tgeneid\tcell\tcounts_weighed\tcounts_unique\n"
            "chr1\t1\t500\t+\t1\t500\tENST00000001\tMT-ND1\tENSG00000001\tBC1\t4.5\t4.0\n"
            "chr1\t1000\t2000\t+\t1000\t2000\tENST00000002\tACTB\tENSG00000002\tBC2\t2.5\t2.0\n"
        )
        cellinfo_txt = "cell\treads\tgenes\nBC1\t100\t2\nBC2\t80\t1\n"
        (d / f"sc_gene_counts_filtered-{tag}.tsv.zst").write_bytes(_zstd_compress(gene_txt.encode()))
        (d / f"sc_isoform_counts_filtered-{tag}.tsv.zst").write_bytes(_zstd_compress(iso_txt.encode()))
        (d / f"sc_cellinfo_filtered-{tag}.tsv.zst").write_bytes(_zstd_compress(cellinfo_txt.encode()))

        ld = sclr.read_scywalker(d)
        assert list(ld.mod["gene"].var_names) == ["ENSG00000001", "ENSG00000002"]
        assert list(ld.mod["gene"].var["gene_name"]) == ["MT-ND1", "ACTB"]
        assert list(ld.mod["transcript"].var["gene_id"]) == ["ENSG00000001", "ENSG00000002"]
        assert ld.mod["gene"].obs.loc["BC1", "upstream_reads"] == 100

        # Explicit non-default count columns read from .tsv.zst even when .10x exists.
        g10x = d / f"sc_gene_counts_filtered-{tag}.10x"
        g10x.mkdir()
        _write_mtx_gz(g10x / "matrix.mtx.gz", sp.csr_matrix([[1, 0], [0, 1]], dtype=np.float32))
        _write_lines_gz(g10x / "barcodes.tsv.gz", ["BC1", "BC2"])
        _write_lines_gz(g10x / "features.tsv.gz", ["ENSG00000001\tMT-ND1\tGene Expression", "ENSG00000002\tACTB\tGene Expression"])

        ld_ni = sclr.read_scywalker(d, sample="PT1-tumor", gene_count_col="nicount", iso_count_col="counts_unique")
        assert ld_ni.mod["gene"].X.toarray()[0, 0] == pytest.approx(9.0)
        assert ld_ni.mod["transcript"].X.toarray()[0, 0] == pytest.approx(4.0)

    def test_weighed_count_10x_reads_transcript_col1(self, tmp_path):
        d = tmp_path / "scywalker_10x"
        d.mkdir()
        tag = "isoquant_sc-sminimap2_splice-S1"
        gdir = d / f"sc_gene_counts_filtered-{tag}.10x"
        idir = d / f"sc_isoform_counts_filtered-{tag}.weighed_count.10x"
        gdir.mkdir()
        idir.mkdir()
        _write_mtx_gz(gdir / "matrix.mtx.gz", sp.csr_matrix([[5, 0], [0, 3]], dtype=np.float32))
        _write_lines_gz(gdir / "barcodes.tsv.gz", ["BC1", "BC2"])
        _write_lines_gz(gdir / "features.tsv.gz", ["ENSG1\tTP53\tGene Expression", "ENSG2\tACTB\tGene Expression"])

        # Upstream Scywalker puts duplicated gene symbol in col 0 and transcript ID in col 1.
        _write_mtx_gz(idir / "matrix.mtx.gz", sp.csr_matrix([[3, 0], [2, 1]], dtype=np.float32))
        _write_lines_gz(idir / "barcodes.tsv.gz", ["BC1", "BC2"])
        _write_lines_gz(idir / "features.tsv.gz", ["TP53\tENST1\tGene Expression", "TP53\tENST2\tGene Expression"])

        ld = sclr.read_scywalker(d)
        assert list(ld.mod["gene"].var_names) == ["ENSG1", "ENSG2"]
        assert list(ld.mod["transcript"].var_names) == ["ENST1", "ENST2"]
        assert list(ld.mod["transcript"].var["gene_name"]) == ["TP53", "TP53"]


# ===========================================================================
# SiCeLoRe v2.0/v2.1 (3-col isomatrix, undef handling, _cellmetrics.txt)
# ===========================================================================


def _make_sicelore_dir(tmp_path: Path, prefix: str = "run1", *, v1_two_col: bool = False) -> Path:
    d = tmp_path / f"sicelore_{prefix}_{v1_two_col}"
    d.mkdir()
    (d / f"{prefix}_genematrix.txt").write_text("geneId\tBC1\tBC2\nMyl6\t5\t2\nActb\t3\t4\n")
    if v1_two_col:
        (d / f"{prefix}_isomatrix.txt").write_text(
            "geneId\ttranscriptId\tBC1\tBC2\n"
            "Myl6\tENSMUST001\t4\t2\n"
            "Myl6\tundef\t1\t0\n"
            "Actb\tENSMUST002\t3\t4\n"
        )
    else:
        (d / f"{prefix}_isomatrix.txt").write_text(
            "geneId\ttranscriptId\tnbExons\tBC1\tBC2\n"
            "Myl6\tENSMUST001\t7\t4\t2\n"
            "Myl6\tundef\t0\t1\t0\n"
            "Actb\tENSMUST002\t6\t3\t4\n"
            "Actb\tundef\t0\t0\t0\n"
        )
    (d / f"{prefix}_juncmatrix.txt").write_text("junctionId\tBC1\tBC2\nMyl6:100-200\t4\t2\n")
    (d / f"{prefix}_cellmetrics.txt").write_text(
        "cellBC\tnbReads\tnbGenes\tnbUmis\tnbIsoformSet\tnbIsoformNotSet\n"
        "BC1\t200\t2\t8\t7\t1\n"
        "BC2\t150\t2\t6\t6\t0\n"
    )
    return d


class TestSicelore:
    def test_v21_three_col_isomatrix_undef_and_cellmetrics(self, tmp_path):
        d = _make_sicelore_dir(tmp_path)
        ld = sclr.read_sicelore(d)
        assert list(ld.mod["transcript"].var_names) == ["ENSMUST001", "ENSMUST002"]
        assert list(ld.mod["transcript"].var["nb_exons"]) == [7, 6]
        assert list(ld.mod["transcript"].var["gene_id"]) == ["Myl6", "Actb"]
        assert list(ld.mod["junction"].var_names) == ["Myl6:100-200"]
        assert ld.mod["gene"].obs.loc["BC1", "upstream_nbReads"] == 200

        ld_keep = sclr.read_sicelore(d, drop_undef=False, load_junctions=False)
        assert "junction" not in ld_keep.mod
        assert list(ld_keep.mod["transcript"].var_names) == ["ENSMUST001", "Myl6:undef", "ENSMUST002", "Actb:undef"]

    def test_v1_two_col_isomatrix_and_missing_junction_raises(self, tmp_path):
        d = _make_sicelore_dir(tmp_path, v1_two_col=True)
        ld = sclr.read_sicelore(d)
        assert "nb_exons" not in ld.mod["transcript"].var.columns
        (d / "run1_juncmatrix.txt").unlink()
        with pytest.raises(FileNotFoundError, match="junction matrix"):
            sclr.read_sicelore(d, load_junctions=True)


# ===========================================================================
# Oarfish & FLAMES (v1 native CSV, v2 BioC 3.22 NaN CSV, v2 underscore MTX)
# ===========================================================================


class TestReadOarfish:
    def test_cells_by_features_and_square_matrix_and_meta_info(self, tmp_path):
        d = tmp_path / "oarfish_out"
        d.mkdir()
        mat = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
        _write_mtx_gz(d / "samp1.count.mtx.gz", sp.csr_matrix(mat))
        _write_lines(d / "samp1.barcodes.txt", ["C1", "C2", "C3"])
        _write_lines(d / "samp1.features.txt", ["T1", "T2", "T3"])
        (d / "samp1.meta_info.json").write_text(json.dumps({"oarfish_version": "0.14.0"}))

        ad = sclr.read_oarfish(d, sample_name="S1")
        assert (ad.n_obs, ad.n_vars) == (3, 3)
        np.testing.assert_array_equal(ad.X.toarray(), mat)
        assert list(ad.obs["raw_barcode"]) == ["C1", "C2", "C3"]
        assert list(ad.obs["sample_name"]) == ["S1", "S1", "S1"]
        assert ad.uns["oarfish_meta_info"]["oarfish_version"] == "0.14.0"

    def test_missing_file_raises(self, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        with pytest.raises(FileNotFoundError, match=r"count\.mtx"):
            sclr.read_oarfish(d)


class TestReadFlames:
    def test_v2_underscore_mtx_and_oarfish_and_catalog_populates_gene_name(self, tmp_path):
        d = tmp_path / "flames_v2"
        d.mkdir()
        _write_mini_gtf(d / "isoform_annotated.gtf")
        _write_mtx_plain(d / "gene_count.mtx", sp.csr_matrix([[5, 1], [0, 3]], dtype=np.int32))
        _write_lines(d / "gene_count_barcodes.tsv", ["BC1", "BC2"])
        _write_lines(d / "gene_count_features.tsv", ["ENSG00000001", "ENSG00000002"])
        # Oarfish is cells x features (2 cells x 2 tx).
        tx_mat = np.array([[4.5, 0.5], [1.0, 2.5]], dtype=np.float32)
        _write_mtx_plain(d / "oarfish.count.mtx", sp.csr_matrix(tx_mat))
        _write_lines(d / "oarfish.barcodes.txt", ["BC1", "BC2"])
        _write_lines(d / "oarfish.features.txt", ["ENST00000001", "ENST00000002"])

        ld = sclr.read_flames(d, build_catalog=True)
        assert ld.catalog is not None
        assert list(ld.mod["gene"].var["gene_name"]) == ["MT-ND1", "ACTB"]
        np.testing.assert_array_equal(ld.mod["transcript"].X.toarray(), tx_mat)
        # Homepage quickstart: pp.compute_qc immediately finds MT-ND1 via gene_name!
        sclr.pp.compute_qc(ld)
        assert ld.mod["gene"].obs.loc["BC1", "pct_mito"] > 0

    def test_bioc322_nan_csv_and_native_transcript_csv_and_flames_v1(self, tmp_path):
        # FLAMESv2 CSV with empty/NaN cells + native transcript_count.csv.gz
        d = tmp_path / "flames_csv"
        d.mkdir()
        (d / "gene_count.csv").write_text(",BC1,BC2\nG1,5,\nG2,,3\n")
        (d / "transcript_count.csv").write_text("transcript_id,gene_id,BC1,BC2\nT1,G1,5,\nT2,G2,,3\n")
        ld = sclr.read_flames(d)
        assert ld.mod["gene"].X.toarray().tolist() == [[5.0, 0.0], [0.0, 3.0]]
        assert list(ld.mod["transcript"].var["gene_id"]) == ["G1", "G2"]

        # FLAMESv1 Python: transcript_count.csv.gz only (no silent gene synthesis)
        d1 = tmp_path / "flames_v1"
        d1.mkdir()
        (d1 / "transcript_count.csv").write_text("transcript_id,gene_id,BC1,BC2\nT1,G1,4,1\n")
        ld1 = sclr.read_flames(d1)
        assert list(ld1.mod.keys()) == ["transcript"]
        assert list(ld1.mod["transcript"].var["gene_id"]) == ["G1"]


# ===========================================================================
# Targeted Panel & Multi-Sample Concat
# ===========================================================================


class TestReadTargetedPanel:
    def test_bed_headers_versioned_ids_gene_name_and_custom_reader(self, tmp_path):
        root = _make_isoquant_v4_dir(tmp_path, prefix="P1", strategy="barcode", use_mtx=True)
        gtf = _write_mini_gtf(tmp_path / "panel.gtf")
        bed = tmp_path / "panel.bed"
        bed.write_text(
            "track name=my_panel\n"
            "# comment line\n"
            "chr1\t100\t200\tACTB\n"
        )
        ld = sclr.read_targeted_panel(root, bed, build_catalog=True, gtf=gtf)
        assert ld.mod["gene"].var["on_panel"].to_dict() == {"ENSG00000001": False, "ENSG00000002": True}
        assert ld.mod["transcript"].var["on_panel"].to_dict() == {"ENST00000001": False, "ENST00000002": True}
        assert "on_target_frac" in ld.mod["gene"].obs.columns

    def test_without_gene_id_omits_fake_tx_on_panel_and_rejects_3col_bed(self, tmp_path):
        d = _make_isoquant_linear_dir(tmp_path, "S1")
        bed_ok = tmp_path / "ok.bed"
        bed_ok.write_text("chr1 100 200 G000\n")
        with pytest.warns(UserWarning, match="skipping transcript.var"):
            ld = sclr.read_targeted_panel(d, bed_ok)
        assert ld.mod["gene"].var["on_panel"].to_dict()["G000"] is True
        assert "on_panel" not in ld.mod["transcript"].var.columns

        bed_3col = tmp_path / "three.bed"
        bed_3col.write_text("chr1\t100\t200\n")
        with pytest.raises(ValueError, match="expected >=4 BED columns"):
            sclr.read_targeted_panel(d, bed_3col)


class TestMultiSampleConcat:
    def test_concat_explicit_keys_and_mapping_form(self, tmp_path):
        ld1 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S1"), sample_name="S1")
        ld2 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S2"), sample_name="S2")
        ld = sclr.concat([ld1, ld2])
        assert ld.n_obs == 10
        assert set(ld.mod["gene"].obs["sample_name"].astype(str)) == {"S1", "S2"}

        ld_map = sclr.concat({"A": sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "A")),
                              "B": sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "B"))})
        assert set(ld_map.mod["gene"].obs["sample_name"].astype(str)) == {"A", "B"}
