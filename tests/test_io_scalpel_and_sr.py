"""Tests for ``read_scalpel`` (APA), ``read_10x_sr`` and ``attach_gene_sr``."""

from __future__ import annotations

import gzip
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData

import sclr
from sclr import LongData, TranscriptCatalog, attach_gene_sr, read_10x_sr, read_scalpel
from sclr.bam.apa import VAR_APA_COLS


@pytest.fixture
def ldata_3cells():
    obs = pd.DataFrame(index=["cell_0001-1", "cell_0002-1", "cell_0003-1"])
    gene = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["GENE_A"]),
    )
    tx = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["ENST_A"]),
    )
    return LongData({"gene": gene, "transcript": tx})


@pytest.fixture
def gencode_like_catalog(tmp_path):
    """GTF with GENCODE-style undirected UTR (catalog.utr is None) on both + and - strands."""
    gtf = tmp_path / "gencode_like.gtf"
    gtf.write_text(
        # + strand gene Myog (2 isoforms with different 3' UTR lengths)
        'chr1\tGENCODE\tgene\t1000\t2000\t.\t+\t.\tgene_id "ENSMUSG00001"; gene_name "Myog";\n'
        'chr1\tGENCODE\ttranscript\t1000\t1600\t.\t+\t.\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00001"; transcript_name "Myog-201";\n'
        'chr1\tGENCODE\texon\t1000\t1200\t.\t+\t.\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00001"; exon_number "1";\n'
        'chr1\tGENCODE\tCDS\t1050\t1200\t.\t+\t0\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00001";\n'
        'chr1\tGENCODE\texon\t1400\t1600\t.\t+\t.\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00001"; exon_number "2";\n'
        'chr1\tGENCODE\tCDS\t1400\t1500\t.\t+\t0\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00001";\n'
        'chr1\tGENCODE\tUTR\t1501\t1600\t.\t+\t.\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00001";\n'
        'chr1\tGENCODE\ttranscript\t1000\t2000\t.\t+\t.\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00002"; transcript_name "Myog-202";\n'
        'chr1\tGENCODE\texon\t1000\t1200\t.\t+\t.\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00002"; exon_number "1";\n'
        'chr1\tGENCODE\tCDS\t1050\t1200\t.\t+\t0\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00002";\n'
        'chr1\tGENCODE\texon\t1400\t2000\t.\t+\t.\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00002"; exon_number "2";\n'
        'chr1\tGENCODE\tCDS\t1400\t1500\t.\t+\t0\tgene_id "ENSMUSG00001"; transcript_id "ENSMUST00002";\n'
        # - strand gene Pax7 (3' UTR upstream of cds_start=3500: 3000..3499 = 500 bp)
        'chr4\tGENCODE\tgene\t3000\t4000\t.\t-\t.\tgene_id "ENSMUSG00002"; gene_name "Pax7";\n'
        'chr4\tGENCODE\ttranscript\t3000\t4000\t.\t-\t.\tgene_id "ENSMUSG00002"; transcript_id "ENSMUST00003"; transcript_name "Pax7-201";\n'
        'chr4\tGENCODE\texon\t3000\t3600\t.\t-\t.\tgene_id "ENSMUSG00002"; transcript_id "ENSMUST00003"; exon_number "2";\n'
        'chr4\tGENCODE\tCDS\t3500\t3600\t.\t-\t0\tgene_id "ENSMUSG00002"; transcript_id "ENSMUST00003";\n'
        'chr4\tGENCODE\texon\t3800\t4000\t.\t-\t.\tgene_id "ENSMUSG00002"; transcript_id "ENSMUST00003"; exon_number "1";\n'
        'chr4\tGENCODE\tCDS\t3800\t3900\t.\t-\t0\tgene_id "ENSMUSG00002"; transcript_id "ENSMUST00003";\n'
    )
    cat = TranscriptCatalog.from_gtf(gtf)
    assert cat.utr is None
    return cat


@pytest.fixture
def scalpel_apadge_file(tmp_path):
    """Write a minimal real-format SCALPEL APADGE.txt (<gene_name>***<transcript_name>)."""
    df = pd.DataFrame(
        {
            "cell_0001-1": [3.2, 0.0, 5.7],
            "cell_0002-1": [0.0, 4.1, 0.0],
            "cell_0003-1": [1.1, 0.0, 0.0],
        },
        index=pd.Index(
            ["Myog***Myog-201", "Myog***Myog-202", "Pax7***Pax7-201"],
            name="gene_transcript",
        ),
    )
    f = tmp_path / "demo_APADGE.txt"
    df.to_csv(f, sep="\t")
    return f


class TestReadScalpel:
    def test_basic_file_input_and_gene_id_fallback(self, scalpel_apadge_file):
        ad = read_scalpel(scalpel_apadge_file)
        assert isinstance(ad, AnnData)
        assert ad.shape == (3, 3)
        X = ad.X.toarray()
        assert (X[0, 0], X[0, 2], X[1, 1], X[2, 0]) == (3, 6, 4, 1)
        assert ad.X.dtype == np.int32
        for col in VAR_APA_COLS:
            assert col in ad.var.columns
        # Without catalog, gene_id falls back to gene_name (never empty string) so apa_test works.
        assert list(ad.var["gene_id"]) == ["Myog", "Myog", "Pax7"]
        assert "counts" in ad.layers
        assert "proportion" in ad.layers

    def test_catalog_matches_transcript_name_and_1based_utr_parity(
        self, scalpel_apadge_file, gencode_like_catalog,
    ):
        ad = read_scalpel(scalpel_apadge_file, catalog=gencode_like_catalog)
        assert list(ad.var["gene_id"]) == ["ENSMUSG00001", "ENSMUSG00001", "ENSMUSG00002"]
        assert list(ad.var["transcript_id"]) == ["ENSMUST00001", "ENSMUST00002", "ENSMUST00003"]
        assert list(ad.var["chrom"]) == ["chr1", "chr1", "chr4"]
        assert list(ad.var["strand"]) == ["+", "+", "-"]
        # + strand -> transcript end; - strand -> transcript start
        assert list(ad.var["polya_position"]) == [1600.0, 2000.0, 3000.0]
        # Exact 1-based inclusive 3' UTR lengths matching catalog.get_utr(tid, side="3p")
        expected_utr = [
            float((gencode_like_catalog.get_utr(tid, side="3p")["end"]
                   - gencode_like_catalog.get_utr(tid, side="3p")["start"] + 1).sum())
            for tid in ("ENSMUST00001", "ENSMUST00002", "ENSMUST00003")
        ]
        assert expected_utr == [100.0, 500.0, 500.0]
        np.testing.assert_allclose(ad.var["utr_length"].to_numpy(), expected_utr)

    def test_inherits_ldata_catalog_and_supports_gz_and_apa_test(
        self, tmp_path, gencode_like_catalog,
    ):
        cells = [f"c{i}" for i in range(6)]
        df = pd.DataFrame(
            {
                "c0": [10.0, 0.0], "c1": [12.0, 1.0], "c2": [9.0, 0.0],
                "c3": [0.0, 11.0], "c4": [1.0, 10.0], "c5": [0.0, 13.0],
            },
            index=pd.Index(["Myog***Myog-201", "Myog***Myog-202"]),
        )
        gz = tmp_path / "run_APADGE.txt.gz"
        df.to_csv(gz, sep="\t")
        g = AnnData(
            X=sp.csr_matrix(np.ones((6, 1), dtype=np.float32)),
            obs=pd.DataFrame({"grp": ["A", "A", "A", "B", "B", "B"]}, index=cells),
            var=pd.DataFrame(index=["ENSMUSG00001"]),
        )
        ld = LongData({"gene": g}, catalog=gencode_like_catalog)
        apa = read_scalpel(tmp_path, ldata=ld)
        assert list(apa.var["gene_id"]) == ["ENSMUSG00001", "ENSMUSG00001"]
        sclr.tl.apa_test(ld, groupby="grp", method="chi2", min_reads=5)
        res = ld.mod["apa"].uns["apa_test"]["tables"]["results"]
        assert len(res) == 1
        assert "ENSMUSG00001" in str(res.index[0])

    def test_unknown_strand_gives_nan_polya(self, tmp_path):
        gtf = tmp_path / "unstranded.gtf"
        gtf.write_text(
            'chr1\tT\tgene\t10\t200\t.\t.\t.\tgene_id "G1"; gene_name "Foo";\n'
            'chr1\tT\ttranscript\t10\t200\t.\t.\t.\tgene_id "G1"; transcript_id "T1"; transcript_name "Foo-201";\n'
            'chr1\tT\texon\t10\t200\t.\t.\t.\tgene_id "G1"; transcript_id "T1"; exon_number "1";\n'
        )
        cat = TranscriptCatalog.from_gtf(gtf)
        f = tmp_path / "u_APADGE.txt"
        pd.DataFrame({"C1": [4.0]}, index=["Foo***Foo-201"]).to_csv(f, sep="\t")
        ad = read_scalpel(f, catalog=cat)
        assert np.isnan(ad.var["polya_position"].iloc[0])

    def test_float_mode_and_directory_disambiguation(self, tmp_path, scalpel_apadge_file):
        ad_f = read_scalpel(scalpel_apadge_file, int_round=False)
        assert ad_f.X.dtype == np.float32
        assert ad_f.X.toarray()[0, 0] == pytest.approx(3.2)

        assert read_scalpel(scalpel_apadge_file.parent).n_vars == 3
        (tmp_path / "other_APADGE.txt").write_text(scalpel_apadge_file.read_text())
        with pytest.raises(ValueError, match="multiple"):
            read_scalpel(tmp_path)
        assert read_scalpel(tmp_path, sample="demo").n_vars == 3

    def test_attach_zero_rows_preserves_int32_and_checks_overlap(self, tmp_path, ldata_3cells):
        df = pd.DataFrame(
            {"cell_0001-1": [5.0], "cell_0002-1": [10.0]},
            index=pd.Index(["Myog***Myog-201"]),
        )
        f = tmp_path / "sub_APADGE.txt"
        df.to_csv(f, sep="\t")
        full = read_scalpel(f, ldata=ldata_3cells)
        assert full.X.dtype == np.int32
        assert full.layers["counts"].dtype == np.int32
        assert full.X.toarray().ravel().tolist() == [5, 10, 0]

        off = tmp_path / "off_APADGE.txt"
        pd.DataFrame({"OTHER-1": [5.0]}, index=["Myog***Myog-201"]).to_csv(off, sep="\t")
        with pytest.raises(ValueError, match="no overlap"):
            read_scalpel(off, ldata=ldata_3cells)

    def test_missing_separator_raises(self, tmp_path):
        f = tmp_path / "bad_APADGE.txt"
        pd.DataFrame({"C1": [1.0]}, index=["no_sep"]).to_csv(f, sep="\t")
        with pytest.raises(ValueError, match=r"\*\*\*"):
            read_scalpel(f)


def _write_mex(dir_path: Path, gene_ids, gene_names, barcodes, matrix, feature_types=None):
    dir_path.mkdir(parents=True, exist_ok=True)
    with gzip.open(dir_path / "barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(barcodes) + "\n")
    ftypes = feature_types or ["Gene Expression"] * len(gene_ids)
    with gzip.open(dir_path / "features.tsv.gz", "wt") as fh:
        for gid, gname, ft in zip(gene_ids, gene_names, ftypes, strict=True):
            fh.write(f"{gid}\t{gname}\t{ft}\n")
    mat_t = sp.coo_matrix(matrix.T)
    mtx_tmp = dir_path / "matrix.mtx"
    scipy.io.mmwrite(str(mtx_tmp), mat_t)
    with open(mtx_tmp, "rb") as src, gzip.open(dir_path / "matrix.mtx.gz", "wb") as dst:
        dst.write(src.read())
    mtx_tmp.unlink()


def _write_10x_h5(path: Path, gene_ids, gene_names, barcodes, matrix, feature_types=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    ftypes = feature_types or ["Gene Expression"] * len(gene_ids)
    csr = sp.csr_matrix(matrix.astype(np.int32))
    with h5py.File(path, "w") as h:
        m = h.create_group("matrix")
        m.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
        m.create_dataset("data", data=csr.data)
        m.create_dataset("indices", data=csr.indices.astype(np.int32))
        m.create_dataset("indptr", data=csr.indptr.astype(np.int32))
        m.create_dataset("shape", data=np.array([len(gene_ids), len(barcodes)], dtype=np.int32))
        fg = m.create_group("features")
        fg.create_dataset("id", data=np.array(gene_ids, dtype="S"))
        fg.create_dataset("name", data=np.array(gene_names, dtype="S"))
        fg.create_dataset("feature_type", data=np.array(ftypes, dtype="S"))


class TestRead10xSr:
    def test_mex_and_h5_produce_identical_schema_without_biotype_bloat(self, tmp_path):
        gids = ["ENSG_A", "ENSG_B", "AB_CD3"]
        gnames = ["Gapdh", "Actb", "CD3"]
        ftypes = ["Gene Expression", "Gene Expression", "Antibody Capture"]
        bcs = ["cell_1-1", "cell_2-1"]
        mat = np.array([[5, 0, 9], [2, 3, 4]], dtype=np.int32)

        mex_outs = tmp_path / "mex_outs"
        _write_mex(mex_outs / "filtered_feature_bc_matrix", gids, gnames, bcs, mat, ftypes)
        ad_mex = read_10x_sr(mex_outs, platform="10x-3p", sample_name="S1")

        h5_outs = tmp_path / "h5_outs"
        _write_10x_h5(h5_outs / "filtered_feature_bc_matrix.h5", gids, gnames, bcs, mat, ftypes)
        ad_h5 = read_10x_sr(h5_outs, platform="10x-3p", sample_name="S1")

        for ad in (ad_mex, ad_h5):
            assert ad.shape == (2, 2)  # Antibody Capture filtered by gex_only=True
            assert list(ad.var_names) == ["ENSG_A", "ENSG_B"]
            assert list(ad.var["gene_name"]) == ["Gapdh", "Actb"]
            assert list(ad.var["feature_types"]) == ["Gene Expression", "Gene Expression"]
            assert "biotype" not in ad.var.columns
            assert "chrom" not in ad.var.columns
            assert (ad.var["platform"] == "10x-3p").all()
            assert list(ad.obs["sample_name"]) == ["S1", "S1"]
            assert list(ad.obs["raw_barcode"]) == bcs
        np.testing.assert_array_equal(ad_mex.X.toarray(), ad_h5.X.toarray())

    def test_cellranger_multi_per_sample_outs_and_visium_hd_bin_size(self, tmp_path):
        mat = np.array([[7, 2]], dtype=np.int32)
        multi = tmp_path / "multi_outs"
        _write_mex(
            multi / "per_sample_outs" / "PT1" / "sample_filtered_feature_bc_matrix",
            ["ENSG_A", "ENSG_B"], ["Gapdh", "Actb"], ["BC1-1"], mat,
        )
        ad_multi = read_10x_sr(multi)
        assert ad_multi.shape == (1, 2)

        hd = tmp_path / "hd_outs"
        _write_10x_h5(
            hd / "binned_outputs" / "square_008um" / "filtered_feature_bc_matrix.h5",
            ["ENSG_A", "ENSG_B"], ["Gapdh", "Actb"], ["BC1-1"], mat,
        )
        ad_hd = read_10x_sr(hd, bin_size="8um")
        assert ad_hd.shape == (1, 2)

    def test_missing_filtered_dir_raises(self, tmp_path):
        outs = tmp_path / "outs"
        _write_mex(outs / "raw_feature_bc_matrix", ["ENSG_A"], ["A"], ["c1"], np.array([[1]]))
        with pytest.raises(FileNotFoundError, match="use_filtered"):
            read_10x_sr(outs, use_filtered=True)


class TestAttachGeneSr:
    def test_basic_attach_and_spatial_mirror(self, ldata_3cells):
        ldata_3cells.mod["gene"].obsm["spatial"] = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        sr = AnnData(
            X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32) * 2),
            obs=pd.DataFrame(index=["cell_0001-1", "cell_0002-1", "cell_0003-1"]),
            var=pd.DataFrame(index=["SR_1", "SR_2"]),
        )
        out = attach_gene_sr(ldata_3cells, sr, platform="Illumina-Visium")
        assert "gene_sr" in ldata_3cells.mod
        assert list(out.obs_names) == list(ldata_3cells.mod["gene"].obs_names)
        assert (out.var["platform"] == "Illumina-Visium").all()
        assert "chrom" not in out.var.columns
        np.testing.assert_array_equal(out.obsm["spatial"], ldata_3cells.mod["gene"].obsm["spatial"])

    def test_duplicate_sr_barcodes_and_missing_cells_raise(self, ldata_3cells):
        dup = AnnData(
            X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=["cell_0001-1", "cell_0001-1"]),
            var=pd.DataFrame(index=["SR_1"]),
        )
        with pytest.raises(ValueError, match="duplicate obs"):
            attach_gene_sr(ldata_3cells, dup)

        short = AnnData(
            X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=["cell_0001-1", "cell_0002-1"]),
            var=pd.DataFrame(index=["SR_1"]),
        )
        with pytest.raises(ValueError, match="1 of 3 cells"):
            attach_gene_sr(ldata_3cells, short)

    def test_awkward_obsm_follows_container_order(self, ldata_3cells):
        ak = pytest.importorskip("awkward")
        cells = ["cell_0003-1", "cell_0001-1", "extra-1", "cell_0002-1"]
        sr = AnnData(
            X=sp.csr_matrix(np.arange(4, dtype=np.float32).reshape(4, 1)),
            obs=pd.DataFrame({"clone": cells}, index=cells),
            var=pd.DataFrame(index=["SR_A"]),
        )
        sr.obsm["airr"] = ak.Array([[{"locus": c}] for c in cells])
        out = attach_gene_sr(ldata_3cells, sr)
        assert [chains[0]["locus"] for chains in ak.to_list(out.obsm["airr"])] == list(out.obs_names)
        assert out.X.toarray().ravel().tolist() == [1.0, 3.0, 0.0]
