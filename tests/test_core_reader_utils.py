"""Direct unit tests for ``sclr.core._reader_utils`` contracts and edge cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, TranscriptCatalog
from sclr.core._reader_utils import (
    _build_long_data,
    _load_qc_sidecar,
    _long_to_anndata,
    _read_column,
    _read_mtx_triplet,
    _validate_catalog_args,
    _wide_to_anndata,
)


def _mini_catalog(tmp_path: Path) -> TranscriptCatalog:
    gtf = tmp_path / "mini.gtf"
    gtf.write_text(
        'chr1\tTEST\tgene\t1\t500\t.\t+\t.\tgene_id "ENSG1"; gene_name "MT-ND1";\n'
        'chr1\tTEST\ttranscript\t1\t500\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1"; transcript_name "MT-ND1-201";\n'
        'chr1\tTEST\texon\t1\t200\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1"; exon_number "1";\n'
        'chr1\tTEST\texon\t301\t500\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1"; exon_number "2";\n'
    )
    return TranscriptCatalog.from_gtf(gtf)


class TestMtxTriplet:
    def test_square_matrix_respects_explicit_orientation(self, tmp_path):
        mat = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
        mtx = tmp_path / "m.mtx"
        bcs = tmp_path / "bc.tsv"
        feats = tmp_path / "f.tsv"
        scipy.io.mmwrite(str(mtx), sp.csr_matrix(mat))
        bcs.write_text("C1\nC2\nC3\n")
        feats.write_text("F1\nF2\nF3\n")

        ad_cf = _read_mtx_triplet(mtx, bcs, feats, orientation="cells_by_features")
        ad_fc = _read_mtx_triplet(mtx, bcs, feats, orientation="features_by_cells")
        np.testing.assert_array_equal(ad_cf.X.toarray(), mat)
        np.testing.assert_array_equal(ad_fc.X.toarray(), mat.T)
        assert isinstance(ad_cf.X, sp.csr_matrix)
        assert ad_cf.X.dtype == np.float32

    def test_wrong_orientation_raises_with_transpose_hint(self, tmp_path):
        mtx = tmp_path / "m.mtx"
        bcs = tmp_path / "bc.tsv"
        feats = tmp_path / "f.tsv"
        scipy.io.mmwrite(str(mtx), sp.csr_matrix(np.ones((2, 3), dtype=np.float32)))
        bcs.write_text("C1\nC2\n")
        feats.write_text("F1\nF2\nF3\n")
        with pytest.raises(ValueError, match="looks transposed"):
            _read_mtx_triplet(mtx, bcs, feats, orientation="features_by_cells")

    def test_duplicate_features_or_negative_values_raise(self, tmp_path):
        mtx = tmp_path / "m.mtx"
        bcs = tmp_path / "bc.tsv"
        feats = tmp_path / "f.tsv"
        scipy.io.mmwrite(str(mtx), sp.csr_matrix(np.ones((2, 2), dtype=np.float32)))
        bcs.write_text("C1\nC2\n")
        feats.write_text("F1\nF1\n")
        with pytest.raises(ValueError, match="duplicate var"):
            _read_mtx_triplet(mtx, bcs, feats, orientation="features_by_cells")

        feats.write_text("F1\nF2\n")
        scipy.io.mmwrite(str(mtx), sp.csr_matrix(np.array([[1.0, -2.0], [0.0, 3.0]])))
        with pytest.raises(ValueError, match="negative values"):
            _read_mtx_triplet(mtx, bcs, feats, orientation="features_by_cells")

    def test_read_column_short_line_raises_with_lineno(self, tmp_path):
        p = tmp_path / "features.tsv"
        p.write_text("a\tb\nc_only\n")
        with pytest.raises(ValueError, match=r"features\.tsv:2"):
            _read_column(p, col=1)


class TestLongAndWideTables:
    def test_long_rejects_duplicate_pairs_by_default(self):
        df = pd.DataFrame({
            "cell": ["C1", "C1"],
            "feat": ["G1", "G1"],
            "cnt": [2.0, 3.0],
        })
        with pytest.raises(ValueError, match="duplicate"):
            _long_to_anndata(df, cell_col="cell", feature_col="feat", count_col="cnt")
        ad = _long_to_anndata(
            df, cell_col="cell", feature_col="feat", count_col="cnt", aggregate_duplicates=True,
        )
        assert ad.X.toarray()[0, 0] == 5.0

    def test_long_rejects_nan_and_negative(self):
        df_nan = pd.DataFrame({"cell": ["C1", None], "feat": ["G1", "G2"], "cnt": [1.0, 2.0]})
        with pytest.raises(ValueError, match="missing/NaN"):
            _long_to_anndata(df_nan, cell_col="cell", feature_col="feat", count_col="cnt")

        df_neg = pd.DataFrame({"cell": ["C1"], "feat": ["G1"], "cnt": [-1.0]})
        with pytest.raises(ValueError, match="negative"):
            _long_to_anndata(df_neg, cell_col="cell", feature_col="feat", count_col="cnt")

    def test_wide_chunked_build_and_validation(self):
        df = pd.DataFrame(
            {"C1": [1.0, np.nan, 3.0], "C2": [0.0, 2.0, 0.0]},
            index=["G1", "G2", "G3"],
        )
        with pytest.raises(ValueError, match="NaN or Inf"):
            _wide_to_anndata(df)
        ad = _wide_to_anndata(df, fillna=True, chunk_rows=2)
        assert isinstance(ad.X, sp.csr_matrix)
        assert ad.X.dtype == np.float32
        np.testing.assert_array_equal(ad.X.toarray(), [[1.0, 0.0, 3.0], [0.0, 2.0, 0.0]])

        df_str = pd.DataFrame({"meta": ["ENST1"], "C1": [1.0]}, index=["G1"])
        with pytest.raises(ValueError, match="non-numeric"):
            _wide_to_anndata(df_str)


class TestBuildLongDataAndSidecar:
    def test_validate_catalog_args_early(self, tmp_path):
        with pytest.raises(ValueError, match="go together"):
            _validate_catalog_args(catalog=None, build_catalog=False, gtf="x.gtf")
        with pytest.raises(FileNotFoundError, match="not found"):
            _validate_catalog_args(catalog=None, build_catalog=True, gtf=tmp_path / "missing.gtf")

    def test_build_populates_gene_name_and_warns_on_partial_overlap(self, tmp_path):
        cat = _mini_catalog(tmp_path)
        g = AnnData(
            X=sp.csr_matrix([[5.0], [3.0]], dtype=np.float32),
            obs=pd.DataFrame(index=["C1", "C2"]),
            var=pd.DataFrame(index=["ENSG1"]),
        )
        t = AnnData(
            X=sp.csr_matrix([[5.0]], dtype=np.float32),
            obs=pd.DataFrame(index=["C1"]),
            var=pd.DataFrame(index=["ENST1"]),
        )
        with pytest.warns(UserWarning, match="dropped gene: -1"):
            ld = _build_long_data({"gene": g, "transcript": t}, catalog=cat)
        assert ld.n_obs == 1
        assert list(ld.mod["gene"].var["gene_name"]) == ["MT-ND1"]
        assert list(ld.mod["transcript"].var["gene_id"]) == ["ENSG1"]

    def test_qc_sidecar_validation_and_raw_barcode_join(self, tmp_path):
        g = AnnData(
            X=sp.csr_matrix([[5.0], [3.0]], dtype=np.float32),
            obs=pd.DataFrame(index=["C1-1", "C2-1"]),
            var=pd.DataFrame(index=["ENSG1"]),
        )
        ld = LongData({"gene": g})
        ld.obs["raw_barcode"] = ["C1", "C2"]

        # Duplicate barcodes crash loudly instead of AnnData shape mismatch.
        dup_path = tmp_path / "dup.tsv"
        dup_path.write_text("CB\treads\nC1\t10\nC1\t20\n")
        with pytest.raises(ValueError, match="duplicate obs"):
            _load_qc_sidecar(ld, dup_path, sep="\t", key_on="raw_barcode")

        # Zero overlap raises instead of silent all-NaN columns.
        bad_path = tmp_path / "bad.tsv"
        bad_path.write_text("read_id\tlen\nREAD_001\t1000\n")
        with pytest.raises(ValueError, match="0 of 2 cells matched"):
            _load_qc_sidecar(ld, bad_path, sep="\t", key_on="raw_barcode")

        # Matching on raw_barcode succeeds cleanly and is idempotent on re-run.
        good_path = tmp_path / "mito.tsv"
        good_path.write_text("CB\tmito_pct\nC1\t4.5\nC2\t1.2\n")
        _load_qc_sidecar(ld, good_path, sep="\t", key_on="raw_barcode")
        _load_qc_sidecar(ld, good_path, sep="\t", key_on="raw_barcode")
        assert ld.mod["gene"].obs.loc["C1-1", "upstream_mito_pct"] == pytest.approx(4.5)
