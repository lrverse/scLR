"""Tests for ``sclr.pp.normalize_total`` and ``sclr.pp.log1p``.

Contract under test:

- Default writes to ``.X`` (matches ``sc.pp.normalize_total`` /
  ``sc.pp.log1p``).
- Single ``layer=`` kwarg switches both read and write to that layer;
  ``.X`` is untouched in that mode.
- ``Union[AnnData, LongData]`` dispatch: passing an AnnData directly
  works (and is scanpy-equivalent); passing a LongData routes through
  ``mod[modality]``.
- ``copy=True`` returns a new object; default mutates in place.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from anndata import AnnData
from mudata import MuData

import sclr.pp as pp
from sclr import LongData


@pytest.fixture
def ldata(gene_adata, tx_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata})


# ===========================================================================
# normalize_total
# ===========================================================================


class TestNormalizeTotal:
    def test_default_writes_to_X(self, ldata):
        before = ldata.mod["gene"].X.toarray().copy()
        pp.normalize_total(ldata, target_sum=1e4)
        after = ldata.mod["gene"].X.toarray()
        assert not np.array_equal(before, after)
        # NO layer written
        assert "normalized" not in ldata.mod["gene"].layers

    def test_row_sums_match_target(self, ldata):
        original = np.asarray(ldata.mod["gene"].X.sum(axis=1)).ravel()
        pp.normalize_total(ldata, target_sum=1e4)
        sums = np.asarray(ldata.mod["gene"].X.sum(axis=1)).ravel()
        nonzero = original > 0
        np.testing.assert_allclose(sums[nonzero], 1e4, rtol=1e-4)
        np.testing.assert_array_equal(sums[~nonzero], 0.0)

    def test_target_sum_none_uses_median(self, ldata):
        original = np.asarray(ldata.mod["gene"].X.sum(axis=1)).ravel()
        expected = float(np.median(original[original > 0]))
        pp.normalize_total(ldata, target_sum=None)
        sums = np.asarray(ldata.mod["gene"].X.sum(axis=1)).ravel()
        np.testing.assert_allclose(sums[original > 0], expected, rtol=1e-4)

    def test_layer_kwarg_preserves_X(self, ldata):
        ldata.mod["gene"].layers["counts"] = ldata.mod["gene"].X.copy()
        original_X = ldata.mod["gene"].X.toarray().copy()
        pp.normalize_total(ldata, target_sum=1e4, layer="counts")
        # X is untouched
        np.testing.assert_array_equal(ldata.mod["gene"].X.toarray(), original_X)
        # counts layer was normalized
        sums = np.asarray(ldata.mod["gene"].layers["counts"].sum(axis=1)).ravel()
        orig_sums = original_X.sum(axis=1)
        np.testing.assert_allclose(sums[orig_sums > 0], 1e4, rtol=1e-4)

    def test_key_added_writes_size_factor(self, ldata):
        orig = np.asarray(ldata.mod["gene"].X.sum(axis=1)).ravel()
        pp.normalize_total(ldata, target_sum=1e4, key_added="size_factor")
        assert "size_factor" in ldata.mod["gene"].obs.columns
        np.testing.assert_allclose(
            ldata.mod["gene"].obs["size_factor"].to_numpy(),
            (orig / 1e4).astype(np.float32),
            rtol=1e-5,
        )

    def test_anndata_input_directly(self, gene_adata):
        # passing AnnData skips LongData entirely — drop-in for sc.pp
        before = gene_adata.X.toarray().copy()
        pp.normalize_total(gene_adata, target_sum=1e4)
        after = gene_adata.X.toarray()
        assert not np.array_equal(before, after)
        sums = np.asarray(gene_adata.X.sum(axis=1)).ravel()
        orig_sums = before.sum(axis=1)
        np.testing.assert_allclose(sums[orig_sums > 0], 1e4, rtol=1e-4)

    def test_missing_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ValueError):
            pp.normalize_total(ld, modality="transcript")

    def test_zero_cells_with_none_target_raises(self, gene_adata):
        gene_adata.X = sp.csr_matrix(np.zeros_like(gene_adata.X.toarray()))
        with pytest.raises(ValueError, match="zero total counts"):
            pp.normalize_total(gene_adata, target_sum=None)

    def test_inplace_false_returns_dict_for_anndata(self, gene_adata):
        out = pp.normalize_total(gene_adata, target_sum=1e4, inplace=False)
        assert isinstance(out, dict)
        assert "X" in out and "norm_factor" in out

    def test_inplace_false_rejected_for_longdata(self, ldata):
        with pytest.raises(ValueError, match="inplace=False"):
            pp.normalize_total(ldata, inplace=False)

    def test_copy_true_returns_new(self, ldata):
        out = pp.normalize_total(ldata, copy=True)
        assert isinstance(out, LongData) and out is not ldata
        # original's X is untouched
        assert "normalized" not in ldata.mod["gene"].layers
        # neither — original gene.X stays put under default behavior we're
        # comparing — but we can at least confirm the returned object is different
        assert not np.array_equal(out.mod["gene"].X.toarray(), ldata.mod["gene"].X.toarray())

    def test_mudata_input_rejected(self, gene_adata, tx_adata):
        import mudata

        with mudata.set_options(pull_on_update=False):
            mdata = MuData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(TypeError, match="plain MuData"):
            pp.normalize_total(mdata)


# ===========================================================================
# log1p
# ===========================================================================


class TestLog1p:
    def test_default_writes_to_X_and_marks_uns(self, ldata):
        before = ldata.mod["gene"].X.toarray().copy()
        pp.log1p(ldata)
        after = ldata.mod["gene"].X.toarray()
        np.testing.assert_allclose(after, np.log1p(before), rtol=1e-5)
        assert ldata.mod["gene"].uns["log1p"] == {"base": None}

    def test_preserves_sparsity(self, ldata):
        pp.log1p(ldata)
        assert sp.issparse(ldata.mod["gene"].X)
        # log1p(0) == 0 → nnz unchanged

    def test_layer_kwarg_preserves_X(self, ldata):
        ldata.mod["gene"].layers["counts"] = ldata.mod["gene"].X.copy()
        original_X = ldata.mod["gene"].X.toarray().copy()
        pp.log1p(ldata, layer="counts")
        np.testing.assert_array_equal(ldata.mod["gene"].X.toarray(), original_X)
        np.testing.assert_allclose(
            ldata.mod["gene"].layers["counts"].toarray(),
            np.log1p(original_X),
            rtol=1e-5,
        )

    def test_base_kwarg(self, ldata):
        before = ldata.mod["gene"].X.toarray().copy()
        pp.log1p(ldata, base=2)
        np.testing.assert_allclose(
            ldata.mod["gene"].X.toarray(),
            np.log1p(before) / np.log(2),
            rtol=1e-5,
        )

    def test_double_log1p_warns(self, ldata):
        pp.log1p(ldata)
        with pytest.warns(UserWarning, match="already log-transformed"):
            pp.log1p(ldata)

    def test_anndata_input_directly(self, gene_adata):
        before = gene_adata.X.toarray().copy()
        pp.log1p(gene_adata)
        np.testing.assert_allclose(
            gene_adata.X.toarray(), np.log1p(before), rtol=1e-5
        )

    def test_missing_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ValueError):
            pp.log1p(ld, modality="transcript")

    def test_copy_true_returns_new(self, ldata):
        out = pp.log1p(ldata, copy=True)
        assert isinstance(out, LongData) and out is not ldata
        assert "log1p" in out.mod["gene"].uns
        assert "log1p" not in ldata.mod["gene"].uns
