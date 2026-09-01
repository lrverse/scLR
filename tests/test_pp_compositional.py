"""Tests for ``sclr.pp.normalize_proportion`` and ``sclr.pp.normalize_clr``.

Contract under test:

- ``normalize_clr`` follows the muon convention: default writes ``.X``;
  ``layer=`` switches both read and write.
- ``normalize_proportion`` is the **intentional deviation**: writes to
  ``layers[to_layer]`` and leaves ``.X`` untouched (raw counts preserved
  for downstream DTU).
- ``Union[AnnData, LongData]`` dispatch on both.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import sclr.pp as pp
from sclr import LongData


@pytest.fixture
def ldata(gene_adata, tx_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata})


# ===========================================================================
# normalize_clr
# ===========================================================================


class TestNormalizeCLR:
    def test_default_writes_to_X(self, ldata):
        before = ldata.mod["gene"].X.toarray().copy()
        pp.normalize_clr(ldata, modality="gene")
        after = ldata.mod["gene"].X if isinstance(ldata.mod["gene"].X, np.ndarray) else ldata.mod["gene"].X.toarray()
        assert not np.array_equal(before, after)
        assert "clr" not in ldata.mod["gene"].layers

    def test_row_sums_to_zero_when_axis_1(self, ldata):
        pp.normalize_clr(ldata, modality="gene", axis=1)
        clr = np.asarray(ldata.mod["gene"].X)
        np.testing.assert_allclose(clr.sum(axis=1), 0.0, atol=1e-3)

    def test_layer_kwarg_preserves_X(self, ldata):
        ldata.mod["gene"].layers["counts"] = ldata.mod["gene"].X.copy()
        original_X = ldata.mod["gene"].X.toarray().copy()
        pp.normalize_clr(ldata, modality="gene", layer="counts")
        np.testing.assert_array_equal(ldata.mod["gene"].X.toarray(), original_X)
        # CLR was applied to the layer
        clr = np.asarray(ldata.mod["gene"].layers["counts"])
        np.testing.assert_allclose(clr.sum(axis=1), 0.0, atol=1e-3)

    def test_anndata_input_directly(self, gene_adata):
        pp.normalize_clr(gene_adata)  # no `modality=` needed for AnnData
        clr = np.asarray(gene_adata.X)
        np.testing.assert_allclose(clr.sum(axis=1), 0.0, atol=1e-3)

    def test_modality_required_for_longdata(self, ldata):
        with pytest.raises(ValueError, match="modality.* required"):
            pp.normalize_clr(ldata)

    def test_pseudocount_zero_with_zeros_raises(self, ldata):
        with pytest.raises(ValueError, match="non-positive"):
            pp.normalize_clr(ldata, modality="gene", pseudocount=0.0)

    def test_invalid_axis_raises(self, ldata):
        with pytest.raises(ValueError, match="axis"):
            pp.normalize_clr(ldata, modality="gene", axis=2)

    def test_copy_true_returns_new(self, ldata):
        out = pp.normalize_clr(ldata, modality="gene", copy=True)
        assert isinstance(out, LongData) and out is not ldata


# ===========================================================================
# normalize_proportion (intentional deviation: writes to layer, not X)
# ===========================================================================


class TestNormalizeProportion:
    def test_writes_to_layer_not_X(self, ldata):
        before_X = ldata.mod["transcript"].X.toarray().copy()
        pp.normalize_proportion(ldata)
        # X is unchanged (intentional — proportion ≠ counts semantically)
        np.testing.assert_array_equal(ldata.mod["transcript"].X.toarray(), before_X)
        # proportion layer was written
        assert "proportion" in ldata.mod["transcript"].layers

    def test_per_gene_sums_to_unity(self, ldata):
        pp.normalize_proportion(ldata)
        prop = ldata.mod["transcript"].layers["proportion"]
        gene_of_tx = ldata.mod["transcript"].var["gene_id"].values
        for g in np.unique(gene_of_tx):
            mask = gene_of_tx == g
            per_cell = np.asarray(prop[:, mask].sum(axis=1)).ravel()
            assert np.all(np.isclose(per_cell, 1.0) | np.isclose(per_cell, 0.0))

    def test_empty_gene_gives_zero_not_nan(self, ldata):
        ldata.mod["transcript"].X = sp.csr_matrix(np.zeros_like(ldata.mod["transcript"].X.toarray()))
        pp.normalize_proportion(ldata)
        prop = ldata.mod["transcript"].layers["proportion"]
        # sparse in, sparse out — densify only to make the assertion
        dense = prop.toarray() if sp.issparse(prop) else np.asarray(prop)
        assert not np.isnan(dense).any()
        np.testing.assert_array_equal(dense, np.zeros_like(dense))

    def test_sparse_input_keeps_a_sparse_layer(self, ldata):
        """A dense layer here costs n_cells x n_tx floats however sparse the input.

        On a 98k-cell, 388k-transcript matrix at 0.15 % density that is ~152 GB
        for values identical to a ~30 MB sparse layer, so sparse in must mean
        sparse out. Values are unchanged; only the container is.
        """
        assert sp.issparse(ldata.mod["transcript"].X)
        pp.normalize_proportion(ldata)
        prop = ldata.mod["transcript"].layers["proportion"]
        assert sp.issparse(prop), "sparse counts must not produce a dense layer"
        assert prop.nnz <= ldata.mod["transcript"].X.nnz

    def test_from_layer_kwarg(self, ldata):
        ldata.mod["transcript"].layers["raw"] = ldata.mod["transcript"].X.copy()
        ldata.mod["transcript"].X = sp.csr_matrix(np.zeros_like(ldata.mod["transcript"].X.toarray()))
        pp.normalize_proportion(ldata, from_layer="raw")
        # result is non-zero because we aggregated from layer "raw"
        prop = ldata.mod["transcript"].layers["proportion"]
        assert (prop.nnz if sp.issparse(prop) else np.count_nonzero(prop)) > 0

    def test_custom_to_layer(self, ldata):
        pp.normalize_proportion(ldata, to_layer="psi_est")
        assert "psi_est" in ldata.mod["transcript"].layers
        assert "proportion" not in ldata.mod["transcript"].layers

    def test_anndata_input_with_gene_id(self, tx_adata):
        # AnnData input needs var["gene_id"]; tx_adata fixture has it
        pp.normalize_proportion(tx_adata)
        assert "proportion" in tx_adata.layers

    def test_anndata_input_without_gene_id_raises(self, tx_adata):
        tx_adata.var = tx_adata.var.drop(columns=["gene_id"])
        with pytest.raises(ValueError, match="gene_id"):
            pp.normalize_proportion(tx_adata)

    def test_missing_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ValueError):
            pp.normalize_proportion(ld)

    def test_no_gene_id_no_catalog_longdata_raises(self, gene_adata, tx_adata):
        tx_adata.var = tx_adata.var.drop(columns=["gene_id"])
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="cannot map transcripts"):
            pp.normalize_proportion(ld)

    def test_copy_true_returns_new(self, ldata):
        out = pp.normalize_proportion(ldata, copy=True)
        assert isinstance(out, LongData) and out is not ldata
        assert "proportion" in out.mod["transcript"].layers
        assert "proportion" not in ldata.mod["transcript"].layers
