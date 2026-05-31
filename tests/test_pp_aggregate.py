"""Tests for ``sclr.pp.aggregate_tx_to_gene``."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import sclr.pp as pp
from sclr import LongData


@pytest.fixture
def ldata(gene_adata, tx_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata})


def _agg_manual(tx_X, tx_gene_map, gene_var_names) -> np.ndarray:
    """Reference implementation: sum tx columns per gene by group."""
    if sp.issparse(tx_X):
        tx_arr = tx_X.toarray()
    else:
        tx_arr = np.asarray(tx_X)
    n_cells = tx_arr.shape[0]
    out = np.zeros((n_cells, len(gene_var_names)), dtype=tx_arr.dtype)
    gene_to_idx = {g: i for i, g in enumerate(gene_var_names)}
    for ti, gid in enumerate(tx_gene_map):
        if gid in gene_to_idx:
            out[:, gene_to_idx[gid]] += tx_arr[:, ti]
    return out


class TestAggregateBasic:
    def test_writes_layer_by_default(self, ldata):
        pp.aggregate_tx_to_gene(ldata)
        assert "counts" in ldata.mod["gene"].layers
        # X is untouched
        # (just confirm it's still a matrix; can't compare to anything specific
        # since the fixture's gene X is random and not in any defined
        # relationship with the random tx X)
        assert ldata.mod["gene"].X is not None

    def test_overwrite_X(self, ldata):
        old_X = ldata.mod["gene"].X.toarray().copy()
        pp.aggregate_tx_to_gene(ldata, write_layer="X")
        assert not np.array_equal(ldata.mod["gene"].X.toarray(), old_X)
        # counts layer NOT written when write_layer="X"
        assert "counts" not in ldata.mod["gene"].layers

    def test_aggregation_math_matches_manual(self, ldata):
        expected = _agg_manual(
            ldata.mod["transcript"].X,
            ldata.mod["transcript"].var["gene_id"].values,
            ldata.mod["gene"].var_names,
        )
        pp.aggregate_tx_to_gene(ldata, write_layer="counts")
        actual = ldata.mod["gene"].layers["counts"]
        if sp.issparse(actual):
            actual = actual.toarray()
        np.testing.assert_allclose(actual, expected, rtol=1e-5)

    def test_custom_layer_in(self, ldata):
        # put counts into a layer, point layer_in at it
        ldata.mod["transcript"].layers["raw"] = ldata.mod["transcript"].X.copy()
        ldata.mod["transcript"].X = sp.csr_matrix(np.zeros_like(ldata.mod["transcript"].X.toarray()))
        pp.aggregate_tx_to_gene(ldata, layer_in="raw")
        # result should be non-zero because we aggregated layer 'raw'
        layer = ldata.mod["gene"].layers["counts"]
        if sp.issparse(layer):
            assert layer.nnz > 0
        else:
            assert (layer != 0).any()

    def test_layer_in_missing_raises(self, ldata):
        with pytest.raises(ValueError, match="not found"):
            pp.aggregate_tx_to_gene(ldata, layer_in="not_a_layer")

    def test_missing_modality_raises(self, gene_adata, tx_adata):
        # transcript is required at construction; simulate post-init delete
        # so the tool's defensive require() still surfaces the right error.
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ValueError):
            pp.aggregate_tx_to_gene(ld)

    def test_no_gene_id_no_catalog_raises(self, gene_adata, tx_adata):
        tx_adata.var = tx_adata.var.drop(columns=["gene_id"])
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="cannot map transcripts"):
            pp.aggregate_tx_to_gene(ld)


class TestAggregateFromCatalog:
    def test_uses_catalog_when_var_lacks_gene_id(
        self, gene_adata, tx_adata, minimal_catalog
    ):
        tx_adata.var = tx_adata.var.drop(columns=["gene_id"])
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata}, catalog=minimal_catalog
        )
        # catalog.transcripts has gene_id per tx_id; this should work
        pp.aggregate_tx_to_gene(ld)
        assert "counts" in ld.mod["gene"].layers


class TestAggregateUnknownGeneTx:
    def test_drops_unknown_gene_tx_with_warning(self, ldata):
        # Inject a tx whose gene_id is not in gene modality
        new = list(ldata.mod["transcript"].var["gene_id"])
        new[0] = "ENSG_NOT_IN_GENE"
        ldata.mod["transcript"].var["gene_id"] = new
        with pytest.warns(UserWarning, match="not present in mod"):
            pp.aggregate_tx_to_gene(ldata)


class TestAggregateCopy:
    def test_copy_returns_new(self, ldata):
        out = pp.aggregate_tx_to_gene(ldata, copy=True)
        assert isinstance(out, LongData)
        assert out is not ldata
        assert "counts" in out.mod["gene"].layers
        assert "counts" not in ldata.mod["gene"].layers

    def test_no_copy_returns_none(self, ldata):
        out = pp.aggregate_tx_to_gene(ldata)
        assert out is None
