"""Tests for ``sclr.pp.highly_variable_isoforms``."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from sclr import LongData, pp


@pytest.fixture
def ldata_with_prop(gene_adata, tx_adata):
    ld = LongData({"gene": gene_adata, "transcript": tx_adata})
    pp.normalize_proportion(ld)
    return ld


class TestHVI:
    def test_writes_var_columns(self, ldata_with_prop):
        pp.highly_variable_isoforms(ldata_with_prop, n_top=50, min_mean_gene_count=0)
        assert "highly_variable" in ldata_with_prop.mod["transcript"].var.columns
        assert "hvi_rank" in ldata_with_prop.mod["transcript"].var.columns
        assert ldata_with_prop.mod["transcript"].var["highly_variable"].dtype == bool

    def test_n_top_respected(self, ldata_with_prop):
        pp.highly_variable_isoforms(ldata_with_prop, n_top=20, min_mean_gene_count=0)
        assert int(ldata_with_prop.mod["transcript"].var["highly_variable"].sum()) == 20

    def test_min_mean_gene_count_filters(self, ldata_with_prop):
        # Set a very high threshold → no transcript eligible
        pp.highly_variable_isoforms(
            ldata_with_prop, n_top=50, min_mean_gene_count=10**6
        )
        assert int(ldata_with_prop.mod["transcript"].var["highly_variable"].sum()) == 0

    def test_missing_layer_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        # no normalize_proportion run
        with pytest.raises(ValueError, match="layer"):
            pp.highly_variable_isoforms(ld, min_mean_gene_count=0)

    def test_variable_isoform_outranks_constant(self):
        from tests._fixtures.builders import make_ldata

        ld = make_ldata(40, {"G_VAR": 2, "G_CONST": 2}, seed=0)
        X = np.zeros((40, 4), dtype=np.float32)
        X[:20, 0], X[:20, 1] = 20.0, 0.0
        X[20:, 0], X[20:, 1] = 0.0, 20.0
        X[:, 2], X[:, 3] = 10.0, 10.0
        ld.mod["transcript"].X = sp.csr_matrix(X)
        ld.mod["gene"].X = sp.csr_matrix(np.full((40, 2), 20.0, dtype=np.float32))
        pp.normalize_proportion(ld)
        pp.highly_variable_isoforms(ld, n_top=2, min_mean_gene_count=0)
        var = ld.mod["transcript"].var
        # Selected HVIs get 0-based ranks; unselected isoforms receive sentinel -1.
        assert bool(var.loc["G_VAR_0", "highly_variable"])
        assert bool(var.loc["G_VAR_1", "highly_variable"])
        assert not bool(var.loc["G_CONST_0", "highly_variable"])
        assert not bool(var.loc["G_CONST_1", "highly_variable"])
        assert int(var.loc["G_VAR_0", "hvi_rank"]) in {0, 1}
        assert int(var.loc["G_CONST_0", "hvi_rank"]) == -1
