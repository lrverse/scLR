"""Tests for ``sclr.pp.highly_variable_isoforms``."""

from __future__ import annotations

import numpy as np
import pytest

import sclr.pp as pp
from sclr import LongData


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

    def test_dispersion_method(self, ldata_with_prop):
        pp.highly_variable_isoforms(
            ldata_with_prop, method="dispersion", n_top=10, min_mean_gene_count=0
        )
        assert ldata_with_prop.mod["transcript"].var["highly_variable"].sum() == 10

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

    def test_unknown_method_raises(self, ldata_with_prop):
        with pytest.raises(ValueError, match="method"):
            pp.highly_variable_isoforms(
                ldata_with_prop, method="bogus", min_mean_gene_count=0
            )
