"""End-to-end test for 3' UTR length quantification and differential analysis."""

from __future__ import annotations

import numpy as np
import pytest

from sclr.pp.utr3 import utr3_length_matrix, utr3_lengths
from sclr.tl.utr3 import differential_utr3_length
from tests._fixtures.planted import utr3_longdata


class TestUTR3Pipeline:
    """End-to-end: UTR length → matrix → differential test."""

    def test_utr3_lengths_computes_expected_values(self):
        ld = utr3_longdata(n_cells=40, seed=1)
        utr3_lengths(ld)

        tx = ld.mod["transcript"]
        utr3_vals = tx.var["utr3_length"]
        # Proxy = distance from the gene 5' bound to the isoform 3'
        # terminus (larger = more distal polyA = longer 3' UTR).
        # gene_A on + strand: tx_end - gene_start(1000)
        #   tx_A1: 2000-1000 = 1000  (proximal polyA, shorter UTR)
        #   tx_A2: 2400-1000 = 1400  (distal polyA, longer UTR)
        # gene_B on - strand: gene_end(5000) - tx_start
        #   tx_B1: 5000-3000 = 2000
        #   tx_B2: 5000-3000 = 2000  (both share the same 3' terminus)
        assert abs(utr3_vals["tx_A1"] - 1000.0) < 1.0, f"tx_A1: {utr3_vals['tx_A1']}"
        assert abs(utr3_vals["tx_A2"] - 1400.0) < 1.0, f"tx_A2: {utr3_vals['tx_A2']}"
        assert abs(utr3_vals["tx_B1"] - 2000.0) < 1.0, f"tx_B1: {utr3_vals['tx_B1']}"
        # tx_A2 (distal polyA) must score higher than tx_A1 (proximal).
        assert utr3_vals["tx_A2"] > utr3_vals["tx_A1"]

    def test_utr3_length_matrix_shape(self):
        ld = utr3_longdata(n_cells=60, seed=2)
        utr3_lengths(ld)
        utr3_length_matrix(ld)

        gene_ad = ld.mod["gene"]
        assert "utr3_length" in gene_ad.layers
        mat = gene_ad.layers["utr3_length"]
        assert mat.shape == (gene_ad.n_obs, gene_ad.n_vars)
        assert mat.dtype == np.float64

    def test_differential_utr3_detects_known_difference(self):
        ld = utr3_longdata(n_cells=100, seed=3)
        utr3_lengths(ld)
        utr3_length_matrix(ld)
        differential_utr3_length(
            ld, groupby="group",
            min_cells_per_group=5,
        )
        results = ld.mod["gene"].uns["differential_utr3"]["tables"]["results"]
        assert not results.empty, "Expected non-empty results"

        # gene_A should be significant: group A favours tx_A2 → longer UTR
        #                                group B favours tx_A1 → shorter UTR
        gene_a = results.xs("gene_A", level="gene_id")
        assert gene_a["significant"].iloc[0], (
            f"gene_A should be significant; p_adj={gene_a['p_adj'].iloc[0]:.4f}, "
            f"delta={gene_a['delta_utr3'].iloc[0]:.1f}"
        )
        # Group A (favours the distal tx_A2) has the LONGER UTR → delta > 0.
        assert gene_a["delta_utr3"].iloc[0] > 0, (
            f"Expected group A to have longer UTR3 (positive delta); "
            f"got {gene_a['delta_utr3'].iloc[0]:.1f}"
        )

    def test_missing_catalog_raises(self):
        ld = utr3_longdata(n_cells=20, seed=4)
        ld.catalog = None
        with pytest.raises(ValueError, match="catalog"):
            utr3_lengths(ld)

    def test_copy_mode(self):
        ld = utr3_longdata(n_cells=20, seed=5)
        ld2 = utr3_lengths(ld, copy=True)
        assert ld2 is not None
        assert "utr3_length" not in ld.mod["transcript"].var.columns
        assert "utr3_length" in ld2.mod["transcript"].var.columns
