"""Tests for ``sclr.pp.sync``."""

from __future__ import annotations

import numpy as np
import pytest

from sclr import LongData, pp


@pytest.fixture
def ldata(gene_adata, tx_adata, jc_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata})


# ---------------------------------------------------------------------------
# basic re-alignment
# ---------------------------------------------------------------------------


class TestSync:
    def test_already_aligned_is_noop(self, ldata):
        before_tx = list(ldata.mod["transcript"].obs_names)
        pp.sync(ldata)
        assert list(ldata.mod["transcript"].obs_names) == before_tx

    def test_reorders_an_in_place_permuted_modality(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        tx = ld.mod["transcript"]
        tx._inplace_subset_obs(np.arange(tx.n_obs)[::-1])
        assert list(tx.obs_names) != list(ld.mod["gene"].obs_names)
        pp.sync(ld)
        assert list(ld.mod["transcript"].obs_names) == list(ld.mod["gene"].obs_names)

    def test_disjoint_cells_raises(self, ldata):
        # Mutate tx to have a cell not in gene
        new_names = list(ldata.mod["transcript"].obs_names)
        new_names[0] = "rogue_cell"
        ldata.mod["transcript"].obs_names = new_names
        with pytest.raises(ValueError, match="obs_names disagree with"):
            pp.sync(ldata)
