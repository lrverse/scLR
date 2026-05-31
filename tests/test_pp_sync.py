"""Tests for ``sclr.pp.sync``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sclr.pp as pp
from sclr import LongData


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

    def test_reorder_after_external_perturb(self, gene_adata, tx_adata):
        # Force tx_adata to reverse order
        reordered = tx_adata[list(tx_adata.obs_names)[::-1]].copy()
        ld = LongData({"gene": gene_adata, "transcript": reordered}, strict=False)
        # construction reordered via _align_cells; verify pre-state
        # then mutate to simulate external desync
        ld.mod["transcript"] = ld.mod["transcript"][list(ld.mod["transcript"].obs_names)[::-1]].copy()
        pp.sync(ld)
        assert list(ld.mod["transcript"].obs_names) == list(ld.mod["gene"].obs_names)

    def test_disjoint_cells_raises(self, ldata):
        # Mutate tx to have a cell not in gene
        new_names = list(ldata.mod["transcript"].obs_names)
        new_names[0] = "rogue_cell"
        ldata.mod["transcript"].obs_names = new_names
        with pytest.raises(ValueError):
            pp.sync(ldata)


# ---------------------------------------------------------------------------
# obs_keys propagation
# ---------------------------------------------------------------------------


class TestSyncObsKeys:
    def test_propagates_named_keys(self, ldata):
        ldata.mod["gene"].obs["cluster"] = ["A"] * 25 + ["B"] * 25
        pp.sync(ldata, obs_keys=["cluster"])
        assert "cluster" in ldata.mod["transcript"].obs.columns
        assert "cluster" in ldata.mod["junction"].obs.columns
        # values match by cell barcode
        np.testing.assert_array_equal(
            ldata.mod["transcript"].obs["cluster"].to_numpy(),
            ldata.mod["gene"].obs["cluster"].to_numpy(),
        )

    def test_silently_skips_missing_keys(self, ldata):
        pp.sync(ldata, obs_keys=["nonexistent"])  # no raise
        assert "nonexistent" not in ldata.mod["transcript"].obs.columns

    def test_overwrites_existing_target_column(self, ldata):
        ldata.mod["gene"].obs["cluster"] = ["A"] * 50
        ldata.mod["transcript"].obs["cluster"] = ["X"] * 50  # stale value
        pp.sync(ldata, obs_keys=["cluster"])
        assert (ldata.mod["transcript"].obs["cluster"] == "A").all()


# ---------------------------------------------------------------------------
# var_align
# ---------------------------------------------------------------------------


class TestSyncVarAlign:
    def test_drops_orphan_transcripts(self, ldata):
        # Add a fake gene_id to first transcript that isn't in gene modality
        new = list(ldata.mod["transcript"].var["gene_id"])
        new[0] = "ENSG_FAKE"
        ldata.mod["transcript"].var["gene_id"] = new
        pre = ldata.mod["transcript"].n_vars
        pp.sync(ldata, var_align=True)
        assert ldata.mod["transcript"].n_vars == pre - 1

    def test_no_var_align_leaves_var_alone(self, ldata):
        new = list(ldata.mod["transcript"].var["gene_id"])
        new[0] = "ENSG_FAKE"
        ldata.mod["transcript"].var["gene_id"] = new
        pre = ldata.mod["transcript"].n_vars
        pp.sync(ldata, var_align=False)
        assert ldata.mod["transcript"].n_vars == pre

    def test_var_align_skips_modality_without_gene_id(self, ldata):
        # junction modality has no gene_id col in our fixture
        # var_align should silently skip it without raising
        pp.sync(ldata, var_align=True)
        # nothing surprising
