"""Tests for ``sclr.pp.harmonize_barcodes``."""

from __future__ import annotations

import pandas as pd
import pytest

import sclr.pp as pp
from sclr import LongData


@pytest.fixture
def ldata(gene_adata, tx_adata, jc_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata})


class TestStripSuffix:
    def test_basic_strip(self, ldata):
        # add a -1 suffix to all modalities first
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        pp.harmonize_barcodes(ldata, strip_suffix="-1")
        # no longer ends with -1
        assert not any(n.endswith("-1") for n in ldata.mod["gene"].obs_names)
        assert list(ldata.mod["gene"].obs_names) == list(ldata.mod["transcript"].obs_names)

    def test_strip_when_suffix_absent_is_noop_per_cell(self, ldata):
        # only half have the suffix
        names = list(ldata.mod["gene"].obs_names)
        new = [n + "-1" if i < 25 else n for i, n in enumerate(names)]
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index(new[:])
        pp.harmonize_barcodes(ldata, strip_suffix="-1")
        # the 25 that had -1 lost it; the 25 that didn't are unchanged
        assert ldata.mod["gene"].obs_names[0] == names[0]
        assert ldata.mod["gene"].obs_names[25] == names[25]


class TestAddSuffix:
    def test_basic_add(self, ldata):
        original = list(ldata.mod["gene"].obs_names)
        pp.harmonize_barcodes(ldata, add_suffix="-A")
        assert all(n.endswith("-A") for n in ldata.mod["gene"].obs_names)
        # tx and jc also got the suffix
        assert all(n.endswith("-A") for n in ldata.mod["transcript"].obs_names)
        assert all(n.endswith("-A") for n in ldata.mod["junction"].obs_names)


class TestStripThenAdd:
    def test_combined(self, ldata):
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        pp.harmonize_barcodes(ldata, strip_suffix="-1", add_suffix="_long")
        assert all(n.endswith("_long") for n in ldata.mod["gene"].obs_names)
        assert not any(n.endswith("-1_long") for n in ldata.mod["gene"].obs_names)


class TestPartialModalities:
    def test_targeting_subset_can_break_alignment(self, ldata):
        # add suffix to all modalities first
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        # only harmonize gene — this will leave tx/jc with -1, mismatching gene
        with pytest.raises(ValueError):
            pp.harmonize_barcodes(ldata, strip_suffix="-1", modalities=["gene"])

    def test_explicit_full_set_is_ok(self, ldata):
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        pp.harmonize_barcodes(
            ldata,
            strip_suffix="-1",
            modalities=["gene", "transcript", "junction"],
        )
        # all aligned
        assert list(ldata.mod["gene"].obs_names) == list(ldata.mod["transcript"].obs_names) == list(ldata.mod["junction"].obs_names)


class TestErrors:
    def test_no_change_args_raises(self, ldata):
        with pytest.raises(ValueError, match="at least one"):
            pp.harmonize_barcodes(ldata)

    def test_unknown_modality_raises(self, ldata):
        with pytest.raises(ValueError, match="not present"):
            pp.harmonize_barcodes(ldata, strip_suffix="-1", modalities=["bogus"])
