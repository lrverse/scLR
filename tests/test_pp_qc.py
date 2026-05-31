"""Tests for ``sclr.pp.compute_qc``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pp as pp
from sclr import LongData


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _stamp_mito(gene_ad: AnnData, n: int = 5, prefix: str = "MT-") -> None:
    """Mutate the first n gene_names so they start with ``prefix``."""
    new = list(gene_ad.var["gene_name"])
    for i in range(n):
        new[i] = f"{prefix}{new[i]}"
    gene_ad.var["gene_name"] = new


@pytest.fixture
def ldata_full(gene_adata, tx_adata, jc_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata})


# ---------------------------------------------------------------------------
# basic counts
# ---------------------------------------------------------------------------


class TestBasicCounts:
    def test_n_genes_matches_manual(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        manual = np.asarray((ldata_full.mod["gene"].X != 0).sum(axis=1)).ravel()
        np.testing.assert_array_equal(
            ldata_full.mod["gene"].obs["n_genes"].to_numpy(), manual
        )

    def test_total_counts_gene_matches_manual(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        manual = np.asarray(ldata_full.mod["gene"].X.sum(axis=1)).ravel()
        np.testing.assert_allclose(
            ldata_full.mod["gene"].obs["total_counts_gene"].to_numpy(), manual
        )

    def test_transcript_counts_present(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        assert "n_transcripts" in ldata_full.mod["gene"].obs.columns
        assert "total_counts_transcript" in ldata_full.mod["gene"].obs.columns

    def test_junction_counts_present(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        assert "n_junctions" in ldata_full.mod["gene"].obs.columns
        assert "total_counts_junction" in ldata_full.mod["gene"].obs.columns

    def test_no_junction_when_absent(self, gene_adata, tx_adata):
        _stamp_mito(gene_adata)
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.compute_qc(ld)
        assert "n_junctions" not in ld.mod["gene"].obs.columns


# ---------------------------------------------------------------------------
# mito %
# ---------------------------------------------------------------------------


class TestMito:
    def test_pct_mito_matches_manual(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"], n=5)
        pp.compute_qc(ldata_full)
        mito_mask = (
            ldata_full.mod["gene"].var["gene_name"]
            .astype(str)
            .str.startswith("MT-")
            .to_numpy()
        )
        mito_sum = np.asarray(
            ldata_full.mod["gene"].X[:, mito_mask].sum(axis=1)
        ).ravel()
        total = np.asarray(ldata_full.mod["gene"].X.sum(axis=1)).ravel()
        expected = 100.0 * mito_sum / np.where(total > 0, total, 1.0)
        np.testing.assert_allclose(
            ldata_full.mod["gene"].obs["pct_mito"].to_numpy(), expected
        )

    def test_pct_mito_in_zero_hundred_range(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"], n=5)
        pp.compute_qc(ldata_full)
        pct = ldata_full.mod["gene"].obs["pct_mito"].to_numpy()
        assert (pct >= 0).all() and (pct <= 100).all()

    def test_no_mito_strict_raises(self, ldata_full):
        # default gene names start with "GENE_", no MT- match
        with pytest.raises(ValueError, match="no genes match"):
            pp.compute_qc(ldata_full)

    def test_no_mito_nonstrict_warns_and_skips(self, ldata_full):
        with pytest.warns(UserWarning, match="no genes match"):
            pp.compute_qc(ldata_full, strict_mito=False)
        assert "pct_mito" not in ldata_full.mod["gene"].obs.columns
        # other QC cols still written
        assert "n_genes" in ldata_full.mod["gene"].obs.columns

    def test_lower_case_mt_prefix(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"], n=5, prefix="mt-")
        pp.compute_qc(ldata_full)  # default tuple covers both cases
        assert "pct_mito" in ldata_full.mod["gene"].obs.columns

    def test_custom_prefix(self, ldata_full):
        new = list(ldata_full.mod["gene"].var["gene_name"])
        for i in range(3):
            new[i] = f"Mito-{new[i]}"
        ldata_full.mod["gene"].var["gene_name"] = new
        pp.compute_qc(ldata_full, mito_prefix="Mito-")
        assert "pct_mito" in ldata_full.mod["gene"].obs.columns

    def test_var_names_fallback_when_no_gene_name(self, gene_adata, tx_adata):
        # No gene_name column: function falls back to var_names
        gene_adata.var = gene_adata.var.drop(columns=["gene_name"])
        new = list(gene_adata.var_names)
        for i in range(5):
            new[i] = f"MT-{new[i]}"
        gene_adata.var_names = pd.Index(new)
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.compute_qc(ld)
        assert "pct_mito" in ld.mod["gene"].obs.columns


# ---------------------------------------------------------------------------
# full_length_ratio layer
# ---------------------------------------------------------------------------


class TestFullLengthLayer:
    def test_layer_present_writes_column(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        rng = np.random.default_rng(0)
        layer = rng.uniform(0, 1, size=ldata_full.mod["transcript"].shape).astype(np.float32)
        ldata_full.mod["transcript"].layers["full_length_ratio"] = layer
        pp.compute_qc(ldata_full)
        assert "full_length_ratio" in ldata_full.mod["gene"].obs.columns
        expected = layer.mean(axis=1)
        np.testing.assert_allclose(
            ldata_full.mod["gene"].obs["full_length_ratio"].to_numpy(),
            expected,
            rtol=1e-5,
        )

    def test_layer_absent_no_column(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        assert "full_length_ratio" not in ldata_full.mod["gene"].obs.columns

    def test_custom_layer_name(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        rng = np.random.default_rng(1)
        ldata_full.mod["transcript"].layers["my_fl"] = rng.uniform(
            0, 1, size=ldata_full.mod["transcript"].shape
        ).astype(np.float32)
        pp.compute_qc(ldata_full, full_length_layer="my_fl")
        assert "full_length_ratio" in ldata_full.mod["gene"].obs.columns

    def test_disable_layer_with_none(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        ldata_full.mod["transcript"].layers["full_length_ratio"] = np.zeros(ldata_full.mod["transcript"].shape)
        pp.compute_qc(ldata_full, full_length_layer=None)
        assert "full_length_ratio" not in ldata_full.mod["gene"].obs.columns


# ---------------------------------------------------------------------------
# copy / mutation contract
# ---------------------------------------------------------------------------


class TestCopy:
    def test_copy_false_returns_none_mutates(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        out = pp.compute_qc(ldata_full)
        assert out is None
        assert "n_genes" in ldata_full.mod["gene"].obs.columns

    def test_copy_true_returns_new_and_leaves_input(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        out = pp.compute_qc(ldata_full, copy=True)
        assert isinstance(out, LongData)
        assert out is not ldata_full
        assert "n_genes" in out.mod["gene"].obs.columns
        assert "n_genes" not in ldata_full.mod["gene"].obs.columns


# ---------------------------------------------------------------------------
# idempotence
# ---------------------------------------------------------------------------


class TestIdempotent:
    def test_running_twice_gives_same_obs(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        snapshot = ldata_full.mod["gene"].obs.copy()
        pp.compute_qc(ldata_full)
        pd.testing.assert_frame_equal(ldata_full.mod["gene"].obs, snapshot)


# ---------------------------------------------------------------------------
# upstream pass-throughs survive
# ---------------------------------------------------------------------------


class TestPassthroughs:
    def test_polya_ratio_survives(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        rng = np.random.default_rng(2)
        ldata_full.mod["gene"].obs["polya_ratio"] = rng.uniform(
            0, 1, size=ldata_full.mod["gene"].n_obs
        )
        snapshot = ldata_full.mod["gene"].obs["polya_ratio"].copy()
        pp.compute_qc(ldata_full)
        pd.testing.assert_series_equal(
            ldata_full.mod["gene"].obs["polya_ratio"], snapshot
        )

    def test_mean_read_length_survives(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        rng = np.random.default_rng(3)
        ldata_full.mod["gene"].obs["mean_read_length"] = rng.integers(
            100, 1000, size=ldata_full.mod["gene"].n_obs
        )
        snapshot = ldata_full.mod["gene"].obs["mean_read_length"].copy()
        pp.compute_qc(ldata_full)
        pd.testing.assert_series_equal(
            ldata_full.mod["gene"].obs["mean_read_length"], snapshot
        )


# ---------------------------------------------------------------------------
# sparse + dense both work
# ---------------------------------------------------------------------------


class TestMatrixBackends:
    def test_dense_gene_X(self, gene_adata, tx_adata):
        _stamp_mito(gene_adata)
        gene_adata.X = np.asarray(gene_adata.X.todense())
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.compute_qc(ld)
        assert (ld.mod["gene"].obs["n_genes"] >= 0).all()
