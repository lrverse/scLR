"""Tests for ``sclr.pp.filter_cells / filter_transcripts / filter_junctions``."""

from __future__ import annotations

import numpy as np
import pytest
from anndata import AnnData

from sclr import LongData, pp

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _stamp_mito(gene_ad: AnnData, n: int = 5) -> None:
    new = list(gene_ad.var["gene_name"])
    for i in range(n):
        new[i] = f"MT-{new[i]}"
    gene_ad.var["gene_name"] = new


@pytest.fixture
def ldata_full(gene_adata, tx_adata, jc_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata})


# ---------------------------------------------------------------------------
# filter_cells
# ---------------------------------------------------------------------------


class TestFilterCellsCounts:
    def test_min_genes_basic(self, ldata_full):
        pre_n = ldata_full.n_obs
        # pick a threshold that drops some but not all
        n_genes_pre = np.asarray((ldata_full.mod["gene"].X != 0).sum(axis=1)).ravel()
        thr = int(np.median(n_genes_pre)) + 1
        expected_kept = int((n_genes_pre >= thr).sum())
        pp.filter_cells(ldata_full, min_genes=thr)
        assert ldata_full.n_obs == expected_kept
        assert ldata_full.n_obs < pre_n  # something dropped

    def test_min_counts_basic(self, ldata_full):
        totals = np.asarray(ldata_full.mod["gene"].X.sum(axis=1)).ravel()
        thr = int(np.median(totals)) + 1
        expected = int((totals >= thr).sum())
        pp.filter_cells(ldata_full, min_counts=thr)
        assert ldata_full.n_obs == expected

    def test_no_threshold_is_noop(self, ldata_full):
        pre = ldata_full.n_obs
        out = pp.filter_cells(ldata_full)
        assert out is None
        assert ldata_full.n_obs == pre

    def test_combined_thresholds_are_AND(self, ldata_full):
        n_genes = np.asarray((ldata_full.mod["gene"].X != 0).sum(axis=1)).ravel()
        totals = np.asarray(ldata_full.mod["gene"].X.sum(axis=1)).ravel()
        a, b = int(np.median(n_genes)), int(np.median(totals))
        expected = int(((n_genes >= a) & (totals >= b)).sum())
        pp.filter_cells(ldata_full, min_genes=a, min_counts=b)
        assert ldata_full.n_obs == expected


class TestFilterCellsQcDependent:
    def test_max_pct_mito_without_qc_raises(self, ldata_full):
        with pytest.raises(ValueError, match=r"pp\.compute_qc"):
            pp.filter_cells(ldata_full, max_pct_mito=10.0)

    def test_max_pct_mito_after_qc(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"], n=5)
        pp.compute_qc(ldata_full)
        # find a threshold that drops something
        pct = ldata_full.mod["gene"].obs["pct_mito"].to_numpy()
        thr = float(np.median(pct))
        expected = int((pct <= thr).sum())
        pp.filter_cells(ldata_full, max_pct_mito=thr)
        assert ldata_full.n_obs == expected
        # surviving cells all satisfy threshold
        assert (ldata_full.mod["gene"].obs["pct_mito"].to_numpy() <= thr).all()



class TestFilterCellsAlignment:
    def test_all_modalities_aligned_post_filter(self, ldata_full):
        n_genes = np.asarray((ldata_full.mod["gene"].X != 0).sum(axis=1)).ravel()
        thr = int(np.median(n_genes)) + 1
        pp.filter_cells(ldata_full, min_genes=thr)
        # set equality and order
        assert list(ldata_full.mod["gene"].obs_names) == list(ldata_full.mod["transcript"].obs_names)
        assert list(ldata_full.mod["gene"].obs_names) == list(ldata_full.mod["junction"].obs_names)


class TestFilterCellsEdges:
    def test_filter_drops_all_raises(self, ldata_full):
        with pytest.raises(ValueError, match="removed all"):
            pp.filter_cells(ldata_full, min_counts=10**9)
        # must remain unchanged on raise
        assert ldata_full.n_obs > 0


class TestFilterCellsCopy:
    def test_copy_true_returns_new(self, ldata_full):
        pre = ldata_full.n_obs
        n_genes = np.asarray((ldata_full.mod["gene"].X != 0).sum(axis=1)).ravel()
        thr = int(np.median(n_genes)) + 1
        out = pp.filter_cells(ldata_full, min_genes=thr, copy=True)
        assert isinstance(out, LongData)
        assert out is not ldata_full
        assert out.n_obs < pre
        assert ldata_full.n_obs == pre  # untouched


class TestFilterCellsCatalogUntouched:
    def test_catalog_survives_filter(
        self, gene_adata, tx_adata, jc_adata, minimal_catalog
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata},
            catalog=minimal_catalog,
        )
        n_genes = np.asarray((ld.mod["gene"].X != 0).sum(axis=1)).ravel()
        thr = int(np.median(n_genes)) + 1
        pre = ld.n_obs
        pp.filter_cells(ld, min_genes=thr)
        assert ld.n_obs < pre
        assert ld.catalog is minimal_catalog


# ---------------------------------------------------------------------------
# filter_transcripts
# ---------------------------------------------------------------------------


class TestFilterTranscripts:
    def test_default_thresholds_drop_low_signal(self, ldata_full):
        X = ldata_full.mod["transcript"].X
        nz = np.asarray((X != 0).sum(axis=0)).ravel()
        tot = np.asarray(X.sum(axis=0)).ravel()
        expected = int(((nz >= 3) & (tot >= 5)).sum())
        pp.filter_transcripts(ldata_full)  # min_cells=3, min_counts=5
        assert ldata_full.mod["transcript"].n_vars == expected

    def test_min_cells(self, ldata_full):
        nz_cells = np.asarray((ldata_full.mod["transcript"].X != 0).sum(axis=0)).ravel()
        thr = int(np.median(nz_cells)) + 1
        expected = int((nz_cells >= thr).sum())
        pp.filter_transcripts(ldata_full, min_cells=thr, min_counts=0)
        assert ldata_full.mod["transcript"].n_vars == expected

    def test_min_counts(self, ldata_full):
        totals = np.asarray(ldata_full.mod["transcript"].X.sum(axis=0)).ravel()
        thr = int(np.median(totals)) + 1
        expected = int((totals >= thr).sum())
        pp.filter_transcripts(ldata_full, min_cells=0, min_counts=thr)
        assert ldata_full.mod["transcript"].n_vars == expected

    def test_gene_modality_untouched(self, ldata_full):
        pre_gene_vars = list(ldata_full.mod["gene"].var_names)
        pp.filter_transcripts(ldata_full)
        assert list(ldata_full.mod["gene"].var_names) == pre_gene_vars

    def test_missing_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ValueError, match="modality 'transcript' not present"):
            pp.filter_transcripts(ld)


# ---------------------------------------------------------------------------
# filter_junctions
# ---------------------------------------------------------------------------


class TestFilterJunctions:
    def test_default_thresholds(self, ldata_full):
        X = ldata_full.mod["junction"].X
        nz = np.asarray((X != 0).sum(axis=0)).ravel()
        tot = np.asarray(X.sum(axis=0)).ravel()
        expected = int(((nz >= 3) & (tot >= 5)).sum())
        pp.filter_junctions(ldata_full)
        assert ldata_full.mod["junction"].n_vars == expected

    def test_missing_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="modality 'junction' not present"):
            pp.filter_junctions(ld)

    def test_container_var_follows_the_filter(self, ldata_full):
        totals = np.asarray(ldata_full.mod["junction"].X.sum(axis=0)).ravel()
        pp.filter_junctions(ldata_full, min_cells=0, min_counts=int(np.median(totals)) + 1)
        assert ldata_full.n_vars == sum(ad.n_vars for ad in ldata_full.mod.values())
        extra = ldata_full.mod["gene"].copy()
        extra.var_names = "sr:" + extra.var_names
        ldata_full.mod["gene_sr"] = extra   # a stale global var made this raise
        assert "gene_sr" in ldata_full.mod
