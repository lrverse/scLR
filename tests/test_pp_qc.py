"""Tests for ``sclr.pp.compute_qc``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclr import LongData, pp


def _stamp_mito(gene_ad: AnnData, n: int = 5, prefix: str = "MT-") -> None:
    new = list(gene_ad.var["gene_name"])
    for i in range(n):
        new[i] = f"{prefix}{new[i]}"
    gene_ad.var["gene_name"] = new


@pytest.fixture
def ldata_full(gene_adata, tx_adata, jc_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata})


class TestBasicCounts:
    def test_counts_and_modalities_match_manual(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        obs = ldata_full.mod["gene"].obs
        manual_n = np.asarray((ldata_full.mod["gene"].X != 0).sum(axis=1)).ravel()
        manual_tot = np.asarray(ldata_full.mod["gene"].X.sum(axis=1)).ravel()
        np.testing.assert_array_equal(obs["n_genes"].to_numpy(), manual_n)
        np.testing.assert_allclose(obs["total_counts_gene"].to_numpy(), manual_tot)
        for col in (
            "n_transcripts", "total_counts_transcript",
            "n_junctions", "total_counts_junction",
        ):
            assert col in obs.columns

    def test_no_junction_when_absent(self, gene_adata, tx_adata):
        _stamp_mito(gene_adata)
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.compute_qc(ld)
        assert "n_junctions" not in ld.mod["gene"].obs.columns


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
        mito_sum = np.asarray(ldata_full.mod["gene"].X[:, mito_mask].sum(axis=1)).ravel()
        total = np.asarray(ldata_full.mod["gene"].X.sum(axis=1)).ravel()
        expected = 100.0 * mito_sum / np.where(total > 0, total, 1.0)
        pct = ldata_full.mod["gene"].obs["pct_mito"].to_numpy()
        np.testing.assert_allclose(pct, expected)
        assert ((pct >= 0) & (pct <= 100)).all()

    def test_no_mito_strict_and_nonstrict(self, ldata_full):
        with pytest.raises(ValueError, match="no genes match"):
            pp.compute_qc(ldata_full)
        with pytest.warns(UserWarning, match="no genes match"):
            pp.compute_qc(ldata_full, strict_mito=False)
        assert "pct_mito" not in ldata_full.mod["gene"].obs.columns
        assert "n_genes" in ldata_full.mod["gene"].obs.columns

    @pytest.mark.parametrize(("prefix", "kw"), [("mt-", {}), ("Mito-", {"mito_prefix": "Mito-"})])
    def test_mito_prefixes(self, ldata_full, prefix, kw):
        _stamp_mito(ldata_full.mod["gene"], n=4, prefix=prefix)
        pp.compute_qc(ldata_full, **kw)
        assert "pct_mito" in ldata_full.mod["gene"].obs.columns

    def test_var_names_fallback_when_no_gene_name(self, gene_adata, tx_adata):
        gene_adata.var = gene_adata.var.drop(columns=["gene_name"])
        new = list(gene_adata.var_names)
        for i in range(5):
            new[i] = f"MT-{new[i]}"
        gene_adata.var_names = pd.Index(new)
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.compute_qc(ld)
        assert "pct_mito" in ld.mod["gene"].obs.columns


class TestFullLengthAndContracts:
    def test_full_length_layer_present_custom_and_disabled(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        pp.compute_qc(ldata_full)
        assert "full_length_ratio" not in ldata_full.mod["gene"].obs.columns

        rng = np.random.default_rng(0)
        layer = rng.uniform(0, 1, size=ldata_full.mod["transcript"].shape).astype(np.float32)
        ldata_full.mod["transcript"].layers["my_fl"] = layer
        pp.compute_qc(ldata_full, full_length_layer="my_fl")
        np.testing.assert_allclose(
            ldata_full.mod["gene"].obs["full_length_ratio"].to_numpy(),
            layer.mean(axis=1),
            rtol=1e-5,
        )

        ldata_full.mod["gene"].obs.drop(columns=["full_length_ratio"], inplace=True)
        ldata_full.mod["transcript"].layers["full_length_ratio"] = np.zeros_like(layer)
        pp.compute_qc(ldata_full, full_length_layer=None)
        assert "full_length_ratio" not in ldata_full.mod["gene"].obs.columns

    def test_copy_idempotence_and_passthroughs(self, ldata_full):
        _stamp_mito(ldata_full.mod["gene"])
        rng = np.random.default_rng(2)
        ldata_full.mod["gene"].obs["polya_ratio"] = rng.uniform(0, 1, ldata_full.n_obs)
        ldata_full.mod["gene"].obs["mean_read_length"] = rng.integers(100, 1000, ldata_full.n_obs)
        polya_snap = ldata_full.mod["gene"].obs["polya_ratio"].copy()
        len_snap = ldata_full.mod["gene"].obs["mean_read_length"].copy()

        out = pp.compute_qc(ldata_full, copy=True)
        assert isinstance(out, LongData)
        assert out is not ldata_full
        assert "n_genes" in out.mod["gene"].obs.columns
        assert "n_genes" not in ldata_full.mod["gene"].obs.columns

        assert pp.compute_qc(ldata_full) is None
        first_obs = ldata_full.mod["gene"].obs.copy()
        pp.compute_qc(ldata_full)
        pd.testing.assert_frame_equal(ldata_full.mod["gene"].obs, first_obs)
        pd.testing.assert_series_equal(ldata_full.mod["gene"].obs["polya_ratio"], polya_snap)
        pd.testing.assert_series_equal(ldata_full.mod["gene"].obs["mean_read_length"], len_snap)

    def test_dense_gene_X_matches_sparse(self, gene_adata, tx_adata):
        _stamp_mito(gene_adata)
        ld_sparse = LongData({"gene": gene_adata.copy(), "transcript": tx_adata.copy()})
        gene_dense = gene_adata.copy()
        gene_dense.X = np.asarray(gene_dense.X.todense())
        ld_dense = LongData({"gene": gene_dense, "transcript": tx_adata.copy()})
        pp.compute_qc(ld_sparse)
        pp.compute_qc(ld_dense)
        for col in ("n_genes", "total_counts_gene", "pct_mito"):
            np.testing.assert_allclose(
                ld_dense.mod["gene"].obs[col].to_numpy(),
                ld_sparse.mod["gene"].obs[col].to_numpy(),
            )
