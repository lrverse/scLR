"""Tests for :func:`sclr.tl.gene_velocity` and :func:`sclr.tl.isoform_velocity`.

The kinetic model is scVelo's; these tests cover the layer contract and
the two feature axes. scVelo is an optional extra, so the module skips
without it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

scvelo = pytest.importorskip("scvelo")

from sclr import (
    LongData,
    tl,
)


@pytest.fixture
def ldata_with_us_layers():
    """100 cells x 30 genes x 3 transcripts each, with u/s layers and PCA."""
    import scanpy as sc

    rng = np.random.default_rng(42)
    n_cells, n_genes, n_tx_per_gene = 100, 30, 3
    n_tx = n_genes * n_tx_per_gene
    cells = [f"c_{i}" for i in range(n_cells)]
    genes = [f"G{i}" for i in range(n_genes)]
    tx_ids = [f"T{g}_{j}" for g in range(n_genes) for j in range(n_tx_per_gene)]

    def _ad(spliced, unspliced, var):
        ad = AnnData(
            X=spliced.copy(), obs=pd.DataFrame(index=cells), var=var,
            layers={"unspliced": unspliced, "spliced": spliced},
        )
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
        sc.tl.pca(ad, n_comps=10)
        sc.pp.neighbors(ad, n_neighbors=15)
        return ad

    gene_ad = _ad(
        sp.csr_matrix(rng.poisson(20, (n_cells, n_genes)).astype(np.float32)),
        sp.csr_matrix(rng.poisson(5, (n_cells, n_genes)).astype(np.float32)),
        pd.DataFrame(index=genes),
    )
    tx_ad = _ad(
        sp.csr_matrix(rng.poisson(8, (n_cells, n_tx)).astype(np.float32)),
        sp.csr_matrix(rng.poisson(2, (n_cells, n_tx)).astype(np.float32)),
        pd.DataFrame({"gene_id": [g for g in genes for _ in range(n_tx_per_gene)]}, index=tx_ids),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


def _run(fn, ld, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(ld, n_pcs=10, n_neighbors=15, **kwargs)


class TestGeneVelocity:
    def test_runs_and_writes_layers(self, ldata_with_us_layers):
        _run(tl.gene_velocity, ldata_with_us_layers)
        gene = ldata_with_us_layers.mod["gene"]
        assert gene.layers["velocity"].shape == (gene.n_obs, gene.n_vars)
        assert "velocity_gamma" in gene.var.columns
        assert "velocity_graph" in gene.uns

    def test_missing_layers_raises(self, ldata_with_us_layers):
        del ldata_with_us_layers.mod["gene"].layers["unspliced"]
        with pytest.raises(ValueError, match="unspliced"):
            tl.gene_velocity(ldata_with_us_layers)

    def test_unknown_mode_raises(self, ldata_with_us_layers):
        with pytest.raises(ValueError, match=r"[Mm]ode"):
            _run(tl.gene_velocity, ldata_with_us_layers, mode="bogus")

    def test_copy_returns_new_object(self, ldata_with_us_layers):
        new = _run(tl.gene_velocity, ldata_with_us_layers, copy=True)
        assert new is not ldata_with_us_layers
        assert "velocity" in new.mod["gene"].layers
        assert "velocity" not in ldata_with_us_layers.mod["gene"].layers


class TestIsoformVelocity:
    def test_runs_and_writes_layers(self, ldata_with_us_layers):
        _run(tl.isoform_velocity, ldata_with_us_layers)
        tx = ldata_with_us_layers.mod["transcript"]
        assert tx.layers["velocity"].shape == (tx.n_obs, tx.n_vars)
        assert "velocity_gamma" in tx.var.columns

    def test_missing_layers_raises(self, ldata_with_us_layers):
        del ldata_with_us_layers.mod["transcript"].layers["spliced"]
        with pytest.raises(ValueError, match="spliced"):
            tl.isoform_velocity(ldata_with_us_layers)

    def test_empty_layer_raises(self, ldata_with_us_layers):
        tx = ldata_with_us_layers.mod["transcript"]
        tx.layers["unspliced"] = sp.csr_matrix((tx.n_obs, tx.n_vars), dtype=np.float32)
        with pytest.raises(ValueError, match="empty"):
            tl.isoform_velocity(ldata_with_us_layers)


class TestBothAxes:
    def test_independent_results(self, ldata_with_us_layers):
        _run(tl.gene_velocity, ldata_with_us_layers)
        _run(tl.isoform_velocity, ldata_with_us_layers)
        assert "velocity" in ldata_with_us_layers.mod["gene"].layers
        assert "velocity" in ldata_with_us_layers.mod["transcript"].layers
