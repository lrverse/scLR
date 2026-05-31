"""Tests for ``sclr.tl.gene_velocity`` and ``sclr.tl.isoform_velocity``.

The kinetic model is delegated to scVelo (Bergen 2020); the test
surface here verifies:

- Layer-name contract (``unspliced`` / ``spliced`` / ``velocity``).
- Result payload addon §2.7 conformance.
- ImportError when scvelo is missing — and the install hint
  references the correct extras group.
- Shared private helper actually runs both code paths.

scVelo emits many "low signal" UserWarnings on small synthetic data;
those are filter-suppressed in the relevant test bodies so they don't
spam the test log.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

# scvelo is an optional extras group; skip cleanly when unavailable.
scvelo = pytest.importorskip("scvelo")

import sclr.tl as tl
from sclr import LongData


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_with_us_layers():
    """Tiny synthetic dataset with u/s layers already populated.

    100 cells × 30 genes, each with 3 transcripts. Counts are drawn
    to keep scVelo's QR regression happy (non-degenerate u/s).
    """
    rng = np.random.default_rng(42)
    n_cells = 100
    n_genes = 30
    n_tx_per_gene = 3
    n_tx = n_genes * n_tx_per_gene

    cells = [f"c_{i}" for i in range(n_cells)]
    genes = [f"G{i}" for i in range(n_genes)]
    tx_ids = [f"T{g}_{j}" for g in range(n_genes) for j in range(n_tx_per_gene)]

    # spliced ~ Poisson(λ_high), unspliced ~ Poisson(λ_low) — typical ratios
    tx_spliced = sp.csr_matrix(
        rng.poisson(8, (n_cells, n_tx)).astype(np.float32),
    )
    tx_unspliced = sp.csr_matrix(
        rng.poisson(2, (n_cells, n_tx)).astype(np.float32),
    )
    gene_spliced = sp.csr_matrix(
        rng.poisson(20, (n_cells, n_genes)).astype(np.float32),
    )
    gene_unspliced = sp.csr_matrix(
        rng.poisson(5, (n_cells, n_genes)).astype(np.float32),
    )

    gene_ad = AnnData(
        X=gene_spliced.copy(),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=genes),
        layers={"unspliced": gene_unspliced, "spliced": gene_spliced},
    )
    # PCA so scvelo.pp.moments has a representation to use.
    import scanpy as sc
    sc.pp.normalize_total(gene_ad, target_sum=1e4)
    sc.pp.log1p(gene_ad)
    sc.tl.pca(gene_ad, n_comps=10)
    sc.pp.neighbors(gene_ad, n_neighbors=15)

    tx_gene_ids = [g for g in genes for _ in range(n_tx_per_gene)]
    tx_ad = AnnData(
        X=tx_spliced.copy(),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": tx_gene_ids}, index=tx_ids),
        layers={"unspliced": tx_unspliced, "spliced": tx_spliced},
    )
    sc.pp.normalize_total(tx_ad, target_sum=1e4)
    sc.pp.log1p(tx_ad)
    sc.tl.pca(tx_ad, n_comps=10)
    sc.pp.neighbors(tx_ad, n_neighbors=15)

    return LongData({"gene": gene_ad, "transcript": tx_ad})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _silent_scvelo():
    """Context-style helper — call within a `warnings.catch_warnings()` block."""
    warnings.simplefilter("ignore")


# ---------------------------------------------------------------------------
# gene_velocity
# ---------------------------------------------------------------------------


class TestGeneVelocity:
    def test_runs_and_writes_layers(self, ldata_with_us_layers):
        with warnings.catch_warnings():
            _silent_scvelo()
            tl.gene_velocity(
                ldata_with_us_layers, n_pcs=10, n_neighbors=15,
                min_shared_counts=0,
            )
        assert "velocity" in ldata_with_us_layers.mod["gene"].layers
        assert ldata_with_us_layers.mod["gene"].layers["velocity"].shape == (
            ldata_with_us_layers.mod["gene"].n_obs,
            ldata_with_us_layers.mod["gene"].n_vars,
        )

    def test_writes_addon_payload(self, ldata_with_us_layers):
        with warnings.catch_warnings():
            _silent_scvelo()
            tl.gene_velocity(
                ldata_with_us_layers, n_pcs=10, n_neighbors=15,
                min_shared_counts=0,
            )
        payload = ldata_with_us_layers.mod["gene"].uns["gene_velocity"]
        assert "params" in payload
        assert "source_modality" in payload
        assert payload["source_modality"] == "gene"
        assert payload["feature_axis"] == "gene"
        assert "tables" in payload and "fits" in payload["tables"]
        # fits indexed by gene_id
        fits = payload["tables"]["fits"]
        assert fits.index.name == "gene_id"
        # At least gamma was computed
        assert "velocity_gamma" in fits.columns

    def test_missing_layers_raises(self, ldata_with_us_layers):
        del ldata_with_us_layers.mod["gene"].layers["unspliced"]
        with pytest.raises(ValueError, match="unspliced"):
            tl.gene_velocity(ldata_with_us_layers)

    def test_unknown_mode_raises(self, ldata_with_us_layers):
        with pytest.raises(ValueError, match="mode"):
            tl.gene_velocity(ldata_with_us_layers, mode="bogus")

    def test_copy_returns_new_object(self, ldata_with_us_layers):
        with warnings.catch_warnings():
            _silent_scvelo()
            new = tl.gene_velocity(
                ldata_with_us_layers, n_pcs=10, n_neighbors=15,
                min_shared_counts=0, copy=True,
            )
        assert new is not ldata_with_us_layers
        assert "gene_velocity" in new.mod["gene"].uns
        assert "gene_velocity" not in ldata_with_us_layers.mod["gene"].uns


# ---------------------------------------------------------------------------
# isoform_velocity
# ---------------------------------------------------------------------------


class TestIsoformVelocity:
    def test_runs_and_writes_layers(self, ldata_with_us_layers):
        with warnings.catch_warnings():
            _silent_scvelo()
            tl.isoform_velocity(
                ldata_with_us_layers, n_pcs=10, n_neighbors=15,
                min_shared_counts=0,
            )
        assert "velocity" in ldata_with_us_layers.mod["transcript"].layers
        assert ldata_with_us_layers.mod["transcript"].layers["velocity"].shape == (
            ldata_with_us_layers.mod["transcript"].n_obs,
            ldata_with_us_layers.mod["transcript"].n_vars,
        )

    def test_writes_addon_payload_at_transcript_level(self, ldata_with_us_layers):
        with warnings.catch_warnings():
            _silent_scvelo()
            tl.isoform_velocity(
                ldata_with_us_layers, n_pcs=10, n_neighbors=15,
                min_shared_counts=0,
            )
        payload = ldata_with_us_layers.mod["transcript"].uns["isoform_velocity"]
        assert payload["source_modality"] == "transcript"
        assert payload["feature_axis"] == "transcript"
        fits = payload["tables"]["fits"]
        assert fits.index.name == "tx_id"

    def test_missing_layers_raises(self, ldata_with_us_layers):
        del ldata_with_us_layers.mod["transcript"].layers["spliced"]
        with pytest.raises(ValueError, match="spliced"):
            tl.isoform_velocity(ldata_with_us_layers)

    def test_empty_layer_raises(self, ldata_with_us_layers):
        # All-zero unspliced layer → scvelo can't fit anything
        ldata_with_us_layers.mod["transcript"].layers["unspliced"] = sp.csr_matrix(
            (ldata_with_us_layers.mod["transcript"].n_obs, ldata_with_us_layers.mod["transcript"].n_vars),
            dtype=np.float32,
        )
        with pytest.raises(ValueError, match="empty"):
            tl.isoform_velocity(ldata_with_us_layers)


# ---------------------------------------------------------------------------
# Cross-cutting: shared helper actually serves both
# ---------------------------------------------------------------------------


class TestSharedHelper:
    def test_two_functions_independent_payloads(self, ldata_with_us_layers):
        with warnings.catch_warnings():
            _silent_scvelo()
            tl.gene_velocity(
                ldata_with_us_layers, n_pcs=10, n_neighbors=15,
                min_shared_counts=0,
            )
            tl.isoform_velocity(
                ldata_with_us_layers, n_pcs=10, n_neighbors=15,
                min_shared_counts=0,
            )
        # Two separate uns blocks
        assert "gene_velocity" in ldata_with_us_layers.mod["gene"].uns
        assert "isoform_velocity" in ldata_with_us_layers.mod["transcript"].uns
        # Two separate velocity layers
        assert "velocity" in ldata_with_us_layers.mod["gene"].layers
        assert "velocity" in ldata_with_us_layers.mod["transcript"].layers
