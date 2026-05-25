"""Tests for ``sclr.pl.velocity_stream`` and ``sclr.pl.velocity_phase``.

These are thin wrappers over scvelo.pl — the tests verify the wiring
(modality routing, validation, layer/obsm prerequisites), not scvelo's
internal plot correctness.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

scvelo = pytest.importorskip("scvelo")

import sclr.pl as pl
import sclr.tl as tl
from sclr import LongData
from sclr._exceptions import ValidationError


# ---------------------------------------------------------------------------
# Fixture (re-builds same shape as test_tl_velocity but also adds UMAP)
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_after_velocity():
    rng = np.random.default_rng(7)
    n_cells = 80
    n_genes = 25
    n_tx_per_gene = 3
    n_tx = n_genes * n_tx_per_gene

    cells = [f"c_{i}" for i in range(n_cells)]
    genes = [f"G{i}" for i in range(n_genes)]
    tx_ids = [f"T{g}_{j}" for g in range(n_genes) for j in range(n_tx_per_gene)]

    gene_spliced = sp.csr_matrix(
        rng.poisson(20, (n_cells, n_genes)).astype(np.float32),
    )
    gene_unspliced = sp.csr_matrix(
        rng.poisson(5, (n_cells, n_genes)).astype(np.float32),
    )
    tx_spliced = sp.csr_matrix(
        rng.poisson(8, (n_cells, n_tx)).astype(np.float32),
    )
    tx_unspliced = sp.csr_matrix(
        rng.poisson(2, (n_cells, n_tx)).astype(np.float32),
    )

    gene_ad = AnnData(
        X=gene_spliced.copy(),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=genes),
        layers={"unspliced": gene_unspliced, "spliced": gene_spliced},
    )
    tx_gene_ids = [g for g in genes for _ in range(n_tx_per_gene)]
    tx_ad = AnnData(
        X=tx_spliced.copy(),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": tx_gene_ids}, index=tx_ids),
        layers={"unspliced": tx_unspliced, "spliced": tx_spliced},
    )

    import scanpy as sc
    for ad in (gene_ad, tx_ad):
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
        sc.tl.pca(ad, n_comps=10)
        sc.pp.neighbors(ad, n_neighbors=15)
        sc.tl.umap(ad)

    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tl.gene_velocity(ld, n_pcs=10, n_neighbors=15, min_shared_counts=0)
        tl.isoform_velocity(ld, n_pcs=10, n_neighbors=15, min_shared_counts=0)
    return ld


# ---------------------------------------------------------------------------
# velocity_stream
# ---------------------------------------------------------------------------


class TestStreamSmoke:
    def test_gene_level(self, ldata_after_velocity):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax = pl.velocity_stream(
                ldata_after_velocity, level="gene", show=False,
            )
        assert ax is not None
        plt.close(ax.figure)

    def test_transcript_level(self, ldata_after_velocity):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax = pl.velocity_stream(
                ldata_after_velocity, level="transcript", show=False,
            )
        assert ax is not None
        plt.close(ax.figure)

    def test_kind_grid(self, ldata_after_velocity):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax = pl.velocity_stream(
                ldata_after_velocity, kind="grid", show=False,
            )
        plt.close(ax.figure)

    def test_kind_arrow(self, ldata_after_velocity):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax = pl.velocity_stream(
                ldata_after_velocity, kind="arrow", show=False,
            )
        plt.close(ax.figure)

    def test_saves_file(self, ldata_after_velocity, tmp_path):
        out = tmp_path / "s.png"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax = pl.velocity_stream(
                ldata_after_velocity, show=False, save=out,
            )
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)


class TestStreamValidation:
    def test_unknown_level(self, ldata_after_velocity):
        with pytest.raises(ValidationError, match="level"):
            pl.velocity_stream(ldata_after_velocity, level="bogus", show=False)

    def test_unknown_kind(self, ldata_after_velocity):
        with pytest.raises(ValidationError, match="kind"):
            pl.velocity_stream(ldata_after_velocity, kind="bogus", show=False)

    def test_missing_velocity_layer(self, ldata_after_velocity):
        del ldata_after_velocity.tx.layers["velocity"]
        with pytest.raises(ValidationError, match="layers\\['velocity'\\]"):
            pl.velocity_stream(
                ldata_after_velocity, level="transcript", show=False,
            )

    def test_missing_basis(self, ldata_after_velocity):
        del ldata_after_velocity.tx.obsm["X_umap"]
        with pytest.raises(ValidationError, match="obsm"):
            pl.velocity_stream(
                ldata_after_velocity, level="transcript",
                basis="X_umap", show=False,
            )


# ---------------------------------------------------------------------------
# velocity_phase
# ---------------------------------------------------------------------------


class TestPhaseSmoke:
    def test_single_feature_gene(self, ldata_after_velocity):
        # Pick the first gene that scvelo accepted (velocity_genes=True
        # if available; otherwise just first gene with non-NaN gamma)
        var = ldata_after_velocity.gene.var
        if "velocity_genes" in var.columns:
            kept = var[var["velocity_genes"].astype(bool)].index
        else:
            kept = var.index
        if len(kept) == 0:
            pytest.skip("scvelo kept no genes for the fixture")
        feature = kept[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig = pl.velocity_phase(
                ldata_after_velocity, feature, level="gene", show=False,
            )
        assert fig is not None
        plt.close(fig)

    def test_single_feature_transcript(self, ldata_after_velocity):
        feature = list(ldata_after_velocity.tx.var_names)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig = pl.velocity_phase(
                ldata_after_velocity, feature,
                level="transcript", show=False,
            )
        plt.close(fig)


class TestPhaseValidation:
    def test_unknown_feature(self, ldata_after_velocity):
        with pytest.raises(ValidationError, match="not in"):
            pl.velocity_phase(
                ldata_after_velocity, "not_a_gene", level="gene", show=False,
            )

    def test_empty_feature_list(self, ldata_after_velocity):
        with pytest.raises(ValidationError, match="empty"):
            pl.velocity_phase(
                ldata_after_velocity, [], level="gene", show=False,
            )

    def test_unknown_level(self, ldata_after_velocity):
        feature = list(ldata_after_velocity.gene.var_names)[0]
        with pytest.raises(ValidationError, match="level"):
            pl.velocity_phase(
                ldata_after_velocity, feature, level="bogus", show=False,
            )

    def test_missing_velocity(self, ldata_after_velocity):
        del ldata_after_velocity.gene.layers["velocity"]
        feature = list(ldata_after_velocity.gene.var_names)[0]
        with pytest.raises(ValidationError, match="velocity"):
            pl.velocity_phase(
                ldata_after_velocity, feature, level="gene", show=False,
            )
