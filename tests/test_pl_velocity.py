"""Tests for ``sclr.pl.velocity_stream`` and ``sclr.pl.velocity_phase``."""

from __future__ import annotations

import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

scvelo = pytest.importorskip("scvelo")

from sclr import (
    LongData,
    pl,
    tl,
)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.fixture(scope="module")
def ldata_after_velocity():
    rng = np.random.default_rng(7)
    n_cells, n_genes, per_gene = 80, 25, 3
    cells = [f"c_{i}" for i in range(n_cells)]
    genes = [f"G{i}" for i in range(n_genes)]
    tx_ids = [f"T{g}_{j}" for g in range(n_genes) for j in range(per_gene)]

    def _ad(var, s_rate, u_rate):
        s = sp.csr_matrix(rng.poisson(s_rate, (n_cells, len(var))).astype(np.float32))
        u = sp.csr_matrix(rng.poisson(u_rate, (n_cells, len(var))).astype(np.float32))
        return AnnData(X=s.copy(), obs=pd.DataFrame(index=cells), var=var,
                       layers={"unspliced": u, "spliced": s})

    gene_ad = _ad(pd.DataFrame(index=genes), 20, 5)
    tx_ad = _ad(pd.DataFrame({"gene_id": [g for g in genes for _ in range(per_gene)]},
                             index=tx_ids), 8, 2)
    import scanpy as sc
    for ad in (gene_ad, tx_ad):
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
        sc.tl.pca(ad, n_comps=10)
        sc.pp.neighbors(ad, n_neighbors=15)
        sc.tl.umap(ad)
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.gene_velocity(ld, n_pcs=10, n_neighbors=15, min_shared_counts=0)
    tl.isoform_velocity(ld, n_pcs=10, n_neighbors=15, min_shared_counts=0)
    return ld


class TestStream:
    @pytest.mark.parametrize(("level", "kind"), [
        ("gene", "stream"), ("transcript", "stream"), ("transcript", "grid"),
        ("transcript", "arrow"),
    ])
    def test_returns_axes(self, ldata_after_velocity, level, kind, tmp_path):
        out = tmp_path / "s.png"
        ax = pl.velocity_stream(ldata_after_velocity, level=level, kind=kind,
                                show=False, save=out)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert out.stat().st_size > 0

    @pytest.mark.parametrize(("kwargs", "exc", "match"), [
        ({"level": "bogus"}, ValueError, "bogus"),
        ({"kind": "bogus"}, ValueError, "kind"),
        ({"basis": "X_nope"}, KeyError, "X_nope"),
    ])
    def test_bad_inputs_raise(self, ldata_after_velocity, kwargs, exc, match):
        with pytest.raises(exc, match=match):
            pl.velocity_stream(ldata_after_velocity, show=False, **kwargs)

    def test_missing_velocity_layer_raises(self, ldata_after_velocity):
        ld = ldata_after_velocity.copy()
        del ld.mod["transcript"].layers["velocity"]
        ld.mod["transcript"].obsm.pop("velocity_umap", None)
        with pytest.raises(KeyError, match="velocity"):
            pl.velocity_stream(ld, level="transcript", show=False)


class TestPhase:
    @pytest.mark.parametrize("level", ["gene", "transcript"])
    def test_returns_figure(self, ldata_after_velocity, level):
        feature = ldata_after_velocity.mod[level].var_names[0]
        fig = pl.velocity_phase(ldata_after_velocity, feature, level=level, show=False)
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_two_features(self, ldata_after_velocity):
        features = list(ldata_after_velocity.mod["gene"].var_names[:2])
        fig = pl.velocity_phase(ldata_after_velocity, features, level="gene", show=False)
        assert len(fig.axes) >= 2

    @pytest.mark.parametrize(("feature", "match"), [
        ("not_a_gene", "not in"), ([], None), ])
    def test_bad_features_raise(self, ldata_after_velocity, feature, match):
        with pytest.raises(ValueError, match=match):
            pl.velocity_phase(ldata_after_velocity, feature, level="gene", show=False)
