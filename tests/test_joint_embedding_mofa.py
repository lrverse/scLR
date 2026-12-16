"""Tests for the MOFA path of :func:`sclr.tl.joint_embedding`; skipped without :mod:`mofapy2`."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

mofapy2 = pytest.importorskip("mofapy2")

from sclr import (
    LongData,
    tl,
)


def _make_ad(prefix: str, n_cells: int, n_feat: int, X: np.ndarray) -> AnnData:
    return AnnData(
        X=sp.csr_matrix(X.astype(np.float32)),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"{prefix}{i}" for i in range(n_feat)]),
    )


def _make_transcript(n_cells, *, rng, Z=None, poisson=False) -> AnnData:
    if Z is not None and poisson:
        W_t = rng.normal(size=(15, Z.shape[1])) * 0.3
        X_t = rng.poisson(np.exp(Z @ W_t.T + 1.0)).astype(np.float32)
    else:
        X_t = rng.poisson(2.0, size=(n_cells, 15)).astype(np.float32)
    return AnnData(
        X=sp.csr_matrix(X_t),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame({"gene_id": [f"g{i % 5}" for i in range(15)]},
                         index=[f"t{i}" for i in range(15)]),
    )


def _synthetic_ldata(*, n_cells=100, r_true=3, seed=0, add_count=True):
    """Build modalities sharing a low-rank latent Z.

    ``gene`` and ``gene_sr`` share Z; ``transcript`` counts follow it too
    when ``add_count``.
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n_cells, r_true))
    X_g = Z @ rng.normal(size=(25, r_true)).T + 0.1 * rng.normal(size=(n_cells, 25))
    X_s = Z @ rng.normal(size=(20, r_true)).T + 0.1 * rng.normal(size=(n_cells, 20))
    mods = {
        "gene": _make_ad("g", n_cells, 25, X_g),
        "gene_sr": _make_ad("s", n_cells, 20, X_s),
        "transcript": _make_transcript(
            n_cells, rng=rng, Z=Z if add_count else None, poisson=add_count,
        ),
    }
    return LongData(mods), Z


class TestMofaContract:
    def test_z_shape_and_uns(self):
        ld, _ = _synthetic_ldata(n_cells=80, r_true=3, seed=0, add_count=False)
        tl.joint_embedding(ld, modalities=["gene", "gene_sr"], method="mofa", n_components=8)
        Z = ld.obsm["X_joint"]
        assert Z.shape[0] == ld.n_obs
        assert 1 <= Z.shape[1] <= 8
        meta = ld.uns["X_joint"]
        assert meta["method"] == "mofa"
        assert meta["modalities"] == ["gene", "gene_sr"]
        assert meta["params"]["likelihoods"] == ["gaussian", "gaussian"]
        assert meta["W"]["gene"].shape == (25, Z.shape[1])
        assert meta["W"]["gene_sr"].shape == (20, Z.shape[1])
        for m in ("gene", "gene_sr"):
            assert meta["r2_total"][m] <= 1.0
            assert meta["r2_per_factor"][m].shape == (Z.shape[1],)
        np.testing.assert_array_equal(Z, ld.mod["gene"].obsm["X_joint"])


class TestLikelihoods:
    def test_poisson_beats_gaussian_on_counts(self):
        ld_g, _ = _synthetic_ldata(n_cells=80, r_true=3, seed=10, add_count=True)
        ld_p, _ = _synthetic_ldata(n_cells=80, r_true=3, seed=10, add_count=True)
        tl.joint_embedding(
            ld_g, modalities=["gene", "transcript"], method="mofa", n_components=5,
            likelihoods={"gene": "gaussian", "transcript": "gaussian"},
        )
        tl.joint_embedding(
            ld_p, modalities=["gene", "transcript"], method="mofa", n_components=5,
            likelihoods={"gene": "gaussian", "transcript": "poisson"},
        )
        assert ld_p.uns["X_joint"]["r2_total"]["transcript"] > ld_g.uns["X_joint"]["r2_total"]["transcript"]

    def test_unnamed_modalities_default_to_gaussian(self):
        ld, _ = _synthetic_ldata(n_cells=60, r_true=2, seed=11, add_count=True)
        tl.joint_embedding(
            ld, modalities=["gene", "transcript"], method="mofa", n_components=4,
            likelihoods={"transcript": "poisson"},
        )
        assert ld.uns["X_joint"]["params"]["likelihoods"] == ["gaussian", "poisson"]

    def test_unknown_modality_key_raises(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=4, add_count=False)
        with pytest.raises(ValueError, match="unknown"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"], method="mofa",
                likelihoods={"no_such": "gaussian"},
            )

    def test_unknown_likelihood_raises(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=4, add_count=False)
        with pytest.raises(ValueError, match="not among"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"], method="mofa",
                likelihoods={"gene": "negative_binomial"},
            )


class TestNaNHandling:
    def test_psi_with_nan_does_not_crash(self):
        rng = np.random.default_rng(0)
        n, r_true = 80, 3
        Z_true = rng.normal(size=(n, r_true))
        X_g = Z_true @ rng.normal(size=(20, r_true)).T + 0.1 * rng.normal(size=(n, 20))
        X_e = (Z_true @ rng.normal(size=(15, r_true)).T + 0.1 * rng.normal(size=(n, 15))).astype(np.float32)
        X_e[rng.random(X_e.shape) < 0.20] = np.nan
        event = AnnData(
            X=X_e, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
            var=pd.DataFrame(index=[f"e{i}" for i in range(15)]),
        )
        ld = LongData({
            "gene": _make_ad("g", n, 20, X_g),
            "transcript": _make_transcript(n, rng=rng),
            "event": event,
        })
        tl.joint_embedding(ld, modalities=["gene", "event"], method="mofa", n_components=5)
        Z = ld.obsm["X_joint"]
        assert Z.shape[0] == ld.n_obs
        assert np.isfinite(Z).all()
        assert ld.uns["X_joint"]["W"]["event"].shape[0] == 15

    def test_no_structure_raises_clean_error(self):
        rng = np.random.default_rng(0)
        n = 40
        ld = LongData({
            "gene": _make_ad("g", n, 20, rng.normal(size=(n, 20))),
            "gene_sr": _make_ad("s", n, 15, rng.normal(size=(n, 15))),
            "transcript": _make_transcript(n, rng=rng),
        })
        with pytest.raises(RuntimeError, match="pruned"):
            tl.joint_embedding(ld, modalities=["gene", "gene_sr"], method="mofa", n_components=5)


class TestLowRankRecovery:
    def test_z_clusters_match_ground_truth(self):
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        rng = np.random.default_rng(0)
        per, groups, r_true = 25, 4, 3
        n = per * groups
        labels = np.repeat(np.arange(groups), per)
        codes = rng.normal(size=(groups, r_true)) * 2.0
        Z = codes[labels] + 0.2 * rng.normal(size=(n, r_true))
        X_g = Z @ rng.normal(size=(25, r_true)).T + 0.1 * rng.normal(size=(n, 25))
        X_s = Z @ rng.normal(size=(20, r_true)).T + 0.1 * rng.normal(size=(n, 20))
        ld = LongData({
            "gene": _make_ad("g", n, 25, X_g),
            "gene_sr": _make_ad("s", n, 20, X_s),
            "transcript": _make_transcript(n, rng=rng),
        })
        tl.joint_embedding(ld, modalities=["gene", "gene_sr"], method="mofa", n_components=5)
        preds = KMeans(n_clusters=groups, n_init=10, random_state=0).fit_predict(ld.obsm["X_joint"])
        assert adjusted_rand_score(labels, preds) > 0.8


class TestCrossMethodGuards:
    def test_concat_pca_rejects_likelihoods(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=3, add_count=False)
        with pytest.raises(ValueError, match="likelihoods"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"], method="concat_pca",
                likelihoods={"gene": "gaussian"},
            )

    def test_unknown_method_raises(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=3, add_count=False)
        with pytest.raises(ValueError, match="method"):
            tl.joint_embedding(ld, modalities=["gene", "gene_sr"], method="wnn")

    def test_missing_layer_raises(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=5, add_count=False)
        with pytest.raises(ValueError, match="no_such_layer"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"], method="mofa", layer="no_such_layer",
            )

    def test_concat_pca_writes_x_joint(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=3, add_count=False)
        tl.joint_embedding(ld, modalities=("gene", "gene_sr"), method="concat_pca", n_components=5)
        assert "X_joint" in ld.obsm
        assert ld.obsm["X_joint"].shape == (40, 5)

    def test_missing_modality_raises(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=3, add_count=False)
        with pytest.raises(ValueError, match="modality 'transcript_imputed' not present"):
            tl.joint_embedding(
                ld, modalities=("gene", "transcript_imputed"), method="concat_pca",
            )

    def test_mofa_without_mofapy2_raises_pointing_at_extras(self, monkeypatch):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=3, add_count=False)
        monkeypatch.setitem(sys.modules, "mofapy2.run.entry_point", None)
        with pytest.raises(ImportError, match=r"sclr-python\[mofa\]"):
            tl.joint_embedding(ld, modalities=("gene", "gene_sr"), method="mofa")
