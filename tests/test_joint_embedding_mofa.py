"""Tests for :func:`sclr.tl.joint_embedding` MOFA path.

Skipped wholesale when :mod:`mofapy2` is not installed (the
``[mofa]`` extras). When available, covers:

1. Shape contract — Z is ``(n_obs, n_active_factors)`` and ARD prunes
   ``n_components`` down when factors are dead.
2. ``uns[key_added]`` carries the loadings ``W`` (per modality),
   variance-explained tables, and provenance.
3. Per-modality ``likelihoods`` resolves through all four input forms
   (None / str / Sequence / Mapping); validates wrong inputs.
4. Low-rank recovery — on synthetic data with a known shared latent
   structure, MOFA's Z separates the ground-truth groups markedly
   better than chance.
5. NaN handling — passing a PSI-style matrix with NaN does NOT crash
   (mofapy2 handles missing data natively).
6. ``method='concat_pca'`` rejects ``likelihoods`` (it is MOFA-only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

mofapy2 = pytest.importorskip("mofapy2")

import sclr.tl as tl  # noqa: E402
from sclr import LongData  # noqa: E402
from sclr._exceptions import ValidationError  # noqa: E402
from sclr.tl.embed import _resolve_likelihoods  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ad(prefix: str, n_cells: int, n_feat: int, X: np.ndarray) -> AnnData:
    return AnnData(
        X=sp.csr_matrix(X.astype(np.float32)),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"{prefix}{i}" for i in range(n_feat)]),
    )


def _make_transcript(
    n_cells: int,
    *,
    rng: np.random.Generator,
    Z: np.ndarray | None = None,
    poisson: bool = False,
) -> AnnData:
    """Build a minimal valid transcript AnnData (required by LongData).
    When ``Z`` is given and ``poisson=True``, the transcript counts are
    driven by ``Z`` so the modality carries the shared latent signal."""
    if Z is not None and poisson:
        r_true = Z.shape[1]
        W_t = rng.normal(size=(15, r_true)) * 0.3
        lam = np.exp(Z @ W_t.T + 1.0)
        X_t = rng.poisson(lam).astype(np.float32)
    else:
        X_t = rng.poisson(2.0, size=(n_cells, 15)).astype(np.float32)
    return AnnData(
        X=sp.csr_matrix(X_t),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(
            {"gene_id": [f"g{i % 5}" for i in range(15)]},
            index=[f"t{i}" for i in range(15)],
        ),
    )


def _synthetic_ldata(
    *,
    n_cells: int = 100,
    r_true: int = 3,
    seed: int = 0,
    add_count: bool = True,
):
    """Return (LongData, ground-truth Z) where ``gene`` and ``gene_sr``
    share a common low-rank latent structure. The required
    ``transcript`` modality is always present; when ``add_count=True``
    its Poisson counts are driven by the same Z, otherwise it carries
    unrelated background noise."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n_cells, r_true))
    W_g = rng.normal(size=(25, r_true))
    X_g = Z @ W_g.T + 0.1 * rng.normal(size=(n_cells, 25))
    W_s = rng.normal(size=(20, r_true))
    X_s = Z @ W_s.T + 0.1 * rng.normal(size=(n_cells, 20))
    mods = {
        "gene": _make_ad("g", n_cells, 25, X_g),
        "gene_sr": _make_ad("s", n_cells, 20, X_s),
        "transcript": _make_transcript(
            n_cells, rng=rng,
            Z=Z if add_count else None,
            poisson=add_count,
        ),
    }
    return LongData(mods), Z


# ---------------------------------------------------------------------------
# 1. Shape + provenance contract
# ---------------------------------------------------------------------------


class TestMofaShapeContract:
    def test_z_shape_and_uns_populated(self):
        ld, _ = _synthetic_ldata(n_cells=80, r_true=3, seed=0, add_count=False)
        tl.joint_embedding(ld, modalities=["gene", "gene_sr"],
                           method="mofa", n_components=8)
        Z = ld.obsm["X_joint"]
        assert Z.shape[0] == ld.n_obs
        assert 1 <= Z.shape[1] <= 8  # ARD may prune
        # uns block
        meta = ld.uns["X_joint"]
        assert meta["method"] == "mofa"
        assert meta["modalities"] == ["gene", "gene_sr"]
        assert meta["n_factors_active"] == Z.shape[1]
        assert meta["n_factors_requested"] == 8
        # W per modality, aligned with factors
        assert set(meta["W"].keys()) == {"gene", "gene_sr"}
        assert meta["W"]["gene"].shape == (25, Z.shape[1])
        assert meta["W"]["gene_sr"].shape == (20, Z.shape[1])
        # r2_total ∈ [0,1] for both modalities
        for m in ("gene", "gene_sr"):
            assert 0.0 <= meta["r2_total"][m] <= 1.0
            assert meta["r2_per_factor"][m].shape == (Z.shape[1],)
            assert np.all(meta["r2_per_factor"][m] >= 0.0)

    def test_z_also_mirrored_on_gene_modality(self):
        ld, _ = _synthetic_ldata(n_cells=60, r_true=2, seed=1, add_count=False)
        tl.joint_embedding(ld, modalities=["gene", "gene_sr"],
                           method="mofa", n_components=4)
        np.testing.assert_array_equal(
            ld.obsm["X_joint"], ld.gene.obsm["X_joint"],
        )

    def test_provenance_records_params(self):
        ld, _ = _synthetic_ldata(n_cells=60, r_true=2, seed=2, add_count=False)
        tl.joint_embedding(ld, modalities=["gene", "gene_sr"],
                           method="mofa", n_components=4)
        params = ld.uns["X_joint"]["params"]
        assert params["spikeslab_weights"] is True
        assert params["ard_factors"] is True
        assert params["ard_weights"] is True
        assert isinstance(params["mofapy2_version"], str)


# ---------------------------------------------------------------------------
# 2. Per-modality likelihoods — resolve helper
# ---------------------------------------------------------------------------


class TestResolveLikelihoods:
    def test_none_defaults_to_gaussian(self):
        assert _resolve_likelihoods(["gene", "gene_sr"], None) == ["gaussian"] * 2

    def test_str_broadcasts(self):
        assert _resolve_likelihoods(["a", "b", "c"], "poisson") == ["poisson"] * 3

    def test_sequence_aligns(self):
        out = _resolve_likelihoods(["a", "b"], ["gaussian", "poisson"])
        assert out == ["gaussian", "poisson"]

    def test_mapping_keyed_by_modality(self):
        out = _resolve_likelihoods(
            ["gene", "tx", "psi"],
            {"tx": "poisson"},  # gene/psi default to gaussian
        )
        assert out == ["gaussian", "poisson", "gaussian"]

    def test_rejects_unknown_value(self):
        with pytest.raises(ValidationError, match="not in"):
            _resolve_likelihoods(["a"], "garbage")

    def test_rejects_mapping_unknown_modality(self):
        with pytest.raises(ValidationError, match="unknown modality"):
            _resolve_likelihoods(["gene"], {"no_such": "gaussian"})

    def test_rejects_sequence_length_mismatch(self):
        with pytest.raises(ValidationError, match="length"):
            _resolve_likelihoods(["a", "b"], ["gaussian"])


# ---------------------------------------------------------------------------
# 3. Per-modality dispatch reaches mofapy2 (Poisson improves count fit)
# ---------------------------------------------------------------------------


class TestPerModalityDispatch:
    def test_poisson_beats_gaussian_on_counts(self):
        """Counts modelled with Poisson likelihood must achieve higher
        ``r2_total`` than the same counts modelled as Gaussian — this
        is the whole point of supporting per-modality likelihoods.
        We compare on the *count* modality (transcript)."""
        ld_g, _ = _synthetic_ldata(n_cells=80, r_true=3, seed=10,
                                    add_count=True)
        ld_p, _ = _synthetic_ldata(n_cells=80, r_true=3, seed=10,
                                    add_count=True)
        tl.joint_embedding(
            ld_g, modalities=["gene", "transcript"],
            method="mofa", n_components=5,
            likelihoods={"gene": "gaussian", "transcript": "gaussian"},
        )
        tl.joint_embedding(
            ld_p, modalities=["gene", "transcript"],
            method="mofa", n_components=5,
            likelihoods={"gene": "gaussian", "transcript": "poisson"},
        )
        r2_g = ld_g.uns["X_joint"]["r2_total"]["transcript"]
        r2_p = ld_p.uns["X_joint"]["r2_total"]["transcript"]
        assert r2_p > r2_g, (
            f"Poisson likelihood r2 ({r2_p:.3f}) did not beat Gaussian "
            f"({r2_g:.3f}) on transcript counts."
        )

    def test_likelihoods_written_to_uns(self):
        ld, _ = _synthetic_ldata(n_cells=60, r_true=2, seed=11,
                                  add_count=True)
        tl.joint_embedding(
            ld, modalities=["gene", "transcript"], method="mofa",
            n_components=4,
            likelihoods=["gaussian", "poisson"],
        )
        assert ld.uns["X_joint"]["likelihoods"] == ["gaussian", "poisson"]


# ---------------------------------------------------------------------------
# 4. NaN handling — PSI-style modality with missing entries
# ---------------------------------------------------------------------------


class TestNaNHandling:
    def test_psi_with_nan_does_not_crash(self):
        """mofapy2 handles NaN natively (auto-skip in ELBO). We must
        not ``nan_to_num`` before passing data in — that would defeat
        the whole reason to use MOFA over ``concat_pca``. Test data
        carries a shared low-rank signal so ARD does not prune
        everything; scattered NaNs verify the missing-data path."""
        rng = np.random.default_rng(0)
        n = 80
        r_true = 3
        Z_true = rng.normal(size=(n, r_true))
        W_g = rng.normal(size=(20, r_true))
        X_g = Z_true @ W_g.T + 0.1 * rng.normal(size=(n, 20))
        gene = _make_ad("g", n, 20, X_g)
        # Shared latent structure projected into PSI space, scattered NaN
        W_e = rng.normal(size=(15, r_true))
        X_e = (Z_true @ W_e.T + 0.1 * rng.normal(size=(n, 15))).astype(np.float32)
        X_e[rng.random(X_e.shape) < 0.20] = np.nan
        event = AnnData(
            X=X_e, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
            var=pd.DataFrame(index=[f"e{i}" for i in range(15)]),
        )
        tx = _make_transcript(n, rng=rng)
        ld = LongData({"gene": gene, "transcript": tx, "event": event})
        tl.joint_embedding(
            ld, modalities=["gene", "event"], method="mofa",
            n_components=5,
        )
        Z = ld.obsm["X_joint"]
        assert Z.shape[0] == ld.n_obs
        assert np.isfinite(Z).all(), "Z must not contain NaN/inf"
        # The NaN-bearing modality must still get a loading matrix back
        assert ld.uns["X_joint"]["W"]["event"].shape[0] == 15

    def test_no_structure_raises_clean_error(self):
        """If ARD prunes every factor (pure noise across modalities)
        mofapy2 would normally ``sys.exit()`` mid-call. We must
        convert that to a catchable RuntimeError so downstream code
        does not get killed."""
        rng = np.random.default_rng(0)
        n = 40
        gene = _make_ad("g", n, 20, rng.normal(size=(n, 20)))
        sr = _make_ad("s", n, 15, rng.normal(size=(n, 15)))
        tx = _make_transcript(n, rng=rng)
        ld = LongData({"gene": gene, "gene_sr": sr, "transcript": tx})
        with pytest.raises(RuntimeError, match="all factors pruned"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"], method="mofa",
                n_components=5,
            )


# ---------------------------------------------------------------------------
# 5. Low-rank recovery — Z separates clusters better than chance
# ---------------------------------------------------------------------------


class TestLowRankRecovery:
    def test_z_clusters_match_ground_truth(self):
        """Synthesize cells from 4 groups, each driven by a different
        latent code shared across two modalities. MOFA's Z must let
        KMeans recover the labels with ARI well above chance."""
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        rng = np.random.default_rng(0)
        per = 25
        groups = 4
        n = per * groups
        labels = np.repeat(np.arange(groups), per)
        # Build a (groups × r) "code" matrix; each cell gets its group's
        # row + small noise
        r_true = 3
        codes = rng.normal(size=(groups, r_true)) * 2.0
        Z = codes[labels] + 0.2 * rng.normal(size=(n, r_true))
        W_g = rng.normal(size=(25, r_true))
        W_s = rng.normal(size=(20, r_true))
        X_g = Z @ W_g.T + 0.1 * rng.normal(size=(n, 25))
        X_s = Z @ W_s.T + 0.1 * rng.normal(size=(n, 20))
        ld = LongData({
            "gene": _make_ad("g", n, 25, X_g),
            "gene_sr": _make_ad("s", n, 20, X_s),
            "transcript": _make_transcript(n, rng=rng),
        })
        tl.joint_embedding(
            ld, modalities=["gene", "gene_sr"],
            method="mofa", n_components=5,
        )
        preds = KMeans(n_clusters=groups, n_init=10,
                       random_state=0).fit_predict(ld.obsm["X_joint"])
        ari = adjusted_rand_score(labels, preds)
        assert ari > 0.8, f"ARI {ari:.3f} below threshold 0.8"


# ---------------------------------------------------------------------------
# 6. Cross-method guards
# ---------------------------------------------------------------------------


class TestCrossMethodGuards:
    def test_concat_pca_rejects_likelihoods(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=3,
                                  add_count=False)
        with pytest.raises(ValidationError, match="MOFA-only"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"],
                method="concat_pca", likelihoods="gaussian",
            )

    def test_unknown_likelihood_raises(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=4,
                                  add_count=False)
        with pytest.raises(ValidationError, match="not in"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"],
                method="mofa", likelihoods="negative_binomial",
            )

    def test_missing_layer_raises(self):
        ld, _ = _synthetic_ldata(n_cells=40, r_true=2, seed=5,
                                  add_count=False)
        with pytest.raises(ValidationError, match="layer"):
            tl.joint_embedding(
                ld, modalities=["gene", "gene_sr"],
                method="mofa", layer="no_such_layer",
            )
