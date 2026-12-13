"""Cross-modality joint embedding: concatenated PCA or MOFA+."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from lrdata import LongData

from sclr._resolvers import dense_matrix, require_layer

JointEmbeddingMethod = Literal["concat_pca", "mofa"]
MofaLikelihood = Literal["gaussian", "poisson", "bernoulli"]


def joint_embedding(
    ldata: LongData,
    *,
    modalities: Sequence[str] = ("gene", "event"),
    method: JointEmbeddingMethod = "concat_pca",
    n_components: int = 30,
    layer: str | None = None,
    likelihoods: Mapping[str, MofaLikelihood] | None = None,
    key_added: str = "X_joint",
    copy: bool = False,
) -> LongData | None:
    """Embed cells jointly across modalities.

    Parameters
    ----------
    ldata
        Container holding every modality in ``modalities``.
    modalities
        Modalities to combine.
    method
        ``"concat_pca"``: z-score each feature over its observed entries,
        set missing entries to 0 and run PCA on the concatenation.
        ``"mofa"``: MOFA+ (Argelaguet et al. 2020) via :mod:`mofapy2`,
        which models missing entries instead of imputing them.
    n_components
        Dimensionality; an upper bound for MOFA, whose ARD prunes unused
        factors.
    layer
        Layer read from every modality (``None``: ``.X``).
    likelihoods
        MOFA only: modality -> ``"gaussian"`` | ``"poisson"`` |
        ``"bernoulli"``; unnamed modalities are Gaussian.
    key_added
        ``obsm`` key for the embedding.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    Writes ``ldata.obsm[key_added]`` (mirrored onto ``mod["gene"].obsm``)
    and ``ldata.uns[key_added]`` with ``method``, ``modalities`` and
    ``params``; MOFA adds ``W`` (loadings per modality), ``r2_total`` and
    ``r2_per_factor`` (variance explained per modality). Returns the
    container when ``copy=True``.
    """
    if copy:
        ldata = ldata.copy()
    gene_ad = ldata.require("gene")
    mats = {m: _dense(ldata.require(m), layer, modality=m) for m in modalities}

    if method == "concat_pca":
        if likelihoods is not None:
            msg = "likelihoods applies to method='mofa' only"
            raise ValueError(msg)
        emb = _concat_pca(ldata, mats, n_components, layer, key_added)
    elif method == "mofa":
        unknown = sorted(set((likelihoods or {}).values()) - set(MofaLikelihood.__args__))
        if unknown:
            msg = f"likelihoods {unknown} are not among {list(MofaLikelihood.__args__)}"
            raise ValueError(msg)
        emb = _mofa(ldata, mats, n_components, layer, likelihoods, key_added)
    else:
        msg = f"method={method!r}; expected 'concat_pca' or 'mofa'"
        raise ValueError(msg)

    ldata.obsm[key_added] = emb
    gene_ad.obsm[key_added] = emb
    return ldata if copy else None


def _dense(ad, layer: str | None, *, modality: str) -> np.ndarray:
    return dense_matrix(require_layer(ad, layer, modality=modality))


def _zscore_observed(X: np.ndarray) -> np.ndarray:
    """Per-feature z-score over observed entries; NaN becomes 0 (the mean)."""
    observed = ~np.isnan(X)
    denom = np.maximum(observed.sum(axis=0), 1)
    mean = np.where(observed, X, 0.0).sum(axis=0) / denom
    std = np.sqrt(np.where(observed, (X - mean) ** 2, 0.0).sum(axis=0) / denom)
    std = np.where(std > 0, std, 1.0)
    return np.where(observed, (X - mean) / std, 0.0).astype(np.float32)


def _concat_pca(
    ldata: LongData,
    mats: Mapping[str, np.ndarray],
    n_components: int,
    layer: str | None,
    key_added: str,
) -> np.ndarray:
    import scanpy as sc

    concat = np.hstack([_zscore_observed(X) for X in mats.values()])
    n_comp = min(n_components, concat.shape[1] - 1, concat.shape[0] - 1)
    ldata.uns[key_added] = {
        "method": "concat_pca",
        "modalities": list(mats),
        "params": {"layer": layer, "n_components": int(n_comp)},
    }
    return np.asarray(sc.tl.pca(concat, n_comps=n_comp), dtype=np.float32)


def _mofa(
    ldata: LongData,
    mats: Mapping[str, np.ndarray],
    n_components: int,
    layer: str | None,
    likelihoods: Mapping[str, str] | None,
    key_added: str,
) -> np.ndarray:
    try:
        from mofapy2.run.entry_point import entry_point
    except ImportError as e:
        msg = "method='mofa' needs mofapy2: pip install sclr[mofa]"
        raise ImportError(msg) from e

    modalities = list(mats)
    likelihoods = dict(likelihoods or {})
    unknown = set(likelihoods) - set(modalities)
    if unknown:
        msg = f"likelihoods names unknown modalities {sorted(unknown)!r}"
        raise ValueError(msg)
    lk = [likelihoods.get(m, "gaussian") for m in modalities]
    n_factors = min(int(n_components), ldata.n_obs - 1)

    ep = entry_point()
    ep.set_data_options(scale_views=False, center_groups=True)
    ep.set_data_matrix(
        [[X.astype(np.float64)] for X in mats.values()],
        likelihoods=lk,
        views_names=modalities,
        samples_names=[list(ldata.obs_names)],
        features_names=[list(ldata.require(m).var_names) for m in modalities],
    )
    ep.set_model_options(
        factors=n_factors, spikeslab_weights=True, ard_factors=True, ard_weights=True,
    )
    ep.set_train_options(
        iter=1000, convergence_mode="fast", startELBO=1, freqELBO=5,
        dropR2=0.001, gpu_mode=False, verbose=False, seed=0,
    )
    ep.build()
    try:
        with warnings.catch_warnings():
            # The spike-and-slab ELBO evaluates S*log(S) at S in {0, 1}.
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            ep.run()
    except SystemExit as e:
        msg = (
            "mofapy2 aborted training: all factors pruned by ARD (no shared "
            "latent structure across the chosen modalities)"
        )
        raise RuntimeError(msg) from e

    nodes = ep.model.getNodes()
    Z = np.asarray(nodes["Z"].getExpectation(), dtype=np.float32)
    W = nodes["W"].getExpectation()
    r2_total = ep.model.calculate_variance_explained(total=True)[0]
    r2_per_factor = ep.model.calculate_variance_explained()[0]
    ldata.uns[key_added] = {
        "method": "mofa",
        "modalities": modalities,
        "params": {"layer": layer, "n_components": int(n_factors), "likelihoods": lk},
        "W": {m: np.asarray(W[i], dtype=np.float32) for i, m in enumerate(modalities)},
        "r2_total": {m: float(r2_total[i]) for i, m in enumerate(modalities)},
        "r2_per_factor": {m: np.asarray(r2_per_factor[i]) for i, m in enumerate(modalities)},
    }
    return Z
