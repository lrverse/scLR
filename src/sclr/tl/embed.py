"""Cross-modality joint embedding: concatenated PCA or MOFA+."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import scipy.sparse as sp
from lrdata import LongData
from scipy.sparse.linalg import LinearOperator, svds

from sclr._resolvers import dense_matrix, require_layer
from sclr.pp._mudata_utils import safe_copy

__all__ = ["joint_embedding"]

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
        set missing entries to 0 and run PCA on the concatenation (sparse
        NaN-free modalities are standardized matrix-free without densifying).
        ``"mofa"``: MOFA+ (Argelaguet et al. 2020) via :mod:`mofapy2`,
        which models missing entries instead of imputing them.
    n_components
        Dimensionality (>= 1); an upper bound for MOFA, whose ARD prunes
        unused factors.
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
    if isinstance(modalities, str):
        msg = f"modalities must be a sequence of modality names, not a string ({modalities!r})."
        raise ValueError(msg)
    mod_list = list(modalities)
    if not mod_list:
        msg = "modalities must be non-empty."
        raise ValueError(msg)
    if len(set(mod_list)) != len(mod_list):
        msg = f"modalities must be distinct, got {mod_list!r}"
        raise ValueError(msg)
    if int(n_components) < 1:
        msg = f"n_components must be >= 1, got {n_components}"
        raise ValueError(msg)
    if key_added in ldata.mod:
        msg = f"key_added={key_added!r} collides with a modality name in ldata.mod; choose a different key_added."
        raise ValueError(msg)

    if method == "concat_pca":
        if likelihoods is not None:
            msg = "likelihoods applies to method='mofa' only"
            raise ValueError(msg)
    elif method == "mofa":
        lk_map = dict(likelihoods or {})
        unknown_mods = set(lk_map) - set(mod_list)
        if unknown_mods:
            msg = f"likelihoods names unknown modalities {sorted(unknown_mods)!r}"
            raise ValueError(msg)
        unknown_lk = sorted(set(lk_map.values()) - set(MofaLikelihood.__args__))
        if unknown_lk:
            msg = f"likelihoods {unknown_lk} are not among {list(MofaLikelihood.__args__)}"
            raise ValueError(msg)
    else:
        msg = f"method={method!r}; expected 'concat_pca' or 'mofa'"
        raise ValueError(msg)

    gene_ad = ldata.require("gene")
    if not gene_ad.obs_names.equals(ldata.obs_names):
        msg = (
            "mod['gene'].obs_names does not match ldata.obs_names; "
            "align modalities before running tl.joint_embedding."
        )
        raise ValueError(msg)

    raw_mats: dict[str, object] = {}
    for m in mod_list:
        ad = ldata.require(m)
        if not ad.obs_names.equals(ldata.obs_names):
            msg = (
                f"mod[{m!r}].obs_names does not match ldata.obs_names; "
                "align modalities before running tl.joint_embedding."
            )
            raise ValueError(msg)
        raw_mats[m] = require_layer(ad, layer, modality=m)

    if ldata.n_obs < 2:
        msg = f"joint_embedding requires at least 2 cells, got {ldata.n_obs}."
        raise ValueError(msg)

    if method == "concat_pca":
        emb, meta = _concat_pca(raw_mats, int(n_components), layer)
    else:
        emb, meta = _mofa(ldata, raw_mats, int(n_components), layer, likelihoods)

    target_ld = safe_copy(ldata) if copy else ldata
    target_ld.uns[key_added] = meta
    target_ld.obsm[key_added] = emb
    target_ld.require("gene").obsm[key_added] = emb.copy()
    return target_ld if copy else None


def _zscore_observed(X: np.ndarray) -> np.ndarray:
    """Per-feature z-score over observed entries; NaN becomes 0 (the mean)."""
    if np.isinf(X).any():
        msg = "joint_embedding input contains infinite values."
        raise ValueError(msg)
    X64 = np.asarray(X, dtype=np.float64)
    observed = ~np.isnan(X64)
    denom = np.maximum(observed.sum(axis=0), 1)
    mean = np.where(observed, X64, 0.0).sum(axis=0) / denom
    out = np.where(observed, X64 - mean, 0.0)
    std = np.sqrt(np.einsum("ij,ij->j", out, out) / denom)
    inv_std = np.divide(1.0, std, out=np.zeros_like(std), where=std > 0.0)
    out *= inv_std
    return out.astype(np.float32)


def _prepare_sparse_block(X_csr: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Precompute O(nnz) exact two-pass standardization stats for a NaN-free CSR block."""
    if np.isinf(X_csr.data).any():
        msg = "joint_embedding input contains infinite values."
        raise ValueError(msg)
    n_obs, n_vars = X_csr.shape
    data64 = X_csr.data.astype(np.float64, copy=False)
    mean = np.bincount(X_csr.indices, weights=data64, minlength=n_vars) / n_obs
    nz_cnt = np.bincount(X_csr.indices, minlength=n_vars)
    diff_nz = data64 - mean[X_csr.indices]
    var = (
        np.bincount(X_csr.indices, weights=diff_nz * diff_nz, minlength=n_vars)
        + (n_obs - nz_cnt) * (mean * mean)
    ) / n_obs
    std = np.sqrt(var)
    inv_std = np.divide(1.0, std, out=np.zeros_like(std), where=std > 0.0)
    return X_csr, mean, inv_std


def _svd_flip(U: np.ndarray) -> np.ndarray:
    """Deterministic sign convention: largest-magnitude entry per column is positive."""
    if U.shape[1] == 0:
        return U
    max_rows = np.argmax(np.abs(U), axis=0)
    signs = np.sign(U[max_rows, np.arange(U.shape[1])])
    signs[signs == 0.0] = 1.0
    return U * signs


def _concat_pca(
    raw_mats: Mapping[str, object],
    n_components: int,
    layer: str | None,
) -> tuple[np.ndarray, dict]:
    n_obs = next(iter(raw_mats.values())).shape[0]
    total_vars = sum(X.shape[1] for X in raw_mats.values())
    if total_vars < 2:
        msg = f"concat_pca requires at least 2 total features across modalities, got {total_vars}."
        raise ValueError(msg)
    n_comp = min(n_components, total_vars - 1, n_obs - 1)

    blocks: list[tuple[str, object]] = []
    has_sparse = False
    for raw in raw_mats.values():
        X = raw.to_memory() if hasattr(raw, "to_memory") else raw
        if sp.issparse(X):
            X_csr = X.tocsr()
            if np.isnan(X_csr.data).any():
                blocks.append(("dense", _zscore_observed(X_csr.toarray())))
            else:
                blocks.append(("sparse", _prepare_sparse_block(X_csr)))
                has_sparse = True
        else:
            blocks.append(("dense", _zscore_observed(np.asarray(X))))

    if not has_sparse:
        import scanpy as sc

        concat = np.hstack([b for _, b in blocks])
        emb = np.asarray(sc.tl.pca(concat, n_comps=n_comp), dtype=np.float32)
    else:
        offsets: list[tuple[int, int]] = []
        pos = 0
        for kind, b in blocks:
            width = b[0].shape[1] if kind == "sparse" else b.shape[1]
            offsets.append((pos, pos + width))
            pos += width

        def _matvec(v: np.ndarray) -> np.ndarray:
            v = np.asarray(v, dtype=np.float64).ravel()
            out = np.zeros(n_obs, dtype=np.float64)
            for (kind, b), (lo, hi) in zip(blocks, offsets, strict=True):
                vb = v[lo:hi]
                if kind == "sparse":
                    X_csr, mean, inv_std = b
                    w = vb * inv_std
                    out += np.asarray(X_csr @ w, dtype=np.float64).ravel() - float(mean @ w)
                else:
                    out += b @ vb
            return out

        def _rmatvec(u: np.ndarray) -> np.ndarray:
            u = np.asarray(u, dtype=np.float64).ravel()
            u_sum = float(u.sum())
            out = np.empty(total_vars, dtype=np.float64)
            for (kind, b), (lo, hi) in zip(blocks, offsets, strict=True):
                if kind == "sparse":
                    X_csr, mean, inv_std = b
                    out[lo:hi] = (np.asarray(X_csr.T @ u, dtype=np.float64).ravel() - mean * u_sum) * inv_std
                else:
                    out[lo:hi] = b.T @ u
            return out

        op = LinearOperator(
            shape=(n_obs, total_vars),
            matvec=_matvec,
            rmatvec=_rmatvec,
            dtype=np.float64,
        )
        v0 = np.random.default_rng(0).standard_normal(min(n_obs, total_vars))
        U, s, _ = svds(op, k=n_comp, v0=v0)
        order = np.argsort(s)[::-1]
        U = _svd_flip(U[:, order])
        emb = (U * s[order]).astype(np.float32)

    meta = {
        "method": "concat_pca",
        "modalities": list(raw_mats),
        "params": {"layer": layer, "n_components": int(n_comp)},
    }
    return emb, meta


def _mofa(
    ldata: LongData,
    raw_mats: Mapping[str, object],
    n_components: int,
    layer: str | None,
    likelihoods: Mapping[str, str] | None,
) -> tuple[np.ndarray, dict]:
    try:
        from mofapy2.run.entry_point import entry_point
    except ImportError as e:
        msg = "method='mofa' needs mofapy2: pip install sclr[mofa]"
        raise ImportError(msg) from e

    modalities = list(raw_mats)
    lk_map = dict(likelihoods or {})
    lk = [lk_map.get(m, "gaussian") for m in modalities]
    n_factors = min(int(n_components), ldata.n_obs - 1)

    mats = []
    for m in modalities:
        arr = dense_matrix(raw_mats[m]).astype(np.float64, copy=False)
        if np.isinf(arr).any():
            msg = f"mod[{m!r}] contains infinite values."
            raise ValueError(msg)
        mats.append([arr])

    # Namespace feature names per view: mofapy2 asserts global uniqueness across views,
    # which would otherwise crash on paired modalities sharing gene IDs (e.g. gene + gene_sr).
    features_names = [
        [f"{m}:{i}:{v}" for i, v in enumerate(ldata.require(m).var_names)]
        for m in modalities
    ]

    ep = entry_point()
    ep.set_data_options(scale_views=False, center_groups=True)
    ep.set_data_matrix(
        mats,
        likelihoods=lk,
        views_names=modalities,
        samples_names=[list(ldata.obs_names)],
        features_names=features_names,
    )
    ep.set_model_options(
        factors=n_factors, spikeslab_weights=True, ard_factors=True, ard_weights=True,
    )
    ep.set_train_options(
        iter=1000, convergence_mode="fast", startELBO=1, freqELBO=5,
        dropR2=0.001, gpu_mode=False, verbose=False, quiet=True, seed=0,
    )
    ep.build()
    try:
        with warnings.catch_warnings():
            # The spike-and-slab ELBO evaluates S*log(S) at S in {0, 1}.
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            ep.run()
    except SystemExit as e:
        pruned = ep.model is not None and ep.model.dim.get("K") == 0
        if pruned:
            msg = (
                "mofapy2 aborted training: all factors pruned by ARD (no shared "
                "latent structure across the chosen modalities)"
            )
            raise RuntimeError(msg) from e
        msg = f"mofapy2 aborted training unexpectedly (exit code {e.code!r})."
        raise RuntimeError(msg) from e

    nodes = ep.model.getNodes()
    Z = np.asarray(nodes["Z"].getExpectation(), dtype=np.float32)
    W = nodes["W"].getExpectation()
    r2_total = ep.model.calculate_variance_explained(total=True)[0]
    r2_per_factor = ep.model.calculate_variance_explained()[0]
    meta = {
        "method": "mofa",
        "modalities": modalities,
        "params": {"layer": layer, "n_components": int(n_factors), "likelihoods": lk},
        "W": {m: np.asarray(W[i], dtype=np.float32) for i, m in enumerate(modalities)},
        "r2_total": {m: float(r2_total[i]) for i, m in enumerate(modalities)},
        "r2_per_factor": {m: np.asarray(r2_per_factor[i]) for i, m in enumerate(modalities)},
    }
    return Z, meta
