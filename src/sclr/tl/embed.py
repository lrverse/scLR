"""Cross-modality joint embedding.

Two methods that both write the embedding to ``ldata.obsm[key_added]``:

- ``"concat_pca"`` (default): concatenate the per-modality matrices
  (read from each modality's chosen layer or .X), run PCA via scanpy.
  Always available — only depends on scanpy. Missing values are
  **mean-imputed** (see :func:`joint_embedding`); PCA cannot consume
  ``NaN``.
- ``"mofa"``: MOFA+ (Argelaguet et al. 2020) Bayesian group factor
  analysis via :mod:`mofapy2`. Lazy-imported; install with
  ``pip install sclr[mofa]``. Handles missing values natively inside
  the ELBO instead of imputing them, and additionally writes
  per-modality loadings (``W``) and variance-explained tables to
  ``ldata.uns[key_added]``.

Both methods pair cells **positionally** across modalities, which is
exactly what LongData's shared-``obs_names`` invariant guarantees.

For Weighted Nearest Neighbors (Hao 2021 / Seurat v4 WNN) across
``k ≥ 2`` modalities, call :func:`sclr.tl.wnn` directly — its
canonical output is a sparse joint cell-cell graph rather than a
dense embedding matrix, so it has its own dedicated entry point.
"""

from __future__ import annotations

import warnings
from typing import Literal, Mapping, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sp

from sclr._resolvers import resolve_modality
from lrdata import LongData

JointEmbeddingMethod = Literal["concat_pca", "mofa"]
MofaLikelihood = Literal["gaussian", "poisson", "bernoulli"]
LikelihoodSpec = Union[
    None, MofaLikelihood, Sequence[MofaLikelihood], Mapping[str, MofaLikelihood]
]


def joint_embedding(
    ldata: LongData,
    *,
    modalities: Sequence[str] = ("gene", "event"),
    method: JointEmbeddingMethod = "concat_pca",
    n_components: int = 30,
    layer: Optional[str] = None,
    likelihoods: LikelihoodSpec = None,
    key_added: str = "X_joint",
    copy: bool = False,
) -> Optional[LongData]:
    """Cross-modality joint embedding.

    Parameters
    ----------
    ldata
        Container holding every modality named in ``modalities``; the
        embedding lands in ``ldata.obsm[key_added]``.
    modalities
        Which modalities to combine. Each must be present.
    method
        ``"concat_pca"`` (default) or ``"mofa"`` (requires
        :mod:`mofapy2`). For WNN, call :func:`sclr.tl.wnn` directly —
        its output is a graph, not a matrix.
    n_components
        Output dimensionality. Upper bound for MOFA — ARD prunes
        unused factors automatically.
    layer
        Layer name on each modality to read (use ``"log1p"`` if you've
        already normalized + logged the gene modality, for instance).
        ``None`` reads ``.X``. Same layer name used for every modality.
    likelihoods
        MOFA-only. Per-modality likelihood. ``None`` (default) →
        ``"gaussian"`` for every modality (safe with log-normalised
        data). A single string applies to all modalities; a sequence
        aligns with ``modalities`` order; a mapping is keyed by
        modality name. Valid values: ``"gaussian"``, ``"poisson"``
        (raw counts), ``"bernoulli"`` (binary). Rejected with a
        ``ValueError`` when ``method="concat_pca"``.
    key_added
        Written to ``ldata.obsm[key_added]`` and mirrored onto
        ``ldata.mod['gene'].obsm[key_added]`` (same array, so scanpy
        tools that take an AnnData can consume it). Provenance goes to
        ``ldata.uns[key_added]``, always carrying ``method``,
        ``modalities`` and ``params``; the MOFA branch adds ``W`` (dict
        of per-modality loadings), ``r2_total`` / ``r2_per_factor``
        (variance explained), ``likelihoods``, ``n_factors_active`` and
        ``n_factors_requested``, the concat_pca branch adds
        ``n_features`` and ``n_missing_imputed``.
    copy
        Standard scLR semantics — ``False`` mutates ``ldata`` and
        returns ``None``; ``True`` returns a new container.

    Notes
    -----
    Missing values (``NaN`` — e.g. PSI on the ``event`` modality under
    insufficient coverage) are handled differently per method:

    - ``concat_pca`` z-scores each feature over its **observed** entries
      only and then sets missing entries to the feature mean (``0`` in
      z-space), because PCA has no missing-data model. The number of
      imputed entries is recorded in
      ``ldata.uns[key_added]['n_missing_imputed']`` — a large count
      means the embedding leans on imputation and ``method="mofa"``
      is the better choice.
    - ``mofa`` passes ``NaN`` straight through: mofapy2 skips missing
      entries inside the ELBO, which is its main advantage here.

    Raises
    ------
    ValueError
        Any modality in ``modalities`` is absent; ``likelihoods`` given
        with ``method="concat_pca"``; ``layer`` missing on a modality;
        ``method="wnn"`` (removed — use :func:`sclr.tl.wnn` directly);
        unknown ``method``.
    ImportError
        ``method="mofa"`` and ``mofapy2`` not installed. Never falls
        back to another method.
    """
    if copy:
        ldata = ldata.copy()

    for m in modalities:
        resolve_modality(ldata, m)

    if method == "concat_pca":
        if likelihoods is not None:
            raise ValueError(
                "tl.joint_embedding: `likelihoods` is MOFA-only; "
                "drop it when method='concat_pca'."
            )
        emb = _concat_pca(ldata, modalities, n_components, layer, key_added)
    elif method == "mofa":
        emb = _mofa(
            ldata, modalities, n_components, layer, likelihoods, key_added,
        )
    elif method == "wnn":
        raise ValueError(
            "tl.joint_embedding: method='wnn' was removed — WNN's "
            "canonical output is a sparse graph, not a dense embedding. "
            "Call `sclr.tl.wnn(ldata, modalities=[...])` directly."
        )
    else:
        raise ValueError(
            f"tl.joint_embedding: method={method!r} unknown."
        )

    # Cells are paired positionally — LongData guarantees identical
    # obs_names ordering between the container and every modality.
    ldata.obsm[key_added] = emb
    resolve_modality(ldata, "gene").obsm[key_added] = emb
    return ldata if copy else None


def _pull_matrix(
    ldata: LongData, modality: str, layer: Optional[str], caller: str,
) -> np.ndarray:
    """Dense ``.X`` / ``.layers[layer]`` of one modality, ``NaN`` kept."""
    ad = resolve_modality(ldata, modality)
    if layer is None:
        X = ad.X
    else:
        if layer not in ad.layers:
            raise ValueError(
                f"tl.joint_embedding({caller}): layer {layer!r} not on "
                f"modality {modality!r} (have: {list(ad.layers)!r})."
            )
        X = ad.layers[layer]
    return X.toarray() if sp.issparse(X) else np.asarray(X)


# ---------------------------------------------------------------------------
# concat_pca — scanpy-only path
# ---------------------------------------------------------------------------


def _zscore_observed(X: np.ndarray) -> tuple[np.ndarray, int]:
    """Per-feature z-score over observed entries, ``NaN`` → feature mean.

    Returns ``(z, n_missing)``. Moments are computed from the observed
    entries alone, so one missing value no longer poisons the whole
    feature; missing entries then land on ``0``, the feature mean in
    z-space. A feature with no observed entry becomes all-zero.
    """
    observed = ~np.isnan(X)
    n_observed = observed.sum(axis=0)
    denom = np.maximum(n_observed, 1)
    mean = np.where(observed, X, 0.0).sum(axis=0) / denom
    var = np.where(observed, (X - mean) ** 2, 0.0).sum(axis=0) / denom
    std = np.sqrt(var)
    std = np.where(std > 0, std, 1.0)
    z = np.where(observed, (X - mean) / std, 0.0)
    return z.astype(np.float32), int(X.size - observed.sum())


def _concat_pca(
    ldata: LongData,
    modalities: Sequence[str],
    n_components: int,
    layer: Optional[str],
    key_added: str,
) -> np.ndarray:
    import scanpy as sc
    blocks = []
    n_missing = 0
    for m in modalities:
        # z-score within modality so the block variances are comparable
        block, missing = _zscore_observed(
            _pull_matrix(ldata, m, layer, "concat_pca")
        )
        blocks.append(block)
        n_missing += missing
    concat = np.hstack(blocks)
    # scanpy/sklearn arpack requires n_comps < min(n_samples, n_features).
    n_comp = min(n_components, concat.shape[1] - 1, concat.shape[0] - 1)
    if n_comp <= 0:
        raise ValueError(
            "tl.joint_embedding(concat_pca): too few features / cells for PCA."
        )
    ldata.uns[key_added] = {
        "method": "concat_pca",
        "modalities": list(modalities),
        "n_features": {m: int(b.shape[1]) for m, b in zip(modalities, blocks)},
        "n_missing_imputed": n_missing,
        "params": {"layer": layer, "n_components": int(n_comp)},
    }
    pca = sc.tl.pca(concat, n_comps=n_comp, return_info=False)
    return np.asarray(pca, dtype=np.float32)


# ---------------------------------------------------------------------------
# mofa — mofapy2
# ---------------------------------------------------------------------------


_VALID_LIKELIHOODS = ("gaussian", "poisson", "bernoulli")


def _resolve_likelihoods(
    modalities: Sequence[str],
    likelihoods: LikelihoodSpec,
) -> list[str]:
    """Resolve the per-modality ``likelihoods`` spec into a list aligned
    with ``modalities``. ``None`` → all ``"gaussian"``.

    Validates: every entry is one of ``_VALID_LIKELIHOODS``; mapping
    keys are a subset of ``modalities``; sequence length matches.
    """
    if likelihoods is None:
        return ["gaussian"] * len(modalities)
    if isinstance(likelihoods, str):
        if likelihoods not in _VALID_LIKELIHOODS:
            raise ValueError(
                f"tl.joint_embedding(mofa): likelihoods={likelihoods!r} "
                f"not in {_VALID_LIKELIHOODS}."
            )
        return [likelihoods] * len(modalities)
    if isinstance(likelihoods, Mapping):
        unknown = set(likelihoods) - set(modalities)
        if unknown:
            raise ValueError(
                f"tl.joint_embedding(mofa): likelihoods mapping contains "
                f"unknown modality keys: {sorted(unknown)}."
            )
        out = []
        for m in modalities:
            lk = likelihoods.get(m, "gaussian")
            if lk not in _VALID_LIKELIHOODS:
                raise ValueError(
                    f"tl.joint_embedding(mofa): likelihoods[{m!r}]={lk!r} "
                    f"not in {_VALID_LIKELIHOODS}."
                )
            out.append(lk)
        return out
    # Sequence path
    seq = list(likelihoods)
    if len(seq) != len(modalities):
        raise ValueError(
            f"tl.joint_embedding(mofa): likelihoods sequence has length "
            f"{len(seq)} but expected {len(modalities)} (one per modality)."
        )
    for i, lk in enumerate(seq):
        if lk not in _VALID_LIKELIHOODS:
            raise ValueError(
                f"tl.joint_embedding(mofa): likelihoods[{i}]={lk!r} "
                f"not in {_VALID_LIKELIHOODS}."
            )
    return seq


def _mofa(
    ldata: LongData,
    modalities: Sequence[str],
    n_components: int,
    layer: Optional[str],
    likelihoods: LikelihoodSpec,
    key_added: str,
) -> np.ndarray:
    """Bayesian group factor analysis via :mod:`mofapy2`.

    Returns the cell × factor matrix ``Z = E[Z]``. As a side-effect,
    writes per-modality loadings ``W`` and variance-explained tables
    to ``ldata.uns[key_added]`` — these are MOFA's exclusive
    interpretability outputs that PCA cannot provide.
    """
    try:
        from mofapy2.run.entry_point import entry_point
    except ImportError as e:
        raise ImportError(
            "tl.joint_embedding(method='mofa') requires the mofapy2 "
            "package. Install with `pip install sclr[mofa]` (or "
            "`pip install mofapy2>=0.7` directly)."
        ) from e

    lk_resolved = _resolve_likelihoods(modalities, likelihoods)

    data_mat: list[list[np.ndarray]] = []
    feature_names: list[list[str]] = []
    for m in modalities:
        # NaN is passed through deliberately: mofapy2 skips missing
        # entries inside the ELBO, which concat_pca cannot do.
        X = _pull_matrix(ldata, m, layer, "mofa")
        data_mat.append([X.astype(np.float64)])
        feature_names.append(list(resolve_modality(ldata, m).var_names))

    # n_components is an *upper bound*; ARD prunes dead factors during
    # training. Cap at n_obs - 1 so the rank constraint holds.
    n_obs = ldata.n_obs
    n_factors = min(int(n_components), n_obs - 1)
    if n_factors <= 0:
        raise ValueError(
            "tl.joint_embedding(mofa): too few cells for the requested "
            "factor count."
        )

    ep = entry_point()
    ep.set_data_options(scale_views=False, center_groups=True)
    ep.set_data_matrix(
        data_mat,
        likelihoods=lk_resolved,
        views_names=list(modalities),
        samples_names=[list(ldata.obs_names)],
        features_names=feature_names,
    )
    ep.set_model_options(
        factors=n_factors,
        spikeslab_weights=True,
        ard_factors=True,
        ard_weights=True,
    )
    ep.set_train_options(
        iter=1000,
        convergence_mode="fast",
        startELBO=1,
        freqELBO=5,
        dropR2=0.001,
        gpu_mode=False,
        verbose=False,
        seed=0,
    )
    ep.build()
    # Two upstream rough edges we paper over at this single boundary:
    # 1. mofapy2 calls sys.exit() (instead of raising) when ARD prunes
    #    every factor; convert to RuntimeError so callers can catch it.
    # 2. mofapy2's spike-and-slab ELBO term ``S*log(S)+(1-S)*log(1-S)``
    #    raises RuntimeWarnings at S∈{0,1} although the limit is 0;
    #    mute these benign numerical warnings rather than letting them
    #    pollute the caller's stream every iteration.
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning,
                message="divide by zero encountered in log",
            )
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning,
                message="invalid value encountered in multiply",
            )
            ep.run()
    except SystemExit as e:
        raise RuntimeError(
            "tl.joint_embedding(method='mofa'): mofapy2 aborted training "
            "(typically: all factors pruned by ARD — no shared latent "
            "structure was found across the chosen modalities). Inspect "
            "the data, try fewer / different modalities, or lower "
            "`n_components`."
        ) from e

    nodes = ep.model.getNodes()
    Z = np.asarray(nodes["Z"].getExpectation(), dtype=np.float32)
    W_list = nodes["W"].getExpectation()
    W_dict = {
        m: np.asarray(W_list[i], dtype=np.float32)
        for i, m in enumerate(modalities)
    }
    r2_total, r2_per_factor = _mofa_variance_explained(ep, modalities)

    ldata.uns[key_added] = {
        "method": "mofa",
        "modalities": list(modalities),
        "likelihoods": lk_resolved,
        "n_factors_active": int(Z.shape[1]),
        "n_factors_requested": int(n_factors),
        "W": W_dict,
        "r2_total": r2_total,
        "r2_per_factor": r2_per_factor,
        "params": {
            "layer": layer,
            "spikeslab_weights": True,
            "ard_factors": True,
            "ard_weights": True,
            "convergence_mode": "fast",
            "mofapy2_version": _mofapy2_version(),
        },
    }
    return Z


def _mofa_variance_explained(
    ep, modalities: Sequence[str],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Read variance-explained from a trained mofapy2 entry_point.

    Returns ``(r2_total, r2_per_factor)``:

    - ``r2_total[modality]`` — fraction of (centered) variance the
      full model explains: ``1 - SS(Y - Z @ W.T) / SS(Y_centered)``.
    - ``r2_per_factor[modality]`` — per-factor marginal contribution,
      ``SS(Z[:,k:k+1] @ W[:,k:k+1].T) / SS(Y_centered)``, i.e. how
      much each factor would explain in isolation. Because MOFA's Z
      is not strictly orthogonal the per-factor entries are not
      additive into the total; this matches the standard MOFA
      reporting convention.

    All sums skip ``NaN`` cells (mofapy2's native missing-data
    handling), matching the ELBO bookkeeping. A view whose observed
    entries carry no variance at all reports ``r2_total = 0`` and an
    all-zero ``r2_per_factor`` (the ratio is otherwise 0/0).
    """
    Z = np.asarray(ep.model.getNodes()["Z"].getExpectation(), dtype=np.float64)
    W_list = ep.model.getNodes()["W"].getExpectation()
    Y_list = ep.model.getNodes()["Y"].getExpectation()
    r2_total: dict[str, float] = {}
    r2_per_factor: dict[str, np.ndarray] = {}
    for i, m in enumerate(modalities):
        Y = np.asarray(Y_list[i], dtype=np.float64)
        W = np.asarray(W_list[i], dtype=np.float64)
        mask = ~np.isnan(Y)
        Y_centered = Y - np.nanmean(Y, axis=0, keepdims=True)
        ss_total = float(np.nansum(Y_centered**2))
        if ss_total <= 0:
            r2_total[m] = 0.0
            r2_per_factor[m] = np.zeros(Z.shape[1], dtype=np.float64)
            continue
        Y_hat = Z @ W.T
        ss_res = float(np.where(mask, (Y - Y_hat) ** 2, 0.0).sum())
        r2_total[m] = max(0.0, 1.0 - ss_res / ss_total)
        per_factor = np.zeros(Z.shape[1], dtype=np.float64)
        for k in range(Z.shape[1]):
            Y_hat_k = np.outer(Z[:, k], W[:, k])
            ss_k = float(np.where(mask, Y_hat_k**2, 0.0).sum())
            per_factor[k] = ss_k / ss_total
        r2_per_factor[m] = per_factor
    return r2_total, r2_per_factor


def _mofapy2_version() -> str:
    """mofapy2 version string for provenance."""
    import mofapy2  # already in sys.modules by the time this is called
    return str(mofapy2.__version__)
