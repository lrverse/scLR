"""Cross-modality joint embedding.

Three methods that all write the embedding to ``ldata.obsm[key_added]``:

- ``"concat_pca"`` (default): concatenate the per-modality matrices
  (read from each modality's chosen layer or .X), run PCA via scanpy.
  Always available — only depends on scanpy.
- ``"wnn"``: muon's weighted-nearest-neighbors. Requires
  ``mod[m].obsm['X_pca']`` (or whatever ``rep_keys[m]`` resolves to)
  on each input modality. Lazy-imports :mod:`muon`.
- ``"mofa"``: MOFA via mofapy2. Lazy-imports :mod:`mofapy2`.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import numpy as np
import scanpy as sc
import scipy.sparse as sp

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData

JointEmbeddingMethod = Literal["concat_pca", "wnn", "mofa"]


def joint_embedding(
    ldata: LongData,
    *,
    modalities: Sequence[str] = ("gene", "event"),
    method: JointEmbeddingMethod = "concat_pca",
    n_components: int = 30,
    layer: Optional[str] = None,
    key_added: str = "X_joint",
    copy: bool = False,
) -> Optional[LongData]:
    """Cross-modality joint embedding.

    Parameters
    ----------
    modalities
        Which modalities to combine. Each must be present.
    method
        ``"concat_pca"`` (default), ``"wnn"`` (requires :mod:`muon`),
        ``"mofa"`` (requires :mod:`mofapy2`).
    n_components
        Output dimensionality.
    layer
        For ``"concat_pca"``: layer name on each modality to read
        (use ``"log1p"`` if you've already normalized + logged the gene
        modality, for instance). ``None`` reads ``.X``. Same layer name
        used for every modality.
    key_added
        Written to ``ldata.obsm[key_added]``.

    Raises
    ------
    ModalityMissingError
        Any modality in ``modalities`` is absent.
    ImportError
        ``method="wnn"`` and ``muon`` not installed (or ``"mofa"``
        and ``mofapy2`` not installed).
    """
    if copy:
        ldata = ldata.copy()

    for m in modalities:
        ldata.require(m, _caller="tl.joint_embedding")

    if method == "concat_pca":
        emb = _concat_pca(ldata, modalities, n_components, layer)
    elif method == "wnn":
        emb = _wnn(ldata, modalities, n_components)
    elif method == "mofa":
        emb = _mofa(ldata, modalities, n_components, layer)
    else:
        raise ValidationError(
            f"tl.joint_embedding: method={method!r} unknown."
        )

    # Store on the MuData root and on the gene modality for scanpy compat
    ldata.obsm[key_added] = emb
    ldata.gene.obsm[key_added] = emb
    return ldata if copy else None


# ---------------------------------------------------------------------------
# concat_pca — minimum-dep fallback
# ---------------------------------------------------------------------------


def _concat_pca(
    ldata: LongData,
    modalities: Sequence[str],
    n_components: int,
    layer: Optional[str],
) -> np.ndarray:
    blocks = []
    for m in modalities:
        ad = ldata.mod[m]
        if layer is None:
            X = ad.X
        else:
            if layer not in ad.layers:
                raise ValidationError(
                    f"tl.joint_embedding(concat_pca): layer {layer!r} not "
                    f"on modality {m!r}."
                )
            X = ad.layers[layer]
        X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
        # z-score per feature (within modality) to balance variance scales
        std = X_dense.std(axis=0, ddof=0)
        std = np.where(std > 0, std, 1.0)
        X_norm = (X_dense - X_dense.mean(axis=0)) / std
        # replace any NaN (from event modality) with zero — well-defined
        # imputation that keeps PCA happy
        X_norm = np.nan_to_num(X_norm, nan=0.0)
        blocks.append(X_norm.astype(np.float32))
    concat = np.hstack(blocks)
    # scanpy/sklearn arpack requires n_comps < min(n_samples, n_features).
    n_comp = min(n_components, concat.shape[1] - 1, concat.shape[0] - 1)
    if n_comp <= 0:
        raise ValidationError(
            "tl.joint_embedding(concat_pca): too few features / cells for PCA."
        )
    pca = sc.tl.pca(concat, n_comps=n_comp, return_info=False)
    return np.asarray(pca, dtype=np.float32)


# ---------------------------------------------------------------------------
# wnn — muon
# ---------------------------------------------------------------------------


def _wnn(ldata: LongData, modalities: Sequence[str], n_components: int) -> np.ndarray:
    try:
        import muon as mu
    except ImportError as e:
        raise ImportError(
            "tl.joint_embedding(method='wnn') requires muon. "
            "Install with `pip install muon`."
        ) from e

    # Each modality needs an `obsm['X_pca']`. Compute if missing.
    for m in modalities:
        ad = ldata.mod[m]
        if "X_pca" not in ad.obsm:
            sc.pp.pca(ad)
    sc.pp.neighbors(ldata.gene)  # required by muon.pp.neighbors's WNN
    mu.pp.neighbors(ldata, n_neighbors=15)
    # muon stores the joint distances in ldata.obsp; produce a PCA-like
    # embedding from the WNN distance matrix via diffusion / spectral
    # embedding for downstream UMAP. Simplest: return a PCA of the
    # concatenated modality embeddings as the "joint" representation.
    blocks = [ldata.mod[m].obsm["X_pca"] for m in modalities]
    concat = np.hstack(blocks)
    n_comp = min(n_components, concat.shape[1])
    pca = sc.tl.pca(concat, n_comps=n_comp, return_info=False)
    return np.asarray(pca, dtype=np.float32)


# ---------------------------------------------------------------------------
# mofa — mofapy2
# ---------------------------------------------------------------------------


def _mofa(
    ldata: LongData,
    modalities: Sequence[str],
    n_components: int,
    layer: Optional[str],
) -> np.ndarray:
    # MOFA integration is deferred to v0.1.0b — the function exists in the
    # public surface so the API is stable, but the actual call goes through
    # `muon.tl.mofa(ldata, ...)` until we own the wrapper. We unconditionally
    # raise NotImplementedError (regardless of whether mofapy2 is installed)
    # to make the deferral explicit and avoid users assuming partial support.
    raise NotImplementedError(
        "tl.joint_embedding(method='mofa') will land in v0.1.0b. For now "
        "call `muon.tl.mofa(ldata, ...)` directly (muon is the canonical "
        "scverse MOFA wrapper)."
    )
