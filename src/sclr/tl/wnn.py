"""Weighted Nearest Neighbors graph on a :class:`~lrdata.LongData`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from lrdata import LongData
from scipy.sparse.linalg import eigsh

from sclr._stats._wnn import WeightedNearestNeighbors
from sclr.pp._mudata_utils import safe_copy

__all__ = ["wnn"]


def _spectral_embedding(
    graph: sp.csr_matrix, *, n_components: int, random_state: int,
) -> np.ndarray:
    """Compute the ``n_components`` smoothest non-trivial eigenvectors of the graph Laplacian.

    Uses the normalized adjacency ``A_sym = D^{-1/2} G D^{-1/2}`` (``which="LA"``
    avoids shift-invert sparse LU fill-in on large graphs) and recovers
    random-walk Laplacian eigenvectors ``D^{-1/2} v`` so column 0 is the
    constant mode (matching ``sklearn.manifold.spectral_embedding(norm_laplacian=True)``).
    """
    n = graph.shape[0]
    if n <= 1:
        return np.zeros((n, 0), dtype=np.float32)

    G = graph.maximum(graph.T).tocsr().astype(np.float64)
    deg = np.asarray(G.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    d_inv_sqrt = sp.diags(inv_sqrt)
    A_sym = (d_inv_sqrt @ G @ d_inv_sqrt).tocsr()

    n_comp = max(1, min(int(n_components), n - 1))
    k = n_comp + 1
    if n <= k + 1:
        _, vecs = la.eigh(A_sym.toarray())
        vecs = vecs[:, -k:][:, ::-1]
    else:
        _, vecs = eigsh(
            A_sym,
            k=k,
            which="LA",
            v0=np.random.default_rng(random_state).standard_normal(n),
        )
        vecs = vecs[:, ::-1]

    emb = inv_sqrt[:, None] * vecs[:, 1:]
    # Deterministic sign convention (max-abs entry per column positive).
    if emb.shape[1] > 0:
        max_rows = np.argmax(np.abs(emb), axis=0)
        signs = np.sign(emb[max_rows, np.arange(emb.shape[1])])
        signs[signs == 0.0] = 1.0
        emb *= signs
    return np.asarray(emb, dtype=np.float32)


def _extract_embedding(ad, *, modality: str, key: str, n_components: int) -> np.ndarray:
    """Extract a finite 2D ``float64`` matrix from ``mod[modality].obsm[key]``."""
    if key not in ad.obsm:
        have = sorted(map(str, ad.obsm.keys()))
        msg = f"mod[{modality!r}].obsm[{key!r}] not found (have: {have}); compute it first (e.g. sc.pp.pca)."
        raise ValueError(msg)
    raw = ad.obsm[key]
    if hasattr(raw, "to_memory"):
        raw = raw.to_memory()
    if getattr(raw, "ndim", None) != 2 or raw.shape[1] < 1:
        msg = f"mod[{modality!r}].obsm[{key!r}] must be a non-empty 2D array, got shape {getattr(raw, 'shape', None)!r}."
        raise ValueError(msg)
    sliced = raw[:, :n_components]
    arr = (
        sliced.toarray().astype(np.float64, copy=False)
        if sp.issparse(sliced)
        else np.asarray(sliced, dtype=np.float64)
    )
    if not np.isfinite(arr).all():
        msg = f"mod[{modality!r}].obsm[{key!r}] contains NaN or infinite values."
        raise ValueError(msg)
    return arr


def wnn(  # noqa: PLR0913
    ldata: LongData,
    modalities: Sequence[str],
    *,
    rep_keys: str | Mapping[str, str] = "X_pca",
    n_components: int = 20,
    n_neighbors: int = 30,
    n_neighbors_inner: int = 200,
    n_neighbors_bw: int = 20,
    spectral_embedding: bool = True,
    random_state: int = 0,
    key_added: str = "wnn",
    copy: bool = False,
) -> LongData | None:
    """Weighted Nearest Neighbors graph across k >= 2 modalities (Hao et al. 2021).

    Each modality contributes the first ``n_components`` columns of its
    precomputed ``obsm[rep_keys[m]]`` representation.

    Parameters
    ----------
    ldata
        Container holding every modality in ``modalities``.
    modalities
        Two or more keys of ``ldata.mod``.
    rep_keys
        ``obsm`` key read from every modality, or a mapping modality -> key.
    n_components
        Columns of each representation to use (>= 1); also the width of the
        spectral embedding.
    n_neighbors
        K of the WNN graph.
    n_neighbors_inner
        K of the per-modality wide kNN whose union supplies candidate edges.
    n_neighbors_bw
        Neighbours averaged into each cell's kernel bandwidth.
    spectral_embedding
        Also write a Laplacian-eigenvector embedding of the graph.
    random_state
        Seeds the eigensolver start vector.
    key_added
        Prefix of every output key.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    Writes ``ldata.obsp[f"{key_added}_connectivities"]`` and
    ``[f"{key_added}_distances"]``, ``ldata.obs[f"{m}:{key_added}_weight"]``
    per modality, ``ldata.uns[key_added]`` (a ``neighbors``-style block, so
    ``sc.tl.leiden(ldata, neighbors_key=key_added)`` reads the graph) and,
    with ``spectral_embedding``, ``ldata.obsm[key_added]``. Returns the
    container when ``copy=True``.
    """
    if isinstance(modalities, str):
        msg = f"modalities must be a sequence of modality names, not a string ({modalities!r})."
        raise ValueError(msg)
    modalities = list(modalities)
    if len(modalities) < 2:
        msg = f"need at least two modalities, got {modalities!r}"
        raise ValueError(msg)
    if len(set(modalities)) != len(modalities):
        msg = f"modalities must be distinct, got {modalities!r}"
        raise ValueError(msg)
    if int(n_components) < 1:
        msg = f"n_components must be >= 1, got {n_components}"
        raise ValueError(msg)
    if spectral_embedding and key_added in ldata.mod:
        msg = f"key_added={key_added!r} collides with a modality name in ldata.mod; choose a different key_added."
        raise ValueError(msg)

    if isinstance(rep_keys, str):
        reps = dict.fromkeys(modalities, rep_keys)
    else:
        missing_reps = [m for m in modalities if m not in rep_keys]
        if missing_reps:
            msg = f"rep_keys is missing entries for modalities {missing_reps!r}."
            raise ValueError(msg)
        reps = {m: rep_keys[m] for m in modalities}

    embeddings = []
    for m in modalities:
        ad = ldata.require(m)
        if not ad.obs_names.equals(ldata.obs_names):
            msg = (
                f"mod[{m!r}].obs_names does not match ldata.obs_names; "
                "align modalities (e.g. ldata.align_to(...)) before running tl.wnn."
            )
            raise ValueError(msg)
        embeddings.append(
            _extract_embedding(ad, modality=m, key=reps[m], n_components=int(n_components))
        )

    graph = WeightedNearestNeighbors(
        embeddings,
        n_neighbors=n_neighbors,
        n_neighbors_inner=n_neighbors_inner,
        n_neighbors_bw=n_neighbors_bw,
    ).fit()
    spec_emb = (
        _spectral_embedding(
            graph.connectivities, n_components=int(n_components), random_state=random_state,
        )
        if spectral_embedding
        else None
    )

    target_ld = safe_copy(ldata) if copy else ldata
    conn_key = f"{key_added}_connectivities"
    dist_key = f"{key_added}_distances"
    target_ld.obsp[conn_key] = graph.connectivities
    target_ld.obsp[dist_key] = graph.distances
    for m, w in zip(modalities, graph.weights, strict=True):
        target_ld.obs[f"{m}:{key_added}_weight"] = w.astype(np.float32)
    if spec_emb is not None:
        target_ld.obsm[key_added] = spec_emb
    target_ld.uns[key_added] = {
        "connectivities_key": conn_key,
        "distances_key": dist_key,
        "params": {
            "method": "wnn",
            "modalities": list(modalities),
            "use_rep": reps,
            "n_components": int(n_components),
            "n_neighbors": int(n_neighbors),
            "n_neighbors_inner": int(n_neighbors_inner),
            "n_neighbors_bw": int(n_neighbors_bw),
            "random_state": int(random_state),
        },
    }
    return target_ld if copy else None
