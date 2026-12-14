"""Weighted Nearest Neighbors graph on a :class:`~lrdata.LongData`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from lrdata import LongData
from scipy.sparse.linalg import eigsh

from sclr._stats._wnn import WeightedNearestNeighbors

__all__ = ["wnn"]


def _spectral_embedding(
    graph: sp.csr_matrix, *, n_components: int, random_state: int,
) -> np.ndarray:
    """Compute the ``n_components`` smoothest non-trivial eigenvectors of the graph Laplacian.

    The Laplacian is the normalised Laplacian of the symmetrised graph.
    """
    n = graph.shape[0]
    G = graph.maximum(graph.T).tocsr().astype(np.float64)
    deg = np.asarray(G.sum(axis=1)).ravel()
    d_inv_sqrt = sp.diags(1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)))
    L_sym = sp.eye(n, format="csr") - d_inv_sqrt @ G @ d_inv_sqrt
    n_comp = max(2, min(int(n_components), n - 2))
    # Shift-invert just below the spectrum keeps L_sym - sigma*I positive
    # definite on disconnected graphs; column 0 is the constant mode.
    _, vecs = eigsh(
        L_sym, k=n_comp + 1, sigma=-1e-3, which="LM",
        v0=np.random.default_rng(random_state).standard_normal(n),
    )
    return np.asarray(vecs[:, 1:], dtype=np.float32)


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
        Columns of each representation to use; also the width of the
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
    if copy:
        ldata = ldata.copy()
    modalities = list(modalities)
    if len(modalities) < 2:
        msg = f"need at least two modalities, got {modalities!r}"
        raise ValueError(msg)
    if len(set(modalities)) != len(modalities):
        msg = f"modalities must be distinct, got {modalities!r}"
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
                "align modalities before running tl.wnn."
            )
            raise ValueError(msg)
        key = reps[m]
        if key not in ad.obsm:
            have = sorted(map(str, ad.obsm.keys()))
            msg = f"mod[{m!r}].obsm[{key!r}] not found (have: {have}); compute it first (e.g. sc.pp.pca)."
            raise ValueError(msg)
        embeddings.append(np.asarray(ad.obsm[key], dtype=np.float64)[:, :n_components])

    graph = WeightedNearestNeighbors(
        embeddings,
        n_neighbors=n_neighbors,
        n_neighbors_inner=n_neighbors_inner,
        n_neighbors_bw=n_neighbors_bw,
    ).fit()

    conn_key = f"{key_added}_connectivities"
    dist_key = f"{key_added}_distances"
    ldata.obsp[conn_key] = graph.connectivities
    ldata.obsp[dist_key] = graph.distances
    for m, w in zip(modalities, graph.weights, strict=False):
        ldata.obs[f"{m}:{key_added}_weight"] = w.astype(np.float32)
    if spectral_embedding:
        ldata.obsm[key_added] = _spectral_embedding(
            graph.connectivities, n_components=n_components, random_state=random_state,
        )
    ldata.uns[key_added] = {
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
    return ldata if copy else None
