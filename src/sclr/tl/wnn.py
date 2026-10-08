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
    ``obsm[rep_keys[m]]`` representation; ``"X_pca"`` is computed with
    :func:`scanpy.pp.pca` where missing.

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
        Seeds the PCA and the eigensolver start vector.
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
    if len(modalities) < 2:
        msg = f"need at least two modalities, got {list(modalities)!r}"
        raise ValueError(msg)
    reps = (
        dict.fromkeys(modalities, rep_keys) if isinstance(rep_keys, str)
        else {m: rep_keys[m] for m in modalities}
    )

    embeddings = []
    for m in modalities:
        ad = ldata.require(m)
        if reps[m] == "X_pca" and "X_pca" not in ad.obsm:
            import scanpy as sc

            sc.pp.pca(
                ad, n_comps=min(n_components, ad.n_vars - 1, ad.n_obs - 1),
                random_state=random_state,
            )
        embeddings.append(np.asarray(ad.obsm[reps[m]], dtype=np.float64)[:, :n_components])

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
