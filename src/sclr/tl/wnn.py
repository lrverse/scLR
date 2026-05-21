"""Public Weighted Nearest Neighbors (WNN) entry point.

Wraps :class:`sclr._stats._wnn.WeightedNearestNeighbors` to make it
LongData-native. Resolves per-modality embedding lookups, computes
PCA on the fly when missing, and writes the canonical WNN outputs
(graph in ``obsp``, per-modality weights in ``obs``, optional
spectral embedding in ``obsm``, full provenance in ``uns``).

The pipeline lives in :mod:`sclr._stats._wnn`; this module is the
LongData-facing adapter only.
"""

from __future__ import annotations

from typing import Literal, Mapping, Optional, Sequence, Union

import numpy as np
import scanpy as sc
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from sclr._exceptions import ValidationError
from sclr._resolvers import resolve_modality
from sclr._stats._wnn import WeightedNearestNeighbors
from sclr.core.longdata import LongData


__all__ = ["wnn"]


RepKeysSpec = Union[str, Mapping[str, str], Sequence[str], None]
NCompSpec = Union[int, Mapping[str, int], Sequence[int]]


# ---------------------------------------------------------------------------
# Argument resolvers — accept 4 forms for rep_keys / n_components
# ---------------------------------------------------------------------------


def _resolve_rep_keys(
    modalities: Sequence[str], rep_keys: RepKeysSpec,
) -> dict[str, str]:
    """Normalise ``rep_keys`` to ``{modality: obsm_key}``.

    Accepted shapes:
      - ``None``               → ``{m: 'X_pca' for m in modalities}``
      - ``str``                → same key for every modality
      - ``Mapping[str, str]``  → looked up directly; missing keys raise
      - ``Sequence[str]``      → parallel to ``modalities``; length must match
    """
    if rep_keys is None:
        return {m: "X_pca" for m in modalities}
    if isinstance(rep_keys, str):
        return {m: rep_keys for m in modalities}
    if isinstance(rep_keys, Mapping):
        missing = [m for m in modalities if m not in rep_keys]
        if missing:
            raise ValidationError(
                f"tl.wnn: rep_keys dict missing entries for {missing!r}."
            )
        return {m: rep_keys[m] for m in modalities}
    seq = list(rep_keys)
    if len(seq) != len(modalities):
        raise ValidationError(
            f"tl.wnn: rep_keys sequence length {len(seq)} != "
            f"len(modalities) {len(modalities)}."
        )
    return {m: seq[i] for i, m in enumerate(modalities)}


def _resolve_n_components(
    modalities: Sequence[str], n_components: NCompSpec,
) -> dict[str, int]:
    """Normalise ``n_components`` to ``{modality: n_pc}``. Same four
    shapes as :func:`_resolve_rep_keys`."""
    if isinstance(n_components, int):
        return {m: int(n_components) for m in modalities}
    if isinstance(n_components, Mapping):
        missing = [m for m in modalities if m not in n_components]
        if missing:
            raise ValidationError(
                f"tl.wnn: n_components dict missing entries for {missing!r}."
            )
        return {m: int(n_components[m]) for m in modalities}
    seq = list(n_components)
    if len(seq) != len(modalities):
        raise ValidationError(
            f"tl.wnn: n_components sequence length {len(seq)} != "
            f"len(modalities) {len(modalities)}."
        )
    return {m: int(seq[i]) for i, m in enumerate(modalities)}


def _ensure_pca(
    ldata: LongData, modality: str, rep_key: str, *,
    n_components_hint: int, random_state: int,
) -> None:
    """If ``rep_key`` is missing on the modality, compute a PCA via
    :func:`scanpy.pp.pca` on ``.X``. Only triggered when
    ``rep_key == 'X_pca'`` (we don't synthesise arbitrary user-named
    embeddings)."""
    ad = ldata.mod[modality]
    if rep_key in ad.obsm:
        return
    if rep_key != "X_pca":
        raise ValidationError(
            f"tl.wnn: modality {modality!r} has no obsm[{rep_key!r}]; "
            f"compute it before calling, or pass rep_keys=None to "
            "default to 'X_pca' (auto-computed)."
        )
    n_pcs = min(int(n_components_hint), ad.n_vars - 1, ad.n_obs - 1)
    if n_pcs < 2:
        raise ValidationError(
            f"tl.wnn: modality {modality!r} too small for PCA "
            f"(n_obs={ad.n_obs}, n_vars={ad.n_vars})."
        )
    sc.pp.pca(ad, n_comps=n_pcs, random_state=random_state)


def _slice_embedding(
    ldata: LongData, modality: str, rep_key: str, n_comp: int,
) -> np.ndarray:
    """Pull the first ``n_comp`` components of ``obsm[rep_key]``,
    aligned to ``ldata.obs_names``."""
    ad = ldata.mod[modality]
    if rep_key not in ad.obsm:
        raise ValidationError(
            f"tl.wnn: obsm[{rep_key!r}] missing on modality {modality!r} "
            "(auto-PCA disabled or already exhausted)."
        )
    arr = np.asarray(ad.obsm[rep_key], dtype=np.float64)
    if arr.ndim != 2:
        raise ValidationError(
            f"tl.wnn: obsm[{rep_key!r}] on {modality!r} must be 2-D; "
            f"got shape {arr.shape}."
        )
    if n_comp > arr.shape[1]:
        raise ValidationError(
            f"tl.wnn: n_components[{modality!r}]={n_comp} > "
            f"obsm[{rep_key!r}].shape[1]={arr.shape[1]}."
        )
    return arr[:, :n_comp]


# ---------------------------------------------------------------------------
# Optional spectral embedding from the graph
# ---------------------------------------------------------------------------


def _spectral_embedding_from_graph(
    graph: sp.csr_matrix, *, n_components: int, random_state: int,
) -> np.ndarray:
    """Cheap dense embedding from a sparse WNN graph via the leading
    Laplacian eigenvectors.

    This exists so the function has an ``obsm`` artefact consistent
    with the rest of scLR's embedding API. Production users who want
    a high-quality embedding should call ``sc.tl.umap(ldata,
    neighbors_key=key_added)`` on the graph directly.
    """
    n = graph.shape[0]
    # Symmetrise (graph from WNN top-K is row-wise top-K, not symmetric)
    G = graph.maximum(graph.T).tocsr().astype(np.float64)
    deg = np.asarray(G.sum(axis=1)).ravel()
    deg = np.where(deg > 0, deg, 1.0)
    d_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
    # Normalised Laplacian: L_sym = I − D^-1/2 · G · D^-1/2
    L_sym = sp.eye(n) - d_inv_sqrt @ G @ d_inv_sqrt
    n_comp = max(2, min(int(n_components), n - 2))
    # Smallest eigenvalues of L_sym = largest of −L_sym = "smoothest" modes.
    # eigsh with sigma=0 is more stable for small eigenvalues than which='SM'.
    try:
        _, vecs = eigsh(L_sym, k=n_comp + 1, sigma=0.0, which="LM")
    except Exception:
        # Fallback: ``which='SM'`` is less numerically stable but works on
        # graphs where the shift-invert solve fails (e.g. disconnected
        # components). Surfacing the lower-quality embedding beats raising.
        _, vecs = eigsh(L_sym, k=n_comp + 1, which="SM")
    # Drop the trivial constant eigenvector (eigenvalue ≈ 0)
    vecs = vecs[:, 1:]
    return np.asarray(vecs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def wnn(
    ldata: LongData,
    modalities: Sequence[str],
    *,
    rep_keys: RepKeysSpec = None,
    n_components: NCompSpec = 20,
    n_neighbors: int = 30,
    n_neighbors_inner: int = 200,
    n_neighbors_bw: int = 20,
    cross_aggregator: Literal["max", "mean"] = "max",
    auto_pca: bool = True,
    spectral_embedding: bool = True,
    spectral_n_components: int = 20,
    random_state: int = 0,
    key_added: str = "wnn",
    copy: bool = False,
) -> Optional[LongData]:
    """Weighted Nearest Neighbors across k ≥ 2 modalities (Hao 2021).

    LongData enforces a shared ``obs_names`` across modalities; this
    function uses each modality's ``obsm[rep_keys[m]]`` reduction
    (defaulting to ``'X_pca'``, auto-computed via :func:`scanpy.pp.pca`
    when missing) and produces a single WNN graph at the container
    level.

    Outputs (written in place; see ``copy`` for the alternative)
    ------------------------------------------------------------
    ``ldata.obsp[f'{key_added}_connectivities']``
        ``(n_cells, n_cells)`` sparse top-K weighted WNN graph.
    ``ldata.obsp[f'{key_added}_distances']``
        ``(n_cells, n_cells)`` paired distances ``sqrt((1 − w) / 2)``.
    ``ldata.obs[f'{m}:{key_added}_weight']`` for every ``m`` in
        ``modalities``: per-cell modality weight, summing to 1 across
        modalities.
    ``ldata.uns[key_added]``
        Provenance + ``neighbors_key``-style block::

            {"connectivities_key": f"{key_added}_connectivities",
             "distances_key":      f"{key_added}_distances",
             "params": {...}, "modalities": [...], "rep_keys": {...},
             "n_components": {...}}

        Pass ``key_added`` as ``neighbors_key`` to
        :func:`scanpy.tl.umap` / :func:`scanpy.tl.leiden` to consume
        the WNN graph directly.
    ``ldata.obsm[key_added]`` (when ``spectral_embedding=True``)
        Dense ``(n_cells, spectral_n_components)`` spectral embedding
        of the WNN graph. Provided for API consistency with other
        embedding outputs; production analyses should prefer UMAP on
        the graph.

    Parameters
    ----------
    modalities
        ≥ 2 modality keys in ``ldata.mod``. Order matters only for the
        per-modality output column ordering and the per-modality
        weight obs column naming.
    rep_keys
        Which ``obsm`` slot to read per modality. Four shapes
        accepted; see :func:`_resolve_rep_keys`. Default ``None`` ⇒
        ``'X_pca'`` for every modality.
    n_components
        How many components of each modality's embedding to use. Four
        shapes accepted. Default ``20`` for every modality (Seurat
        WNN canonical).
    n_neighbors
        K for the final WNN graph (top-K per cell). Default 30 (pyWNN
        default).
    n_neighbors_inner
        K for the per-modality wide K-NN that forms the union
        adjacency. Default 200 (pyWNN canonical).
    n_neighbors_bw
        K for the Jaccard bandwidth. Default 20 (pyWNN canonical).
        Must be ≤ ``n_neighbors_inner``.
    cross_aggregator
        ``'max'`` (default, Seurat / Hao canonical) or ``'mean'`` for
        the cross-modality affinity aggregation step. Used only when
        ``len(modalities) ≥ 3``; for ``len(modalities) == 2`` both
        produce identical weights.
    auto_pca
        When True (default), compute ``obsm['X_pca']`` via
        :func:`scanpy.pp.pca` if the requested rep is ``'X_pca'`` and
        it's missing on a modality. Set False to require the caller
        to have pre-computed every embedding.
    spectral_embedding
        Write a Laplacian eigenvector embedding to
        ``obsm[key_added]``. Default True for API consistency.
    spectral_n_components
        Dimensionality of the spectral embedding. Default 20.
    random_state
        Seeds PCA when auto-computed. The WNN graph itself is
        deterministic given the embeddings.
    key_added
        Prefix for all output keys.
    copy
        Standard scLR semantics.
    """
    if copy:
        ldata = ldata.copy()
    if len(modalities) < 2:
        raise ValidationError(
            f"tl.wnn: need ≥ 2 modalities, got {len(modalities)}."
        )
    for m in modalities:
        if m not in ldata.mod:
            raise ValidationError(
                f"tl.wnn: modality {m!r} not in ldata.mod "
                f"(have {sorted(ldata.mod)})."
            )

    rep_map = _resolve_rep_keys(modalities, rep_keys)
    ncomp_map = _resolve_n_components(modalities, n_components)

    # Ensure each modality has its requested embedding
    for m in modalities:
        rep = rep_map[m]
        ad = resolve_modality(ldata, m)
        if rep not in ad.obsm:
            if not auto_pca:
                raise ValidationError(
                    f"tl.wnn: modality {m!r} has no obsm[{rep!r}] and "
                    "auto_pca=False."
                )
            _ensure_pca(
                ldata, m, rep,
                n_components_hint=ncomp_map[m],
                random_state=random_state,
            )

    # Slice embeddings to the requested component count
    embeddings = [
        _slice_embedding(ldata, m, rep_map[m], ncomp_map[m]) for m in modalities
    ]

    # The WNN computation lives in _stats; this layer only writes results
    wnn_obj = WeightedNearestNeighbors(
        embeddings,
        n_neighbors=n_neighbors,
        n_neighbors_inner=n_neighbors_inner,
        n_neighbors_bw=n_neighbors_bw,
        cross_aggregator=cross_aggregator,
        random_state=random_state,
    ).fit()

    # Write outputs (graph + per-cell modality weights + provenance)
    conn_key = f"{key_added}_connectivities"
    dist_key = f"{key_added}_distances"
    ldata.obsp[conn_key] = wnn_obj.connectivities
    ldata.obsp[dist_key] = wnn_obj.distances
    for m, w in zip(modalities, wnn_obj.weights):
        ldata.obs[f"{m}:{key_added}_weight"] = w.astype(np.float32)

    if spectral_embedding:
        ldata.obsm[key_added] = _spectral_embedding_from_graph(
            wnn_obj.connectivities,
            n_components=spectral_n_components,
            random_state=random_state,
        )

    ldata.uns[key_added] = {
        "connectivities_key": conn_key,
        "distances_key": dist_key,
        "params": {
            "n_neighbors": int(n_neighbors),
            "n_neighbors_inner": int(n_neighbors_inner),
            "n_neighbors_bw": int(n_neighbors_bw),
            "cross_aggregator": cross_aggregator,
            "random_state": int(random_state),
            "spectral_embedding": bool(spectral_embedding),
            "spectral_n_components": int(spectral_n_components),
        },
        "modalities": list(modalities),
        "rep_keys": dict(rep_map),
        "n_components": dict(ncomp_map),
        "use_rep": rep_map[modalities[0]],   # scanpy compatibility
    }
    return ldata if copy else None
