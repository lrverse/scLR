"""Weighted Nearest Neighbors (WNN) — k-modality port.

Faithful Python port of Dylan Kotliar's pyWNN
(``github.com/dylkot/pyWNN``, MIT-licensed; the canonical Python
implementation of Hao et al. 2021, *Cell*, "Integrated analysis of
multimodal single-cell data" — Seurat v4 WNN), adapted from
``omicverse/external/graphvelo/mo.py``. Two changes over the
upstream reference:

1. **k-modality generalisation.** The upstream implementation hard
   codes exactly 2 modalities; this port supports any ``k ≥ 2``. For
   ``k = 2`` the per-cell weights reduce exactly to the upstream
   ``sigmoid(ratio_1 − ratio_0)`` formula because that sigmoid is
   the same as ``softmax([ratio_0, ratio_1])[1]``.
2. **Numerical hardening.** The ``bw − dist_to_nn`` denominator in
   the kernel can collapse to zero on small or degenerate fixtures;
   we clamp it to a small positive value to keep the kernel finite.
   Likewise, ``compute_bw`` raises :class:`StatisticalError` (rather
   than the upstream ``sys.exit``) when a cell has fewer than
   ``n_neighbors_bw`` cells with positive Jaccard similarity, so a
   caller can catch and recover.

The public entry point is :class:`WeightedNearestNeighbors`. The
helpers (``get_nearestneighbor``, ``compute_bw``, ``compute_affinity``,
``dist_from_adj``, ``select_topK``) are kept module-private and
preserve the upstream names so a reader can cross-reference line-by-
line.

This module is private to scLR; the user-facing entry point is
:func:`sclr.tl.wnn`.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn import preprocessing

from sclr._exceptions import StatisticalError


__all__ = ["WeightedNearestNeighbors"]


# ---------------------------------------------------------------------------
# Helpers (pyWNN line-by-line ports, with the upstream names preserved)
# ---------------------------------------------------------------------------


def _get_nearestneighbor(knn_distances: sp.csr_matrix, neighbor: int = 1) -> np.ndarray:
    """For each row of a sparse distance matrix, return the column
    index of the ``neighbor``-th smallest distance.

    Mirrors ``pyWNN.get_nearestneighbor`` (``mo.py`` lines 303-315).
    """
    indices = knn_distances.indices
    indptr = knn_distances.indptr
    data = knn_distances.data
    nn_idx = []
    for i in range(knn_distances.shape[0]):
        cols = indices[indptr[i]:indptr[i + 1]]
        rowvals = data[indptr[i]:indptr[i + 1]]
        idx = np.argsort(rowvals)
        nn_idx.append(cols[idx[neighbor - 1]])
    return np.array(nn_idx)


def _compute_bw(
    knn_adj_with_diag: sp.csr_matrix,
    embedding: np.ndarray,
    n_neighbors_bw: int = 20,
) -> np.ndarray:
    """Per-cell Jaccard-bandwidth (pyWNN ``compute_bw``, ``mo.py``
    lines 318-348). For each cell, finds the
    ``n_neighbors_bw`` cells with the highest Jaccard similarity in
    the K-NN adjacency, then returns the mean Euclidean distance from
    the cell to those cells in the embedding space.

    Raises :class:`StatisticalError` (instead of the upstream
    ``sys.exit``) when fewer than ``n_neighbors_bw`` cells have
    positive Jaccard similarity — the caller can either fall back to
    a global bandwidth or surface the error.
    """
    intersect = knn_adj_with_diag.dot(knn_adj_with_diag.T)
    indices = intersect.indices
    indptr = intersect.indptr
    data = intersect.data
    # Jaccard sim = |A ∩ B| / |A ∪ B|; |A ∪ B| = 2K − |A ∩ B|
    data = data / ((n_neighbors_bw * 2) - data)
    bandwidth = []
    for i in range(intersect.shape[0]):
        cols = indices[indptr[i]:indptr[i + 1]]
        rowvals = data[indptr[i]:indptr[i + 1]]
        idx = np.argsort(rowvals)
        valssort = rowvals[idx]
        numinset = len(cols)
        if numinset < n_neighbors_bw:
            raise StatisticalError(
                f"compute_bw: cell {i} has only {numinset} cells with positive "
                f"Jaccard similarity (need {n_neighbors_bw}). Increase "
                "`n_neighbors_inner`, or reduce `n_neighbors_bw`."
            )
        curval = valssort[n_neighbors_bw]
        num = n_neighbors_bw
        while num < numinset and valssort[num] == curval:
            num += 1
        minjacinset = cols[idx][:num]
        euc_dist = ((embedding[minjacinset, :] - embedding[i, :]) ** 2).sum(axis=1) ** 0.5
        euc_dist_sorted = np.sort(euc_dist)[::-1]
        bandwidth.append(np.mean(euc_dist_sorted[:n_neighbors_bw]))
    return np.array(bandwidth)


def _compute_affinity(
    dist_to_predict: np.ndarray,
    dist_to_nn: np.ndarray,
    bw: np.ndarray,
) -> np.ndarray:
    """``exp((dist_to_nn − dist_to_predict) / (bw − dist_to_nn))``
    after clamping the numerator at zero (i.e. only "predict-worse-
    than-NN" pulls affinity down). pyWNN ``compute_affinity`` lines
    351-356, plus a denominator clamp added here to keep the kernel
    finite on near-degenerate fixtures.
    """
    affinity = dist_to_predict - dist_to_nn
    affinity = np.where(affinity < 0, 0.0, affinity)
    affinity = -affinity
    denom = bw - dist_to_nn
    denom_safe = np.where(denom > 1e-12, denom, 1e-12)
    return np.exp(affinity / denom_safe)


def _dist_from_adj(
    adjacency: sp.csr_matrix,
    embeddings: Sequence[np.ndarray],
    dist_to_nn_per_modality: Sequence[np.ndarray],
) -> list[sp.csr_matrix]:
    """For each (i, j) edge in ``adjacency``, compute, in each
    modality, the L2 distance between embeddings[i] and embeddings[j]
    minus the cell's ``dist_to_nn``. Mirrors ``pyWNN.dist_from_adj``
    (``mo.py`` lines 359-383), generalised to k modalities and
    vectorised over the edge list (no Python-level inner loop).

    A zero residual (``embeddings[i] == embeddings[j]`` along this
    edge with the cell's NN distance being identical) is encoded as
    NaN — the caller handles it by treating that edge's kernel as 1.
    """
    coo = adjacency.tocoo()
    rows = coo.row
    cols = coo.col
    out: list[sp.csr_matrix] = []
    for emb, dist_to_nn in zip(embeddings, dist_to_nn_per_modality):
        deltas = emb[rows] - emb[cols]
        edge_d = np.sqrt((deltas ** 2).sum(axis=1))
        a = edge_d - dist_to_nn[rows]
        # Encode 0 as NaN to match the upstream sentinel (kernel becomes 1)
        a = np.where(a == 0.0, np.nan, a)
        out.append(sp.csr_matrix((a, (rows, cols)), shape=adjacency.shape))
    return out


def _select_topK(dist: sp.csr_matrix, n_neighbors: int) -> sp.csr_matrix:
    """For each row of a weighted distance matrix, keep the top-K
    entries with the largest weight. pyWNN ``select_topK`` lines
    386-409, line-for-line (no algorithm change).
    """
    indices = dist.indices
    indptr = dist.indptr
    data = dist.data
    nrows = dist.shape[0]
    final_data = []
    final_col_ind = []
    for i in range(nrows):
        cols = indices[indptr[i]:indptr[i + 1]]
        rowvals = data[indptr[i]:indptr[i + 1]]
        idx = np.argsort(rowvals)
        final_data.append(rowvals[idx[(-1 * n_neighbors):]])
        final_col_ind.append(cols[idx[(-1 * n_neighbors):]])
    final_data = np.concatenate(final_data)
    final_col_ind = np.concatenate(final_col_ind)
    final_row_ind = np.tile(np.arange(nrows), (n_neighbors, 1)).reshape(-1, order="F")
    return sp.csr_matrix(
        (final_data, (final_row_ind, final_col_ind)),
        shape=(nrows, dist.shape[1]),
    )


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------


class WeightedNearestNeighbors:
    """k-modality Weighted Nearest Neighbors graph (Hao 2021).

    The pipeline:

    1. L2-normalise each per-modality embedding (already a reduced
       PCA/LSI matrix on input).
    2. Compute per-modality K-NN graph at ``n_neighbors`` and at a
       wider ``n_neighbors_inner`` (default 200, pyWNN canonical) for
       union-adjacency construction.
    3. For each cell, derive per-modality bandwidth (Jaccard-based)
       and distance-to-NN.
    4. Compute per-cell, per-modality weights by comparing how well
       each modality's K-NN reconstructs the cell vs the other
       modalities' K-NN.  For k = 2, this reduces to pyWNN's
       ``sigmoid(ratio_1 − ratio_0)``; for k ≥ 3 it is the natural
       softmax over per-modality affinity ratios with the cross-
       comparison aggregated by ``max`` (Seurat / Hao default) or
       ``mean``.
    5. Build the union of all modalities' ``n_neighbors_inner``
       adjacencies; project per-edge distances back from each
       modality's embedding with the kernel
       ``exp(−Δ / (bw − dist_to_nn))``; weight by per-cell modality
       weights; sum; pick top-K → final WNN graph.

    Parameters
    ----------
    embeddings
        Sequence of ``(n_cells, n_components_i)`` arrays. All must
        share the same ``n_cells`` (LongData enforces this on input).
    n_neighbors
        K for the final WNN graph (and the per-modality "inner" K-NN
        used for the reconstruction probe).
    n_neighbors_inner
        K for the per-modality wide K-NN used to form the union
        adjacency. pyWNN canonical = 200.
    n_neighbors_bw
        K for the Jaccard-bandwidth step. pyWNN canonical = 20.
        Must be ≤ ``n_neighbors_inner``.
    cross_aggregator
        How to aggregate ``cross_affinity_{i,j}`` over ``j ≠ i`` for
        k ≥ 3:

        - ``"max"`` (default; Seurat / Hao canonical) — pick the
          single best alternative modality.
        - ``"mean"`` — average across alternatives. Smoother but no
          longer matches Seurat exactly.
    random_state
        Forwarded to :func:`sklearn.neighbors.NearestNeighbors`'s
        randomised KD-tree initialisation indirectly (NN itself is
        deterministic; the seed is recorded for provenance).

    Attributes (after :meth:`fit`)
    ------------------------------
    weights
        ``list[np.ndarray]`` of length k. ``weights[i]`` is the per-cell
        modality-i weight; ``sum_i weights[i] = 1`` for every cell.
    connectivities
        Sparse ``(n_cells, n_cells)`` WNN graph; top-K weighted edges.
    distances
        Sparse ``(n_cells, n_cells)`` paired distances (cosine-flavoured
        transform of the WNN weights, in ``[0, 1]``).
    """

    def __init__(
        self,
        embeddings: Sequence[np.ndarray],
        *,
        n_neighbors: int = 30,
        n_neighbors_inner: int = 200,
        n_neighbors_bw: int = 20,
        cross_aggregator: Literal["max", "mean"] = "max",
        random_state: int = 0,
    ) -> None:
        if len(embeddings) < 2:
            raise ValueError(
                f"WNN: need ≥ 2 modalities, got {len(embeddings)}."
            )
        n_cells_set = {emb.shape[0] for emb in embeddings}
        if len(n_cells_set) != 1:
            raise ValueError(
                f"WNN: per-modality embeddings must share n_cells; "
                f"got {sorted(n_cells_set)}."
            )
        n_cells = n_cells_set.pop()
        if n_neighbors <= 0 or n_neighbors >= n_cells:
            raise ValueError(
                f"WNN: invalid n_neighbors={n_neighbors} for n_cells={n_cells}."
            )
        if n_neighbors_inner < n_neighbors_bw:
            raise ValueError(
                f"WNN: n_neighbors_inner={n_neighbors_inner} must be "
                f"≥ n_neighbors_bw={n_neighbors_bw}."
            )
        if n_neighbors_inner >= n_cells:
            raise ValueError(
                f"WNN: n_neighbors_inner={n_neighbors_inner} must be "
                f"< n_cells={n_cells}."
            )
        if cross_aggregator not in ("max", "mean"):
            raise ValueError(
                f"WNN: cross_aggregator={cross_aggregator!r} must be "
                "'max' or 'mean'."
            )

        self.n_modalities = len(embeddings)
        self.n_cells = n_cells
        self.n_neighbors = int(n_neighbors)
        self.n_neighbors_inner = int(n_neighbors_inner)
        self.n_neighbors_bw = int(n_neighbors_bw)
        self.cross_aggregator = cross_aggregator
        self.random_state = int(random_state)

        # L2-normalise each embedding (pyWNN ``__init__`` line 430)
        self.embeddings_norm: list[np.ndarray] = [
            preprocessing.normalize(emb.astype(np.float64)) for emb in embeddings
        ]

        # Per-modality K-NN graphs (small K and wide K)
        self._knn_inner: list[sp.csr_matrix] = []
        self._knn_K: list[sp.csr_matrix] = []
        self.nn_first_idx: list[np.ndarray] = []
        self.dist_to_nn: list[np.ndarray] = []
        self.nn_adj_K: list[sp.csr_matrix] = []
        self.bandwidth: list[np.ndarray] = []

        from sklearn.neighbors import NearestNeighbors
        for emb in self.embeddings_norm:
            # K-NN at small K
            knn_K = self._knn_distance_matrix(
                emb, n_neighbors=self.n_neighbors, NN_cls=NearestNeighbors,
            )
            self._knn_K.append(knn_K)
            # K-NN at wider K (for union adjacency)
            knn_inner = self._knn_distance_matrix(
                emb, n_neighbors=self.n_neighbors_inner, NN_cls=NearestNeighbors,
            )
            self._knn_inner.append(knn_inner)
            # Per-cell first nearest neighbour (excluding self)
            nn = _get_nearestneighbor(knn_K, neighbor=1)
            self.nn_first_idx.append(nn)
            # Per-cell distance to its nearest neighbour in this embedding
            dist_to_nn = np.sqrt(((emb - emb[nn, :]) ** 2).sum(axis=1))
            self.dist_to_nn.append(dist_to_nn)
            # K-NN adjacency (binary)
            nn_adj = (knn_K > 0).astype(int)
            self.nn_adj_K.append(nn_adj)
            # Per-cell bandwidth (Jaccard-based) — needs adjacency with diag
            nn_adj_wdiag = nn_adj.copy()
            nn_adj_wdiag.setdiag(1)
            bw = _compute_bw(
                nn_adj_wdiag.tocsr(), emb, n_neighbors_bw=self.n_neighbors_bw,
            )
            self.bandwidth.append(bw)

        # Filled by .fit()
        self.weights: Optional[list[np.ndarray]] = None
        self.connectivities: Optional[sp.csr_matrix] = None
        self.distances: Optional[sp.csr_matrix] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _knn_distance_matrix(
        emb: np.ndarray, *, n_neighbors: int, NN_cls,
    ) -> sp.csr_matrix:
        """Sparse (n_cells, n_cells) distance matrix; self-loop excluded.

        Returns the SAME shape and orientation as ``sklearn``'s
        ``kneighbors_graph(mode='distance')`` — what pyWNN consumes.
        """
        nn = NN_cls(n_neighbors=n_neighbors + 1, metric="euclidean")
        nn.fit(emb)
        knn = nn.kneighbors_graph(emb, mode="distance")
        # Remove the self-loop (always the diagonal with distance 0)
        knn.setdiag(0)
        knn.eliminate_zeros()
        return knn.tocsr()

    # ------------------------------------------------------------------
    # Step 1: per-cell modality weights
    # ------------------------------------------------------------------

    def _compute_weights(self) -> None:
        """Per-cell, per-modality weight via affinity-ratio softmax."""
        k = self.n_modalities
        within_aff: list[np.ndarray] = []
        cross_aff_per_modality: list[list[np.ndarray]] = []

        # For each modality i, compute within-affinity and cross-affinity
        # using every other modality j's K-NN as the "alternative" predictor.
        for i, emb_i in enumerate(self.embeddings_norm):
            nn_adj_i = self.nn_adj_K[i]
            # within: predict emb_i[c] from average of its K-NN in modality i
            within_predict = nn_adj_i.dot(emb_i) / max(self.n_neighbors - 1, 1)
            within_dist = np.sqrt(((emb_i - within_predict) ** 2).sum(axis=1))
            within_a = _compute_affinity(
                within_dist, self.dist_to_nn[i], self.bandwidth[i],
            )
            within_aff.append(within_a)

            cross_for_i = []
            for j in range(k):
                if j == i:
                    continue
                nn_adj_j = self.nn_adj_K[j]
                cross_predict = nn_adj_j.dot(emb_i) / max(self.n_neighbors - 1, 1)
                cross_dist = np.sqrt(((emb_i - cross_predict) ** 2).sum(axis=1))
                cross_a = _compute_affinity(
                    cross_dist, self.dist_to_nn[i], self.bandwidth[i],
                )
                cross_for_i.append(cross_a)
            cross_aff_per_modality.append(cross_for_i)

        eps = 1e-4  # pyWNN ``compute_weights`` uses 0.0001
        ratios: list[np.ndarray] = []
        for i in range(k):
            stack_cross = np.stack(cross_aff_per_modality[i], axis=0)
            agg_cross = (
                stack_cross.max(axis=0)
                if self.cross_aggregator == "max"
                else stack_cross.mean(axis=0)
            )
            ratios.append(within_aff[i] / (agg_cross + eps))

        # Softmax over modalities. log-softmax style for numerical safety.
        # For k = 2, this is identical to pyWNN's sigmoid(ratio_1 − ratio_0).
        R = np.stack(ratios, axis=0)
        R = R - R.max(axis=0, keepdims=True)
        exp_R = np.exp(R)
        denom = exp_R.sum(axis=0, keepdims=True)
        w = exp_R / denom
        self.weights = [w[i] for i in range(k)]

    # ------------------------------------------------------------------
    # Step 2: union adjacency + per-edge kernel + weighted sum
    # ------------------------------------------------------------------

    def fit(self) -> "WeightedNearestNeighbors":
        """Compute weights and WNN graph. Idempotent."""
        self._compute_weights()

        # Union of every modality's wide (n_neighbors_inner) adjacency
        union_adj = None
        for knn_inner in self._knn_inner:
            adj = (knn_inner > 0).astype(int)
            union_adj = adj if union_adj is None else (union_adj + adj)
        union_adj = (union_adj > 0).astype(int).tocsr()

        # Per-edge distances in each modality's normalised space
        edge_dists = _dist_from_adj(
            union_adj, self.embeddings_norm, self.dist_to_nn,
        )

        # Apply per-cell kernel and per-cell modality weight; sum across modalities.
        weighted = sp.csr_matrix(union_adj.shape, dtype=np.float64)
        assert self.weights is not None
        for i, edge_d in enumerate(edge_dists):
            denom = self.bandwidth[i] - self.dist_to_nn[i]
            denom_safe = np.where(denom > 1e-12, denom, 1e-12)
            # kernel: exp(-Δ / denom_safe[row]); applied row-wise via diag
            scaled = sp.diags(-1.0 / denom_safe, format="csr").dot(edge_d)
            scaled.data = np.exp(scaled.data)
            # NaN sentinel from _dist_from_adj (Δ == 0) → kernel = 1
            scaled.data[np.isnan(scaled.data)] = 1.0
            weighted += sp.diags(self.weights[i]).dot(scaled)

        # Top-K selection — the canonical WNN graph
        wnn = _select_topK(weighted, n_neighbors=self.n_neighbors)
        self.connectivities = wnn

        # Distance encoding: sqrt(max(0, (1 - x) / 2)) ∈ [0, 1]
        wnn_d = wnn.copy()
        x = (1.0 - wnn_d.data) / 2.0
        x = np.clip(x, 0.0, 1.0)
        wnn_d.data = np.sqrt(x)
        self.distances = wnn_d

        return self
