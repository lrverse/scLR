"""Weighted Nearest Neighbors across k >= 2 modalities (Hao et al. 2021).

Port of pyWNN (``github.com/dylkot/pyWNN``, MIT) generalised from two
modalities to k: per-cell modality weights are a softmax over the
within/cross affinity ratios, which for k = 2 equals pyWNN's
``sigmoid(ratio_1 - ratio_0)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from sklearn import preprocessing
from sklearn.neighbors import NearestNeighbors

__all__ = ["WeightedNearestNeighbors"]

_EPS = 1e-12


def _row_ids(m: sp.csr_matrix) -> np.ndarray:
    return np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))


def _knn_distances(emb: np.ndarray, n_neighbors: int) -> sp.csr_matrix:
    """Compute sparse Euclidean distances to each cell's ``n_neighbors`` nearest other cells."""
    knn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(emb)
    knn = knn.kneighbors_graph(emb, mode="distance")
    knn.setdiag(0)
    knn.eliminate_zeros()
    return knn.tocsr()


def _nearest_index(knn: sp.csr_matrix) -> np.ndarray:
    """Column of the smallest entry in every row."""
    order = np.lexsort((knn.data, _row_ids(knn)))
    return knn.indices[order[knn.indptr[:-1]]]


def _bandwidth(adj: sp.csr_matrix, emb: np.ndarray, n_bw: int) -> np.ndarray:
    """Compute the per-cell kernel bandwidth.

    The bandwidth is the mean Euclidean distance to the ``n_bw`` farthest
    among the cells with the lowest Jaccard overlap of kNN sets (ties at
    the cut-off included).
    """
    inter = (adj @ adj.T).tocsr()
    jac = inter.data / (2 * n_bw - inter.data)
    rows = _row_ids(inter)
    counts = np.diff(inter.indptr)
    if counts.min() <= n_bw:
        msg = (
            f"a cell shares neighbours with only {counts.min()} cells; "
            f"n_neighbors_bw={n_bw} needs more. Raise n_neighbors or lower "
            "n_neighbors_bw"
        )
        raise ValueError(msg)
    order = np.lexsort((jac, rows))
    rows, cols, jac = rows[order], inter.indices[order], jac[order]
    cutoff = jac[inter.indptr[:-1] + n_bw]
    keep = jac <= cutoff[rows]
    rows, cols = rows[keep], cols[keep]
    dist = np.linalg.norm(emb[rows] - emb[cols], axis=1)
    order = np.lexsort((-dist, rows))
    rows, dist = rows[order], dist[order]
    rank = np.arange(len(rows)) - np.searchsorted(rows, rows)
    top = rank < n_bw
    return np.bincount(rows[top], weights=dist[top], minlength=adj.shape[0]) / n_bw


def _affinity(dist: np.ndarray, dist_to_nn: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """``exp(-max(dist - dist_to_nn, 0) / (bw - dist_to_nn))``."""
    delta = np.maximum(dist - dist_to_nn, 0.0)
    return np.exp(-delta / np.maximum(bw - dist_to_nn, _EPS))


def _top_k_rows(
    rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n: int, k: int,
) -> sp.csr_matrix:
    """Keep the ``k`` largest entries of every row."""
    order = np.lexsort((-vals, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    rank = np.arange(len(rows)) - np.searchsorted(rows, rows)
    keep = rank < k
    return sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n, n))


class WeightedNearestNeighbors:
    """WNN graph over per-modality embeddings.

    Parameters
    ----------
    embeddings
        One ``(n_cells, n_components)`` array per modality, cells in the
        same order; each is L2-normalised per cell.
    n_neighbors
        K of the final graph and of the per-modality kNN used for the
        reconstruction affinities.
    n_neighbors_inner
        K of the per-modality wide kNN whose union supplies the candidate
        edges (pyWNN: 200).
    n_neighbors_bw
        Neighbours averaged into each cell's kernel bandwidth (pyWNN: 20).

    Attributes
    ----------
    weights
        Per-cell modality weights, one array per modality, summing to 1.
    connectivities
        ``(n_cells, n_cells)`` top-K weighted affinities.
    distances
        ``sqrt((1 - affinity) / 2)`` on the same edges.
    """

    def __init__(
        self,
        embeddings: Sequence[np.ndarray],
        *,
        n_neighbors: int = 30,
        n_neighbors_inner: int = 200,
        n_neighbors_bw: int = 20,
    ) -> None:
        n_cells = {int(e.shape[0]) for e in embeddings}
        if len(embeddings) < 2 or len(n_cells) != 1:
            msg = "need at least two embeddings with the same number of cells"
            raise ValueError(msg)
        self.n_cells = n_cells.pop()
        if not (0 < n_neighbors <= n_neighbors_inner < self.n_cells):
            msg = (
                f"need 0 < n_neighbors={n_neighbors} <= "
                f"n_neighbors_inner={n_neighbors_inner} < n_cells={self.n_cells}"
            )
            raise ValueError(msg)
        self.n_neighbors = int(n_neighbors)
        self.n_neighbors_inner = int(n_neighbors_inner)
        self.n_neighbors_bw = int(n_neighbors_bw)
        self.embeddings_norm = [
            preprocessing.normalize(np.asarray(e, dtype=np.float64)) for e in embeddings
        ]
        self.weights: list[np.ndarray] | None = None
        self.connectivities: sp.csr_matrix | None = None
        self.distances: sp.csr_matrix | None = None

    def fit(self) -> WeightedNearestNeighbors:
        embs = self.embeddings_norm
        k_mod = len(embs)
        n = self.n_cells
        K = self.n_neighbors

        knn_K = [_knn_distances(e, K) for e in embs]
        nn_adj = [(g > 0).astype(np.int64) for g in knn_K]
        dist_to_nn = [
            np.linalg.norm(e - e[_nearest_index(g)], axis=1)
            for e, g in zip(embs, knn_K, strict=False)
        ]
        bandwidth = []
        for adj, e in zip(nn_adj, embs, strict=False):
            with_diag = adj.copy()
            with_diag.setdiag(1)
            bandwidth.append(_bandwidth(with_diag.tocsr(), e, self.n_neighbors_bw))

        # Each modality predicts a cell from its kNN mean; the ratio of
        # the within-modality affinity to the best cross-modality one
        # becomes that modality's weight after a softmax.
        def predict_dist(emb: np.ndarray, adj: sp.csr_matrix) -> np.ndarray:
            return np.linalg.norm(emb - adj @ emb / max(K - 1, 1), axis=1)

        ratios = []
        for i, e in enumerate(embs):
            within = _affinity(predict_dist(e, nn_adj[i]), dist_to_nn[i], bandwidth[i])
            cross = np.max(
                [
                    _affinity(predict_dist(e, nn_adj[j]), dist_to_nn[i], bandwidth[i])
                    for j in range(k_mod) if j != i
                ],
                axis=0,
            )
            ratios.append(within / (cross + 1e-4))
        R = np.stack(ratios, axis=0)
        R -= R.max(axis=0, keepdims=True)
        w = np.exp(R)
        w /= w.sum(axis=0, keepdims=True)
        self.weights = [w[i] for i in range(k_mod)]

        union = sum((_knn_distances(e, self.n_neighbors_inner) > 0).astype(np.int64) for e in embs)
        union = (union > 0).tocoo()
        rows, cols = union.row, union.col
        weighted = np.zeros(len(rows), dtype=np.float64)
        for i, e in enumerate(embs):
            denom = np.maximum(bandwidth[i] - dist_to_nn[i], _EPS)
            delta = np.linalg.norm(e[rows] - e[cols], axis=1) - dist_to_nn[i][rows]
            weighted += w[i][rows] * np.exp(-delta / denom[rows])

        self.connectivities = _top_k_rows(rows, cols, weighted, n, K)
        self.distances = self.connectivities.copy()
        self.distances.data = np.sqrt(np.clip((1.0 - self.distances.data) / 2.0, 0.0, 1.0))
        return self
