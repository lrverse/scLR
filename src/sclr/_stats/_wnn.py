"""Weighted Nearest Neighbors across k >= 2 modalities (Hao et al. 2021).

Generalises the two-modality WNN formulation to arbitrary ``k >= 2``
modalities: per-cell modality weights are a softmax over the within-to-best-
cross affinity ratios (which for ``k = 2`` equals ``sigmoid(r_0 - r_1)``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from sklearn import preprocessing
from sklearn.neighbors import NearestNeighbors

__all__ = ["WeightedNearestNeighbors"]

_EPS = 1e-12
_EDGE_BLOCK = 256_000


def _adj_from_indices(indices: np.ndarray, n: int) -> sp.csr_matrix:
    """Build an ``(n, n)`` 0/1 CSR adjacency matrix from an ``(n, k)`` neighbour index array."""
    k = indices.shape[1]
    indptr = np.arange(0, (n + 1) * k, k, dtype=np.int64)
    data = np.ones(n * k, dtype=np.int64)
    return sp.csr_matrix((data, indices.ravel().astype(np.int64), indptr), shape=(n, n))


def _chunked_edge_dist(emb: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Euclidean distance ``||emb[rows] - emb[cols]||_2`` computed in bounded-memory chunks."""
    m = len(rows)
    out = np.empty(m, dtype=np.float64)
    for start in range(0, m, _EDGE_BLOCK):
        end = min(start + _EDGE_BLOCK, m)
        diff = emb[rows[start:end]] - emb[cols[start:end]]
        out[start:end] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    return out


def _bandwidth(adj: sp.csr_matrix, emb: np.ndarray, n_bw: int) -> np.ndarray:
    """Compute the per-cell kernel bandwidth (Seurat / Hao et al. 2021).

    The bandwidth is the mean Euclidean distance to the ``n_i = min(n_bw, deg_snn)``
    farthest cells among those with the lowest non-zero Jaccard overlap of kNN
    sets (ties at the ``n_i``-th smallest Jaccard included).
    """
    n = adj.shape[0]
    inter = (adj @ adj.T).tocsr()
    deg = np.asarray(adj.sum(axis=1), dtype=np.float64).ravel()
    counts = np.diff(inter.indptr)
    rows = np.repeat(np.arange(n, dtype=np.int64), counts)
    cols = inter.indices
    jac = inter.data / (deg[rows] + deg[cols] - inter.data)

    order = np.lexsort((jac, rows))
    rows, cols, jac = rows[order], cols[order], jac[order]
    n_i = np.minimum(n_bw, counts)
    cutoff = jac[inter.indptr[:-1] + (n_i - 1)]
    keep = jac <= cutoff[rows]
    rows, cols = rows[keep], cols[keep]

    dist = _chunked_edge_dist(emb, rows, cols)
    order = np.lexsort((-dist, rows))
    rows, dist = rows[order], dist[order]
    rank = np.arange(len(rows)) - np.searchsorted(rows, rows)
    top = rank < n_i[rows]
    return np.bincount(rows[top], weights=dist[top], minlength=n) / n_i


def _affinity(dist: np.ndarray, dist_to_nn: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """``exp(-max(dist - dist_to_nn, 0) / max(bw - dist_to_nn, _EPS))``."""
    delta = np.maximum(dist - dist_to_nn, 0.0)
    return np.exp(-delta / np.maximum(bw - dist_to_nn, _EPS))


def _top_k_rows(
    rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n: int, k: int,
) -> sp.csr_matrix:
    """Keep the ``k`` largest entries of every row (deterministic tie-breaking by column index)."""
    order = np.lexsort((cols, -vals, rows))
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
        edges (Seurat / pyWNN default: 200).
    n_neighbors_bw
        Neighbours averaged into each cell's kernel bandwidth (default: 20).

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
        if not (0 < n_neighbors_bw < self.n_cells):
            msg = f"need 0 < n_neighbors_bw={n_neighbors_bw} < n_cells={self.n_cells}"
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

        # Single kNN query per modality at n_neighbors_inner (X=None excludes self
        # cleanly even when cells share identical embeddings, preserving 0.0 distances).
        idxs_inner: list[np.ndarray] = []
        for e in embs:
            nn = NearestNeighbors(n_neighbors=self.n_neighbors_inner, metric="euclidean").fit(e)
            _, idx = nn.kneighbors()
            idxs_inner.append(idx)

        dist_to_nn = [
            np.sqrt(np.einsum("ij,ij->i", diff := e - e[idx[:, 0]], diff))
            for e, idx in zip(embs, idxs_inner, strict=True)
        ]
        nn_adj = [_adj_from_indices(idx[:, :K], n) for idx in idxs_inner]

        bandwidth = []
        for adj, e in zip(nn_adj, embs, strict=True):
            with_diag = adj.copy()
            with_diag.setdiag(1)
            bandwidth.append(_bandwidth(with_diag.tocsr(), e, self.n_neighbors_bw))

        # Each modality predicts a cell from the mean of its K non-self neighbours;
        # the ratio of within-modality affinity to best cross-modality affinity
        # yields the per-cell modality weight after a softmax.
        def predict_dist(emb: np.ndarray, adj: sp.csr_matrix) -> np.ndarray:
            return np.linalg.norm(emb - (adj @ emb) / K, axis=1)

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

        union = sum((_adj_from_indices(idx, n) for idx in idxs_inner), sp.csr_matrix((n, n), dtype=np.int64))
        union = (union > 0).tocoo()
        rows, cols = union.row.astype(np.int64), union.col.astype(np.int64)
        weighted = np.zeros(len(rows), dtype=np.float64)
        for i, e in enumerate(embs):
            for start in range(0, len(rows), _EDGE_BLOCK):
                end = min(start + _EDGE_BLOCK, len(rows))
                r_blk = rows[start:end]
                c_blk = cols[start:end]
                diff = e[r_blk] - e[c_blk]
                dist = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                weighted[start:end] += w[i][r_blk] * _affinity(dist, dist_to_nn[i][r_blk], bandwidth[i][r_blk])

        self.connectivities = _top_k_rows(rows, cols, weighted, n, K)
        self.distances = self.connectivities.copy()
        self.distances.data = np.sqrt(np.clip((1.0 - self.distances.data) / 2.0, 0.0, 1.0))
        return self
