"""KNN spatial weights and NaN-tolerant Moran's I with a permutation p-value."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

__all__ = [
    "knn_spatial_weights",
    "morans_I_permutation_p",
]


def knn_spatial_weights(
    coords: np.ndarray, *, k: int, row_normalize: bool = True,
) -> sp.csr_matrix:
    """``(n, n)`` KNN adjacency with ``k`` neighbours per row, row-normalised by default.

    The diagonal is excluded even when cells share a coordinate: self is
    located explicitly among the ``k + 1`` nearest candidates and dropped,
    so a duplicated spot never produces a self-loop.
    """
    n = coords.shape[0]
    if k <= 0 or k >= n:
        msg = f"invalid k={k} for n_cells={n}."
        raise ValueError(msg)
    _, nn_idx = cKDTree(coords).query(coords, k=k + 1)
    order = np.argsort(nn_idx == np.arange(n)[:, None], axis=1, kind="stable")
    rows = np.repeat(np.arange(n), k)
    cols = np.take_along_axis(nn_idx, order, axis=1)[:, :k].ravel()
    W = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    if row_normalize:
        W = sp.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W
    return W.tocsr()


def morans_I_permutation_p(
    x: np.ndarray,
    *,
    W: sp.csr_matrix,
    n_permutations: int,
    rng: np.random.Generator,
    cluster_labels: np.ndarray | None = None,
    batch_size: int = 256,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """``(I_obs, p_value)`` for Moran's I by permuting the observed values.

    NaN cells are dropped from the rows and columns of ``W`` (rows are not
    re-standardised) and stay fixed; the observed values are shuffled
    among the remaining cells — within cluster when ``cluster_labels`` is
    given. ``alternative="greater"`` tests positive autocorrelation only
    and reports ``p = 1`` for ``I ≤ 0``. Fewer than 3 cells, zero
    variance or fewer than 10 finite null draws give NaN.
    """
    if alternative not in ("two-sided", "greater"):
        msg = f"alternative={alternative!r}; expected 'two-sided' or 'greater'."
        raise ValueError(msg)
    x = np.asarray(x, dtype=np.float64)
    finite = ~np.isnan(x)
    n = int(finite.sum())
    if n < 3:
        return float("nan"), float("nan")
    W_sub = W if n == x.size else W[finite][:, finite]
    xc = x[finite] - x[finite].mean()
    denom = float(xc @ xc)
    S0 = float(W_sub.sum())
    if denom <= 0.0 or S0 <= 0.0:
        return float("nan"), float("nan")
    scale = (n / S0) / denom
    I_obs = scale * float(xc @ (W_sub @ xc))
    if not np.isfinite(I_obs):
        return I_obs, float("nan")

    groups = None
    if cluster_labels is not None:
        labels = np.asarray(cluster_labels)[finite]
        groups = [idx for g in np.unique(labels) if (idx := np.flatnonzero(labels == g)).size > 1]
    W_csc = sp.csc_matrix(W_sub)
    null = np.empty(n_permutations, dtype=np.float64)
    done = 0
    while done < n_permutations:
        b = min(batch_size, n_permutations - done)
        P = np.tile(xc, (b, 1))
        if groups is None:
            P = rng.permuted(P, axis=1)
        else:
            for idx in groups:
                P[:, idx] = rng.permuted(P[:, idx], axis=1)
        WP = np.asarray(W_csc @ P.T)
        null[done:done + b] = scale * np.einsum("bn,nb->b", P, WP)
        done += b
    null = null[np.isfinite(null)]
    if null.size < 10:
        return I_obs, float("nan")
    if alternative == "greater":
        if I_obs <= 0.0:
            return I_obs, 1.0
        k = int(np.sum(null >= I_obs))
    else:
        k = int(np.sum(np.abs(null) >= abs(I_obs)))
    return I_obs, float((k + 1) / (null.size + 1))
