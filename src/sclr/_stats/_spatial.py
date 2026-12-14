"""KNN spatial weights and NaN-tolerant Moran's I with a permutation p-value."""

from __future__ import annotations

import numpy as np
import pandas as pd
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
    cols = np.take_along_axis(nn_idx, order, axis=1)[:, :k].ravel().astype(np.int64)
    indptr = np.arange(0, (n + 1) * k, k, dtype=np.int64)
    val = (1.0 / k) if row_normalize else 1.0
    data = np.full(n * k, val, dtype=np.float64)
    return sp.csr_matrix((data, cols, indptr), shape=(n, n))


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
    """``(I_obs, p_value)`` for Moran's I by permuting the observed finite values.

    Non-finite cells are dropped from the rows and columns of ``W`` (rows are
    not re-standardised) and stay fixed; the remaining values are shuffled —
    within cluster when ``cluster_labels`` is given. ``alternative="two-sided"``
    uses the equal-tailed permutation p-value ``min(2*(min(ge, le)+1)/(B+1), 1)``
    (matching ``esda``); ``alternative="greater"`` tests positive
    autocorrelation (and short-circuits to ``p = 1.0`` when ``I_obs <= 0``
    without ``cluster_labels``). Fewer than 3 cells, constant values, zero
    weights, no permutable cluster, or fewer than 10 finite null draws give NaN.
    """
    if alternative not in ("two-sided", "greater"):
        msg = f"alternative={alternative!r}; expected 'two-sided' or 'greater'."
        raise ValueError(msg)
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    n = int(finite.sum())
    if n < 3:
        return float("nan"), float("nan")
    xv = x[finite]
    if xv.min() == xv.max():
        return float("nan"), float("nan")
    W_sub = W if n == x.size else W[finite][:, finite]
    W_sub = W_sub.tocsr()
    xc = xv - xv.mean()
    denom = float(xc @ xc)
    S0 = float(W_sub.sum())
    if denom <= 0.0 or S0 <= 0.0:
        return float("nan"), float("nan")
    scale = (n / S0) / denom
    I_obs = scale * float(xc @ (W_sub @ xc))
    if not np.isfinite(I_obs) or n_permutations < 10:
        return I_obs, float("nan")
    if alternative == "greater" and cluster_labels is None and I_obs <= 0.0:
        return I_obs, 1.0

    groups = None
    if cluster_labels is not None:
        lbl = pd.Series(np.asarray(cluster_labels)[finite])
        codes, uniques = pd.factorize(lbl, use_na_sentinel=True)
        groups = [idx for c in range(len(uniques)) if (idx := np.flatnonzero(codes == c)).size > 1]
        if not groups:
            return I_obs, float("nan")

    null = np.empty(n_permutations, dtype=np.float64)
    P_buf = np.empty((n, min(batch_size, n_permutations)), dtype=np.float64)
    done = 0
    while done < n_permutations:
        b = min(batch_size, n_permutations - done)
        P = P_buf[:, :b]
        P[:] = xc[:, None]
        if groups is None:
            rng.permuted(P, axis=0, out=P)
        else:
            for idx in groups:
                P[idx, :] = rng.permuted(P[idx, :], axis=0)
        WP = W_sub @ P
        null[done:done + b] = scale * np.einsum("nb,nb->b", P, WP)
        done += b
    null = null[np.isfinite(null)]
    if null.size < 10:
        return I_obs, float("nan")
    if alternative == "greater":
        k = int(np.sum(null >= I_obs))
        return I_obs, float((k + 1) / (null.size + 1))
    ge = int(np.sum(null >= I_obs))
    le = int(np.sum(null <= I_obs))
    return I_obs, float(min(2.0 * (min(ge, le) + 1) / (null.size + 1), 1.0))
