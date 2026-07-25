"""Spatial autocorrelation primitives (NaN-tolerant Moran's I + KNN
spatial weights). HSIC kernels are routed through
:mod:`sclr.ext.splisosm` rather than re-derived here.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


__all__ = [
    "knn_spatial_weights",
    "morans_I",
    "morans_I_permutation_p",
]


def knn_spatial_weights(
    coords: np.ndarray, *, k: int, row_normalize: bool = True,
) -> sp.csr_matrix:
    """K-nearest-neighbour spatial weights matrix.

    Each row keeps ``k`` neighbour edges with weight 1; if
    ``row_normalize=True`` (default — Moran's-I convention) weights
    are scaled so each row sums to 1. The diagonal is excluded.

    Parameters
    ----------
    coords
        ``(n_cells, d)`` spatial coordinates.
    k
        Number of neighbours.
    row_normalize
        Default ``True``. False yields a binary KNN adjacency, useful
        for HSIC tests that prefer their own kernel.
    """
    n = coords.shape[0]
    if k <= 0 or k >= n:
        raise ValueError(f"knn_spatial_weights: invalid k={k} for n_cells={n}.")
    tree = cKDTree(coords)
    # k+1 because the point itself is always its own NN at distance 0
    _, nn_idx = tree.query(coords, k=k + 1)
    rows = np.repeat(np.arange(n), k)
    cols = nn_idx[:, 1:].ravel()  # drop self
    data = np.ones(len(rows), dtype=np.float64)
    W = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    if row_normalize:
        row_sums = np.asarray(W.sum(axis=1)).ravel()
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        diag = sp.diags(1.0 / row_sums)
        W = diag @ W
    return W.tocsr()


def morans_I(
    x: np.ndarray, *, W: sp.csr_matrix,
) -> float:
    """Moran's I for one feature vector with the given spatial weights.

    Standard formula::

        I = (n / S0) · Σ_ij w_ij (x_i − x̄)(x_j − x̄) / Σ_i (x_i − x̄)²

    where ``S0 = Σ_ij w_ij`` is the sum of all weights. The
    NaN-tolerant policy: NaN entries are excluded from both the
    numerator and denominator by masking the corresponding rows /
    columns of ``W`` (and renormalising ``S0``).
    """
    x = np.asarray(x, dtype=np.float64)
    finite = ~np.isnan(x)
    n = int(finite.sum())
    if n < 3:
        return float("nan")
    W_sub = W[finite][:, finite]
    x_sub = x[finite]
    x_centered = x_sub - x_sub.mean()
    denom = float((x_centered ** 2).sum())
    if denom <= 0.0:
        return float("nan")
    S0 = float(W_sub.sum())
    if S0 <= 0.0:
        return float("nan")
    numer = float(x_centered @ (W_sub @ x_centered))
    return (n / S0) * (numer / denom)


def morans_I_permutation_p(
    x: np.ndarray, *, W: sp.csr_matrix, n_permutations: int,
    rng: np.random.Generator,
    cluster_labels: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Permutation p-value for Moran's I.

    Permutes the values among cells (within cluster if ``cluster_labels``
    given) ``n_permutations`` times, recomputes Moran's I, and returns
    the two-sided p-value::

        p = (1 + Σ 𝟙{|I_null| ≥ |I_obs|}) / (n_permutations + 1)

    The cluster-constrained variant addresses the Slide-tags [49]
    confounder: under a global label shuffle a cell-type-specific
    spatial pattern can leak into per-feature significance; constraining
    to within-cluster permutations strips the global cell-type signal.

    Returns
    -------
    (I_obs, p_value)
    """
    I_obs = morans_I(x, W=W)
    if not np.isfinite(I_obs):
        return I_obs, float("nan")
    null_stats = np.empty(n_permutations, dtype=np.float64)
    if cluster_labels is None:
        for k in range(n_permutations):
            shuffled = x[rng.permutation(x.size)]
            null_stats[k] = morans_I(shuffled, W=W)
    else:
        labels = np.asarray(cluster_labels)
        groups = [
            idx
            for idx in (
                np.where(labels == grp)[0] for grp in np.unique(labels)
            )
            if idx.size > 1
        ]
        shuffled = x.copy()
        for k in range(n_permutations):
            for idx in groups:
                shuffled[idx] = x[idx[rng.permutation(idx.size)]]
            null_stats[k] = morans_I(shuffled, W=W)
    null_valid = null_stats[np.isfinite(null_stats)]
    if null_valid.size < 10:
        return I_obs, float("nan")
    k = int(np.sum(np.abs(null_valid) >= abs(I_obs)))
    p = (k + 1) / (null_valid.size + 1)
    return I_obs, float(p)
