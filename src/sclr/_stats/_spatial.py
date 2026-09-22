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
    are scaled so each row sums to 1. The diagonal is excluded even
    when several cells share a coordinate, which is common in spatial
    data (binned platforms, rounded coordinates, multi-cell spots).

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
    # k+1 candidates so there is still a k-th neighbour after self is
    # removed. Self cannot be assumed to sit in column 0: cells sharing
    # coordinates are all at distance 0, and cKDTree breaks that tie
    # arbitrarily. Locating self explicitly — rather than slicing it off
    # by position — is what keeps a duplicated spot from producing a
    # self-loop, which would add w_ii·z_i² to Moran's numerator and
    # inflate I. The stable sort moves self to the end while leaving the
    # remaining candidates in distance order; if self is absent entirely
    # (more than k+1 cells on one spot) the first k are already correct.
    _, nn_idx = tree.query(coords, k=k + 1)
    order = np.argsort(nn_idx == np.arange(n)[:, None], axis=1, kind="stable")
    rows = np.repeat(np.arange(n), k)
    cols = np.take_along_axis(nn_idx, order, axis=1)[:, :k].ravel()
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

    where ``S0 = Σ_ij w_ij`` is the sum of all weights. On complete
    input this is ``esda.Moran``'s statistic exactly.

    NaN policy: the statistic is evaluated on the sub-graph induced by
    the non-NaN cells — their rows and columns of ``W``, with ``S0``
    recomputed on that sub-matrix. Surviving rows are **not** re-row-
    standardised, so a cell whose neighbours were mostly dropped carries
    proportionally less weight than one whose neighbourhood survived
    intact. That is deliberate: it weights each cell by how much
    neighbour information is actually behind it, and uniform missingness
    cancels exactly (``n / S0`` scales up by the same factor the
    numerator loses).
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
    batch_size: int = 256,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Permutation p-value for Moran's I.

    Permutes the observed values among the observed (non-NaN) cells —
    within cluster if ``cluster_labels`` is given — ``n_permutations``
    times, recomputes Moran's I, and returns the p-value::

        two-sided:  p = (1 + Σ 𝟙{|I_null| ≥ |I_obs|}) / (n_permutations + 1)
        greater:    p = (1 + Σ 𝟙{ I_null  ≥  I_obs }) / (n_permutations + 1)

    ``alternative="greater"`` is the spatially-variable-feature question
    (positive autocorrelation only; the Spl-IsoFind convention, which
    also sets p = 1 whenever I ≤ 0); ``"two-sided"`` also flags
    checkerboard-like negative autocorrelation.

    The missingness pattern is part of the design and stays fixed: which
    cells carry a value is not what is being tested, so NaN cells never
    move and the sub-graph they induce (see :func:`morans_I`) is built
    once. Only the numerator ``x_cᵀ W x_c`` changes under a permutation
    (mean, denominator and ``S0`` are permutation-invariant), so the
    null is evaluated in vectorised batches of ``batch_size``
    permutations — one sparse × dense product per batch instead of one
    matvec plus two matrix slices per permutation.

    The cluster-constrained variant addresses the Slide-tags [49]
    confounder: under a global label shuffle a cell-type-specific
    spatial pattern can leak into per-feature significance; constraining
    to within-cluster permutations strips the global cell-type signal.

    Returns
    -------
    (I_obs, p_value)
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError(
            f"morans_I_permutation_p: alternative={alternative!r}; expected "
            "'two-sided' or 'greater'."
        )
    x = np.asarray(x, dtype=np.float64)
    finite = ~np.isnan(x)
    n = int(finite.sum())
    if n < 3:
        return float("nan"), float("nan")
    if n == x.size:
        W_sub = W
        x_sub = x
    else:
        W_sub = W[finite][:, finite]
        x_sub = x[finite]
    xc = x_sub - x_sub.mean()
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
        groups = [
            idx for idx in (np.where(labels == g)[0] for g in np.unique(labels))
            if idx.size > 1
        ]
    W_csc = sp.csc_matrix(W_sub)  # (n × n) @ (n × B) is fastest column-major
    null = np.empty(n_permutations, dtype=np.float64)
    done = 0
    while done < n_permutations:
        b = min(batch_size, n_permutations - done)
        P = np.tile(xc, (b, 1))                      # b × n, one row per permutation
        if groups is None:
            P = rng.permuted(P, axis=1)
        else:
            for idx in groups:
                P[:, idx] = rng.permuted(P[:, idx], axis=1)
        WP = np.asarray(W_csc @ P.T)                 # n × b
        null[done:done + b] = scale * np.einsum("bn,nb->b", P, WP)
        done += b
    null_valid = null[np.isfinite(null)]
    if null_valid.size < 10:
        return I_obs, float("nan")
    if alternative == "greater":
        if I_obs <= 0.0:
            return I_obs, 1.0
        k = int(np.sum(null_valid >= I_obs))
    else:
        k = int(np.sum(np.abs(null_valid) >= abs(I_obs)))
    p = (k + 1) / (null_valid.size + 1)
    return I_obs, float(p)
