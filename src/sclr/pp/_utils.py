"""Sparse-aware axis-reduction helpers shared by :mod:`sclr.pp`.

All four accept either a ``scipy.sparse`` matrix or a dense
``numpy.ndarray`` and return a flat 1-D :class:`numpy.ndarray` — the
``_per_row`` pair one entry per row (per cell, length ``n_obs``), the
``_per_col`` pair one entry per column (per feature, length ``n_vars``),
following the (cells × features) convention used throughout scLR.
Nothing here densifies: a sparse input stays sparse for the whole
reduction, so these are safe to call on a full count matrix.

"Non-zero" means *numerically* non-zero. Explicitly stored zeros — which
sparse arithmetic can leave behind — are not counted, unlike
``scipy.sparse``'s own ``getnnz``, which counts stored entries.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def n_nonzero_per_row(X) -> np.ndarray:
    """Number of non-zero entries per row."""
    if sp.issparse(X):
        return np.asarray((X != 0).sum(axis=1)).ravel()
    return (np.asarray(X) != 0).sum(axis=1)


def sum_per_row(X) -> np.ndarray:
    """Sum of entries per row."""
    if sp.issparse(X):
        return np.asarray(X.sum(axis=1)).ravel()
    return np.asarray(X).sum(axis=1)


def n_nonzero_per_col(X) -> np.ndarray:
    """Number of non-zero entries per column."""
    if sp.issparse(X):
        return np.asarray((X != 0).sum(axis=0)).ravel()
    return (np.asarray(X) != 0).sum(axis=0)


def sum_per_col(X) -> np.ndarray:
    """Sum of entries per column."""
    if sp.issparse(X):
        return np.asarray(X.sum(axis=0)).ravel()
    return np.asarray(X).sum(axis=0)
