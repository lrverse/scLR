"""Sparse-aware row-reduction helpers shared across :mod:`sclr.pp`.

All accept either a ``scipy.sparse`` matrix or a dense ``numpy.ndarray``
and return a 1D :class:`numpy.ndarray` of length ``n_rows`` — designed for
the (cells × features) convention used throughout scLR.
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
