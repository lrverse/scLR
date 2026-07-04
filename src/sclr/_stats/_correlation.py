"""NaN-aware Spearman correlation primitives."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr


__all__ = [
    "pairwise_spearman_nan_aware",
    "spearman_per_group",
    "fisher_z_combine",
]


def pairwise_spearman_nan_aware(
    df: pd.DataFrame, cols: Sequence[str], *, min_shared: int = 30,
) -> pd.DataFrame:
    """All-pairs Spearman across columns of `df`.

    For each unordered pair (i < j) the observation set is the
    intersection of non-NaN rows in column i and column j. The pair is
    skipped if fewer than ``min_shared`` rows survive.

    Returns
    -------
    pandas.DataFrame
        Long-form with columns ``feature1, feature2, r_obs,
        n_shared_cells``. Empty (with the same column schema) if every
        pair fails the threshold.
    """
    cols = list(cols)
    sub = df[cols]
    arr = sub.to_numpy(dtype=np.float64, copy=False)
    n = len(cols)
    rows = []
    valid_each = ~np.isnan(arr)
    for i in range(n):
        vi = arr[:, i]
        mi = valid_each[:, i]
        for j in range(i + 1, n):
            shared = mi & valid_each[:, j]
            ns = int(shared.sum())
            if ns < min_shared:
                continue
            r, _ = spearmanr(vi[shared], arr[shared, j])
            if np.isnan(r):
                continue
            rows.append({
                "feature1": cols[i],
                "feature2": cols[j],
                "r_obs": float(r),
                "n_shared_cells": ns,
            })
    return pd.DataFrame(
        rows, columns=["feature1", "feature2", "r_obs", "n_shared_cells"]
    )


def spearman_per_group(
    x: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    *,
    min_n: int = 20,
    extra_mask: np.ndarray | None = None,
) -> dict:
    """Per-group Spearman of ``x`` vs ``y``.

    Parameters
    ----------
    x, y
        1D float arrays of identical length. NaN entries are dropped
        per-group.
    group
        Group label for each observation (same length as ``x``).
    min_n
        Skip a group with fewer than this many usable observations.
    extra_mask
        Optional boolean array applied before per-group selection
        (e.g., RBP expression > 0 to drop dropout cells from the
        correlation).

    Returns
    -------
    dict[group, (r, n_used)]
        Per-group results for groups passing the threshold.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    group = np.asarray(group)
    if extra_mask is not None:
        base = ~np.isnan(x) & ~np.isnan(y) & np.asarray(extra_mask, dtype=bool)
    else:
        base = ~np.isnan(x) & ~np.isnan(y)
    out: dict = {}
    for g in pd.unique(group):
        m = base & (group == g)
        n_used = int(m.sum())
        if n_used < min_n:
            continue
        r, _ = spearmanr(x[m], y[m])
        if np.isnan(r):
            continue
        out[g] = (float(r), n_used)
    return out


def fisher_z_combine(
    correlations: Iterable[float],
    sample_sizes: Iterable[int],
    *,
    min_n: int = 20,
) -> tuple[float, float, int]:
    """Combine per-group Spearman r's via the Fisher Z-transform.

    Uses inverse-variance weighting (w_k = n_k - 3) for both the combined
    point estimate and its standard error. The Fisher-Z-transformed
    correlation has variance ≈ 1/(n-3); the weighted mean is then
    back-transformed with tanh.

    Returns
    -------
    (r_combined, p_two_sided, n_groups_used)
        ``(NaN, NaN, 0)`` if no group passes ``min_n``.
    """
    zs: list[float] = []
    ws: list[float] = []
    for r_k, n_k in zip(correlations, sample_sizes):
        if n_k is None or n_k < min_n or np.isnan(r_k):
            continue
        r_k = float(np.clip(r_k, -0.9999, 0.9999))
        zs.append(float(np.arctanh(r_k)))
        ws.append(float(n_k - 3))
    if not zs:
        return float("nan"), float("nan"), 0
    zs_arr = np.asarray(zs)
    ws_arr = np.asarray(ws)
    z_comb = float(np.sum(ws_arr * zs_arr) / np.sum(ws_arr))
    se = 1.0 / float(np.sqrt(np.sum(ws_arr)))
    z_stat = z_comb / se
    p_comb = 2.0 * float(norm.sf(abs(z_stat)))
    return float(np.tanh(z_comb)), p_comb, len(zs)
