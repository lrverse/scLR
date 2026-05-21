"""Contingency-table primitives shared by DIE / DTU / DPA / switch.

Two pieces:

- :func:`topk_or_active_pool` builds the (groups × isoforms) contingency
  table for a single gene by either keeping the top-K isoforms (and
  pooling the rest into an ``other`` column) or by keeping all isoforms
  that are active in at least one group. Used by :func:`tl.die`,
  :func:`tl.switch(method='jsd_chi2')`, and :func:`tl.apa_test`.

- :func:`fisher_chi2_dispatch` runs Fisher's exact when both the table
  is small enough and the total count is below the configured cap, and
  falls back to a Pearson χ² otherwise. Degenerate tables (zero row or
  column) raise :class:`StatisticalError` — never silently NaN.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

from sclr._exceptions import StatisticalError


__all__ = ["topk_or_active_pool", "fisher_chi2_dispatch"]


def topk_or_active_pool(
    pooled_counts: np.ndarray,
    *,
    top_k: Optional[int] = None,
    min_active_total: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool a (n_groups × n_isoforms) integer table.

    Parameters
    ----------
    pooled_counts
        ``(n_groups, n_isoforms)`` per-group pooled isoform counts.
    top_k
        If given, keep the K isoforms with the largest total count and
        pool the rest into a single ``other`` column. The output table
        therefore has shape ``(n_groups, K+1)`` (or ``(n_groups, K)``
        if ``other`` is all zero, in which case the ``other`` column is
        dropped).
    min_active_total
        Drop isoform columns whose total across groups is below this
        threshold before any pooling. ``0`` (default) keeps every
        column.

    Returns
    -------
    table : numpy.ndarray
        The (possibly pooled / filtered) table.
    kept_idx : numpy.ndarray
        Original column indices of the kept isoforms (length
        ``table.shape[1] - {0,1}`` — excludes the synthetic ``other``
        column when it exists).
    """
    pooled = np.asarray(pooled_counts, dtype=np.int64)
    if pooled.ndim != 2:
        raise ValueError(
            f"topk_or_active_pool: expected 2D table, got shape {pooled.shape}."
        )
    col_totals = pooled.sum(axis=0)
    active = col_totals > min_active_total
    pooled = pooled[:, active]
    kept_idx = np.where(active)[0]
    if pooled.size == 0 or pooled.shape[1] == 0:
        return pooled, kept_idx

    if top_k is not None and pooled.shape[1] > top_k:
        order = np.argsort(-col_totals[active])
        keep = order[:top_k]
        rest = order[top_k:]
        top_table = pooled[:, keep]
        other_col = pooled[:, rest].sum(axis=1, keepdims=True)
        table = np.hstack([top_table, other_col])
        if int(other_col.sum()) == 0:
            table = top_table
        kept_idx = kept_idx[keep]
        return table, kept_idx
    return pooled, kept_idx


def fisher_chi2_dispatch(
    table: np.ndarray,
    *,
    fisher_max_total: int = 50_000,
    fisher_max_dim: int = 5,
) -> tuple[float, float, str]:
    """Dispatch the right exact / asymptotic test for a contingency table.

    For 2×2 tables we always use :func:`scipy.stats.fisher_exact`
    (cheap and exact). For larger tables, ``fisher_exact`` is too slow
    on a (groups × K) layout, so we fall back to χ². The ``fisher_max_*``
    knobs let the caller request Fisher on small-K, small-total tables.

    Returns
    -------
    (statistic, p_value, method)
        ``method ∈ {"fisher", "chi2"}``.

    Raises
    ------
    StatisticalError
        If the table has any row or column with sum zero, or is smaller
        than 2 × 2 after filtering. The caller is expected to catch this
        and skip the offending feature.
    """
    arr = np.asarray(table, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise StatisticalError(
            f"contingency: need ≥ 2×2 table, got shape {arr.shape}."
        )
    if (arr.sum(axis=0) == 0).any() or (arr.sum(axis=1) == 0).any():
        raise StatisticalError(
            "contingency: table has zero row or column sum."
        )

    if (
        arr.shape == (2, 2)
        or (
            arr.shape[0] <= fisher_max_dim
            and arr.shape[1] <= fisher_max_dim
            and float(arr.sum()) <= fisher_max_total
        )
    ):
        if arr.shape == (2, 2):
            odds, p = fisher_exact(arr)
            return float(odds), float(p), "fisher"
        # Larger fisher tables — scipy's r×c fisher is available in 1.11+
        try:
            from scipy.stats import fisher_exact as _fe
            res = _fe(arr.astype(np.int64))
            return float(getattr(res, "statistic", float("nan"))), float(res.pvalue), "fisher"
        except (TypeError, ValueError):
            pass
    stat, p, _, _ = chi2_contingency(arr)
    return float(stat), float(p), "chi2"
