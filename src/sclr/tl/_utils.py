"""Shared helpers for :mod:`sclr.tl` — pairwise group iteration,
multiple-testing correction, per-gene grouping."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from sclr._exceptions import ValidationError


def resolve_group_pairs(
    group_labels: list,
    reference: Optional[str],
) -> list[tuple[str, str]]:
    """Build the list of (group_a, group_b) comparisons.

    - ``reference=None``  → all unordered pairs of distinct groups
      ``[(a, b), ...]`` with ``a < b`` in sort order.
    - ``reference=g``     → ``[(g, other) for other in groups if other != g]``
      (one-vs-rest with ``reference`` as ``group_a``).
    """
    labels = sorted(group_labels)
    if reference is None:
        return [(a, b) for a, b in combinations(labels, 2)]
    if reference not in labels:
        raise ValidationError(
            f"reference={reference!r} not in groups={labels!r}."
        )
    return [(reference, g) for g in labels if g != reference]


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg adjusted p-values (Q-values).

    NaN p-values are passed through unchanged (BH ignores them in the
    ranking and the result for those positions stays NaN).
    """
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(p, np.nan)
    finite = ~np.isnan(p)
    if not finite.any():
        return out
    p_fin = p[finite]
    n = len(p_fin)
    order = np.argsort(p_fin)
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(1, n + 1)
    adj = p_fin * n / ranks
    # enforce monotone: take cumulative min from largest to smallest p
    sorted_p = p_fin[order]
    adj_sorted = sorted_p * n / np.arange(1, n + 1)
    cmin = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj = np.empty(n, dtype=np.float64)
    adj[order] = np.minimum(cmin, 1.0)
    out[finite] = adj
    return out


def apply_bh_per_pair(df: pd.DataFrame, p_col: str = "p_value",
                     pair_cols: tuple[str, str] = ("group_a", "group_b"),
                     out_col: str = "p_adj") -> pd.DataFrame:
    """Apply BH-FDR separately within each (group_a, group_b) group of a
    long-form results DataFrame, and write the adjusted p-values into
    ``out_col``. Returns the modified frame (same instance)."""
    df = df.copy()
    df[out_col] = np.nan
    for _, sub in df.groupby(list(pair_cols), sort=False):
        idx = sub.index
        df.loc[idx, out_col] = bh_fdr(sub[p_col].to_numpy())
    return df


def gene_tx_groups(tx_gene_map: pd.Series) -> dict[str, np.ndarray]:
    """``gene_id → array_of_transcript_column_indices`` for fast iteration."""
    out: dict[str, list[int]] = {}
    for i, g in enumerate(tx_gene_map.values):
        out.setdefault(str(g), []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}
