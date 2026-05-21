"""Benjamini-Hochberg FDR with optional mask support.

The mask argument is what differentiates this from the trivial BH
implementation: when ``tl.splicing_variability`` runs DM-LRT per
(gene, group), some (gene, group) cells fail to converge. Their LR
statistics are systematically biased; mixing them into the FDR
denominator inflates it. With ``mask=converged``, BH is computed
**only** over the converged rows, and unconverged rows receive NaN
adjusted p-values regardless of their raw p-value.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


__all__ = ["bh_fdr", "apply_bh_per_pair"]


def bh_fdr(
    p_values: np.ndarray, *, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values.

    Parameters
    ----------
    p_values
        Raw p-values. NaN entries pass through unchanged (BH does not
        rank them).
    mask
        Optional boolean array of the same length. If given, BH is
        computed only on positions where ``mask`` is True; positions
        where ``mask`` is False receive NaN in the output regardless of
        their raw p-value. Use this to restrict BH to converged tests.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values (Q-values), monotone non-decreasing along the
        sorted-p axis, clipped to ``[0, 1]``.
    """
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(p, np.nan)

    if mask is None:
        eligible = ~np.isnan(p)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != p.shape:
            raise ValueError(
                f"bh_fdr: mask shape {mask.shape} != p_values shape {p.shape}."
            )
        eligible = mask & ~np.isnan(p)

    if not eligible.any():
        return out

    p_in = p[eligible]
    n = len(p_in)
    order = np.argsort(p_in)
    # adj_sorted = p_sorted * n / rank; cumulative min from the right enforces
    # the BH monotonicity guarantee.
    sorted_p = p_in[order]
    adj_sorted = sorted_p * n / np.arange(1, n + 1)
    cmin = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj = np.empty(n, dtype=np.float64)
    adj[order] = np.minimum(cmin, 1.0)
    out[eligible] = adj
    return out


def apply_bh_per_pair(
    df: pd.DataFrame,
    *,
    p_col: str = "p_value",
    pair_cols: Sequence[str] = ("group_a", "group_b"),
    out_col: str = "p_adj",
    mask_col: Optional[str] = None,
) -> pd.DataFrame:
    """Apply BH-FDR independently within each (group_a, group_b) stratum
    of a long-form results DataFrame.

    Parameters
    ----------
    df
        Long-form DataFrame.
    p_col
        Column with raw p-values.
    pair_cols
        Grouping columns that define one BH problem (default the two
        group labels).
    out_col
        Adjusted-p column to write (default ``"p_adj"``).
    mask_col
        Optional boolean column. If given, only rows where this column
        is True participate in the per-stratum BH; the rest get NaN.

    Returns
    -------
    pandas.DataFrame
        A copy with ``out_col`` populated.
    """
    df = df.copy()
    df[out_col] = np.nan
    for _, sub in df.groupby(list(pair_cols), sort=False):
        idx = sub.index
        pv = sub[p_col].to_numpy()
        if mask_col is not None:
            df.loc[idx, out_col] = bh_fdr(pv, mask=sub[mask_col].to_numpy(dtype=bool))
        else:
            df.loc[idx, out_col] = bh_fdr(pv)
    return df
