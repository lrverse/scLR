"""NaN-aware correlation kernels and the RBP-target association built on them.

:func:`corr_matrix_nan_aware` answers every column pair over the rows
where both are observed, one pass per distinct NaN pattern. The RBP
functions report correlation, never regulation.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

__all__ = [
    "CORR_METHODS",
    "corr_matrix_nan_aware",
    "fisher_z_combine",
    "label_order",
    "pairwise_spearman_nan_aware",
    "rbp_target_correlation",
]

#: Correlation methods the matrix kernel understands.
CORR_METHODS = ("spearman", "pearson")


def label_order(labels) -> list[str]:
    """Distinct non-null labels as strings; all-digit labels sort numerically."""
    uniq = [str(x) for x in pd.unique(pd.Series(labels).dropna())]
    return sorted(uniq, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))


def _block_corr(block: np.ndarray, *, rank: bool) -> np.ndarray:
    """Correlation matrix of a complete ``(n_obs, k)`` block; constant columns give NaN."""
    r = rankdata(block, axis=0) if rank else np.array(block, dtype=np.float64)
    r -= r.mean(axis=0)
    norms = np.sqrt(np.einsum("ij,ij->j", r, r))
    with np.errstate(invalid="ignore", divide="ignore"):
        r /= norms
    out = r.T @ r
    dead = norms == 0
    if dead.any():
        out[dead, :] = np.nan
        out[:, dead] = np.nan
    return out


class _FixedPatternCorr:
    """Pairwise-complete correlation for matrices sharing one NaN pattern.

    The pattern grouping and row intersections are computed once from
    ``finite_mask``; :meth:`corr` then evaluates any array that is finite
    exactly where the mask is True. Pairs with fewer than ``min_shared``
    common rows stay NaN.
    """

    def __init__(
        self, finite_mask: np.ndarray, *, min_shared: int = 30, method: str = "spearman",
    ) -> None:
        if method not in CORR_METHODS:
            msg = f"method={method!r}; expected one of {list(CORR_METHODS)}."
            raise ValueError(msg)
        self._rank = method == "spearman"
        finite_mask = np.asarray(finite_mask, dtype=bool)
        self.k = finite_mask.shape[1]
        patterns, block_of = np.unique(finite_mask.T, axis=0, return_inverse=True)
        members = [
            np.flatnonzero(np.asarray(block_of).ravel() == b) for b in range(len(patterns))
        ]
        self.ns_mat = np.zeros((self.k, self.k), dtype=np.int64)
        self._jobs: list[tuple] = []
        for bi, ci in enumerate(members):
            for bj in range(bi, len(members)):
                cj = members[bj]
                shared = patterns[bi] & patterns[bj]
                ns = int(shared.sum())
                if ns < min_shared:
                    continue
                rows = np.flatnonzero(shared).astype(np.int32)
                if bi == bj:
                    take = ci
                    self.ns_mat[np.ix_(ci, ci)] = ns
                else:
                    take = np.concatenate([ci, cj])
                    self.ns_mat[np.ix_(ci, cj)] = ns
                    self.ns_mat[np.ix_(cj, ci)] = ns
                self._jobs.append((rows, take, ci, cj, bi == bj))

    def corr(self, arr: np.ndarray) -> np.ndarray:
        """``(k, k)`` correlation matrix; NaN where skipped or undefined."""
        r_mat = np.full((self.k, self.k), np.nan, dtype=np.float64)
        for rows, take, ci, cj, same in self._jobs:
            corr = _block_corr(arr[np.ix_(rows, take)], rank=self._rank)
            if same:
                r_mat[np.ix_(ci, ci)] = corr
            else:
                cross = corr[: len(ci), len(ci):]
                r_mat[np.ix_(ci, cj)] = cross
                r_mat[np.ix_(cj, ci)] = cross.T
        return r_mat


def corr_matrix_nan_aware(
    arr: np.ndarray, *, min_shared: int = 30, method: str = "spearman",
) -> tuple[np.ndarray, np.ndarray]:
    """All-pairs pairwise-complete correlation over the columns of ``arr``.

    Returns ``(r, n_shared)``, symmetric ``(k, k)`` arrays: ``r`` is NaN
    for pairs with fewer than ``min_shared`` common rows or an undefined
    correlation, ``n_shared`` counts the rows each pair used.
    """
    arr = np.asarray(arr, dtype=np.float64)
    cache = _FixedPatternCorr(np.isfinite(arr), min_shared=min_shared, method=method)
    return cache.corr(arr), cache.ns_mat


def pairwise_spearman_nan_aware(
    df: pd.DataFrame, cols: Sequence[str], *, min_shared: int = 30, method: str = "spearman",
) -> pd.DataFrame:
    """Long-form ``feature1, feature2, r_obs, n_shared_cells`` for every column pair (i < j)."""
    cols = list(cols)
    r_mat, ns_mat = corr_matrix_nan_aware(
        df[cols].to_numpy(dtype=np.float64), min_shared=min_shared, method=method,
    )
    iu = np.triu_indices(len(cols), 1)
    r = r_mat[iu]
    keep = ~np.isnan(r)
    names = np.asarray(cols, dtype=object)
    return pd.DataFrame({
        "feature1": names[iu[0][keep]],
        "feature2": names[iu[1][keep]],
        "r_obs": r[keep],
        "n_shared_cells": ns_mat[iu][keep],
    }, columns=["feature1", "feature2", "r_obs", "n_shared_cells"])


def fisher_z_combine(
    correlations: Iterable[float], sample_sizes: Iterable[int], *, min_n: int = 20,
):
    """Inverse-variance (``n − 3``) Fisher-z combination along axis 0.

    Groups with ``n < min_n`` or a NaN correlation are skipped. Returns
    ``(r_combined, p_two_sided, n_groups_used)`` — scalars for 1-D input,
    arrays over the trailing axes otherwise; NaN where no group qualifies.
    """
    r = np.asarray(list(correlations), dtype=np.float64)
    n = np.asarray(list(sample_sizes), dtype=np.float64)
    use = np.isfinite(r) & (n >= min_n)
    z = np.arctanh(np.clip(np.where(use, r, 0.0), -0.9999, 0.9999))
    w = np.where(use, n - 3.0, 0.0)
    w_sum, k = w.sum(axis=0), use.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_comb = (w * z).sum(axis=0) / w_sum
        p = np.where(k > 0, 2.0 * norm.sf(np.abs(z_comb * np.sqrt(w_sum))), np.nan)
    r_comb = np.where(k > 0, np.tanh(z_comb), np.nan)
    if r.ndim <= 1:
        return float(r_comb), float(p), int(k)
    return r_comb, p, k


def rbp_target_correlation(
    *,
    target_matrix: pd.DataFrame,
    expression_matrix: pd.DataFrame,
    cluster_labels: pd.Series | None,
    min_cells_per_group: int = 20,
) -> pd.DataFrame:
    """Per-(target, RBP) Spearman within each cluster, combined by Fisher-z.

    Cells in which the RBP is unexpressed are dropped per RBP, and a
    cluster contributes only when the pair has ``min_cells_per_group``
    usable cells there. Returns long-form ``target_id, rbp, spearman_r,
    p_value, n_cells``.
    """
    cols = ["target_id", "rbp", "spearman_r", "p_value", "n_cells"]
    common = target_matrix.index.intersection(expression_matrix.index)
    T = target_matrix.loc[common].to_numpy(dtype=np.float64)
    E = expression_matrix.loc[common].to_numpy(dtype=np.float64)
    E = np.where(E > 0, E, np.nan)
    cl = (
        pd.Series("all", index=common) if cluster_labels is None
        else cluster_labels.reindex(common).astype(str)
    )
    n_t = T.shape[1]
    rs, ns = [], []
    for c in label_order(cl):
        rows = (cl == c).to_numpy()
        if rows.sum() < min_cells_per_group:
            continue
        r, n = corr_matrix_nan_aware(
            np.hstack([T[rows], E[rows]]), min_shared=min_cells_per_group,
        )
        rs.append(r[:n_t, n_t:])
        ns.append(n[:n_t, n_t:])
    if not rs:
        return pd.DataFrame(columns=cols)
    rs, ns = np.stack(rs), np.stack(ns)
    r_comb, p_comb, _ = fisher_z_combine(rs, ns, min_n=min_cells_per_group)
    n_cells = np.where(np.isfinite(rs), ns, 0).sum(axis=0)
    ti, ri = np.nonzero(np.isfinite(r_comb))
    return pd.DataFrame({
        "target_id": np.asarray(target_matrix.columns, dtype=object)[ti],
        "rbp": np.asarray(expression_matrix.columns, dtype=object)[ri],
        "spearman_r": r_comb[ti, ri],
        "p_value": p_comb[ti, ri],
        "n_cells": n_cells[ti, ri].astype(np.int64),
    }, columns=cols)
