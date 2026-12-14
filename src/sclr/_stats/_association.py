"""NaN-aware correlation kernels and the RBP-target association built on them.

:func:`corr_matrix_nan_aware` answers every column pair over the rows
where both are observed. The RBP functions report correlation, never
regulation.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from sclr._resolvers import label_order

__all__ = [
    "CORR_METHODS",
    "FixedPatternCorr",
    "corr_matrix_nan_aware",
    "fisher_z_combine",
    "label_order",
    "pairwise_spearman_nan_aware",
    "rbp_target_correlation",
]

#: Correlation methods the matrix kernel understands.
CORR_METHODS = ("spearman", "pearson")


def _block_corr(block: np.ndarray, *, rank: bool) -> np.ndarray:
    """Correlation matrix of a complete ``(n_obs, k)`` block; constant columns give NaN."""
    n_obs, k = block.shape
    if n_obs < 2:
        return np.full((k, k), np.nan, dtype=np.float64)
    const = np.all(block == block[0], axis=0)
    r = rankdata(block, axis=0) if rank else np.array(block, dtype=np.float64)
    r -= r.mean(axis=0)
    norms = np.sqrt(np.einsum("ij,ij->j", r, r))
    dead = const | (norms == 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r /= norms
    out = r.T @ r
    np.clip(out, -1.0, 1.0, out=out)
    if dead.any():
        out[dead, :] = np.nan
        out[:, dead] = np.nan
    return out


def _block_cross_corr(left: np.ndarray, right: np.ndarray, *, rank: bool) -> np.ndarray:
    """Cross-correlation ``(k_left, k_right)`` of complete blocks; constant columns give NaN."""
    n_obs, kl = left.shape
    kr = right.shape[1]
    if n_obs < 2 or kl == 0 or kr == 0:
        return np.full((kl, kr), np.nan, dtype=np.float64)
    const_l = np.all(left == left[0], axis=0)
    const_r = np.all(right == right[0], axis=0)
    rl = rankdata(left, axis=0) if rank else np.array(left, dtype=np.float64)
    rr = rankdata(right, axis=0) if rank else np.array(right, dtype=np.float64)
    rl -= rl.mean(axis=0)
    rr -= rr.mean(axis=0)
    nl = np.sqrt(np.einsum("ij,ij->j", rl, rl))
    nr = np.sqrt(np.einsum("ij,ij->j", rr, rr))
    dead_l = const_l | (nl == 0.0)
    dead_r = const_r | (nr == 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rl /= nl
        rr /= nr
    out = rl.T @ rr
    np.clip(out, -1.0, 1.0, out=out)
    if dead_l.any():
        out[dead_l, :] = np.nan
    if dead_r.any():
        out[:, dead_r] = np.nan
    return out


def _pearson_blas(
    arr: np.ndarray,
    finite: np.ndarray,
    M: np.ndarray,
    ns_mat: np.ndarray,
    min_shared: int,
) -> np.ndarray:
    """Vectorized BLAS pairwise-complete Pearson correlation with constant-column guards."""
    k = arr.shape[1]
    if k == 0:
        return np.empty((0, 0), dtype=np.float64)
    if arr.shape[0] < 2:
        return np.full((k, k), np.nan, dtype=np.float64)

    col_n = M.sum(axis=0)
    col_min = np.where(finite, arr, np.inf).min(axis=0)
    col_max = np.where(finite, arr, -np.inf).max(axis=0)
    global_dead = (col_n < 2) | (col_min == col_max)

    x0 = np.where(finite, arr, 0.0)
    col_mean = x0.sum(axis=0) / np.maximum(col_n, 1.0)
    xc = np.where(finite, arr - col_mean, 0.0)

    sx = xc.T @ M
    sxx = (xc * xc).T @ M
    sxy = xc.T @ xc

    nf = ns_mat.astype(np.float64)
    ok_n = (ns_mat >= min_shared) & (ns_mat >= 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = sxx - (sx * sx) / nf
        vy = vx.T
        cov = sxy - (sx * sx.T) / nf
        dead = (
            (~ok_n)
            | (vx <= 1e-13 * sxx)
            | (vy <= 1e-13 * sxx.T)
            | global_dead[:, None]
            | global_dead[None, :]
        )
        r = np.where(dead, np.nan, cov / np.sqrt(vx * vy))
    np.clip(r, -1.0, 1.0, out=r)
    return r


class FixedPatternCorr:
    """Pairwise-complete correlation for matrices sharing one finite mask.

    The pattern grouping and overlap counts are computed once from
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
        self._method = method
        self._min_shared = int(min_shared)
        self._finite = np.asarray(finite_mask, dtype=bool)
        self.k = self._finite.shape[1]
        self._M = self._finite.astype(np.float64)
        self.ns_mat = (self._M.T @ self._M).astype(np.int64) if self.k else np.empty((0, 0), dtype=np.int64)
        self._jobs: list[tuple] | None = None
        self._use_pandas = False

        if method == "pearson" or self.k == 0:
            return

        patterns, block_of = np.unique(self._finite.T, axis=0, return_inverse=True)
        # When most columns have distinct NaN patterns, pandas' Cython nancorr
        # avoids O(k^2 * n) memory and beats per-pair Python loops.
        if len(patterns) > max(self.k // 2, 1):
            self._use_pandas = True
            return

        members = [
            np.flatnonzero(np.asarray(block_of).ravel() == b) for b in range(len(patterns))
        ]
        eff_min = max(self._min_shared, 2)
        self._jobs = []
        for bi, ci in enumerate(members):
            for bj in range(bi, len(members)):
                cj = members[bj]
                shared = patterns[bi] & patterns[bj]
                ns = int(shared.sum())
                if ns < eff_min:
                    continue
                rows = np.flatnonzero(shared).astype(np.int32)
                take = ci if bi == bj else np.concatenate([ci, cj])
                self._jobs.append((rows, take, ci, cj, bi == bj))

    def corr(self, arr: np.ndarray) -> np.ndarray:
        """``(k, k)`` correlation matrix; NaN where skipped or undefined."""
        arr = np.asarray(arr, dtype=np.float64)
        if self.k == 0:
            return np.empty((0, 0), dtype=np.float64)
        if self._method == "pearson":
            return _pearson_blas(arr, self._finite, self._M, self.ns_mat, self._min_shared)
        if self._use_pandas:
            clean = np.where(self._finite, arr, np.nan)
            eff_min = max(self._min_shared, 2)
            r_mat = pd.DataFrame(clean).corr(method="spearman", min_periods=eff_min).to_numpy(dtype=np.float64, copy=True)
            np.clip(r_mat, -1.0, 1.0, out=r_mat)
            # Align diagonal with _block_corr: NaN when below min_shared or constant.
            diag_n = np.diag(self.ns_mat)
            col_min = np.where(self._finite, arr, np.inf).min(axis=0)
            col_max = np.where(self._finite, arr, -np.inf).max(axis=0)
            diag_ok = (diag_n >= eff_min) & (col_min < col_max)
            np.fill_diagonal(r_mat, np.where(diag_ok, 1.0, np.nan))
            return r_mat

        r_mat = np.full((self.k, self.k), np.nan, dtype=np.float64)
        for rows, take, ci, cj, same in self._jobs:
            corr = _block_corr(arr[np.ix_(rows, take)], rank=True)
            if same:
                r_mat[np.ix_(ci, ci)] = corr
            else:
                cross = corr[: len(ci), len(ci):]
                r_mat[np.ix_(ci, cj)] = cross
                r_mat[np.ix_(cj, ci)] = cross.T
        return r_mat


#: Backwards-compatible internal alias.
_FixedPatternCorr = FixedPatternCorr


def corr_matrix_nan_aware(
    arr: np.ndarray, *, min_shared: int = 30, method: str = "spearman",
) -> tuple[np.ndarray, np.ndarray]:
    """All-pairs pairwise-complete correlation over the columns of ``arr``.

    Returns ``(r, n_shared)``, symmetric ``(k, k)`` arrays: ``r`` is NaN
    for pairs with fewer than ``min_shared`` common rows or an undefined
    correlation, ``n_shared`` counts the rows each pair used.
    """
    arr = np.asarray(arr, dtype=np.float64)
    cache = FixedPatternCorr(np.isfinite(arr), min_shared=min_shared, method=method)
    return cache.corr(arr), cache.ns_mat


def _cross_corr_nan_aware(
    left: np.ndarray, right: np.ndarray, *, min_shared: int = 30, method: str = "spearman",
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete ``(k_left, k_right)`` cross-correlation without computing within-block pairs."""
    if method not in CORR_METHODS:
        msg = f"method={method!r}; expected one of {list(CORR_METHODS)}."
        raise ValueError(msg)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    kl, kr = left.shape[1], right.shape[1]
    if kl == 0 or kr == 0:
        return np.empty((kl, kr), dtype=np.float64), np.empty((kl, kr), dtype=np.int64)
    fin_l = np.isfinite(left)
    fin_r = np.isfinite(right)
    ns_mat = (fin_l.astype(np.float64).T @ fin_r.astype(np.float64)).astype(np.int64)
    r_mat = np.full((kl, kr), np.nan, dtype=np.float64)
    eff_min = max(int(min_shared), 2)
    if not (ns_mat >= eff_min).any():
        return r_mat, ns_mat

    rank = method == "spearman"
    pat_l, blk_l = np.unique(fin_l.T, axis=0, return_inverse=True)
    pat_r, blk_r = np.unique(fin_r.T, axis=0, return_inverse=True)
    mem_l = [np.flatnonzero(np.asarray(blk_l).ravel() == b) for b in range(len(pat_l))]
    mem_r = [np.flatnonzero(np.asarray(blk_r).ravel() == b) for b in range(len(pat_r))]
    for bi, ci in enumerate(mem_l):
        pl = pat_l[bi]
        if int(pl.sum()) < eff_min:
            continue
        for bj, cj in enumerate(mem_r):
            if ns_mat[ci[0], cj[0]] < eff_min:
                continue
            rows = np.flatnonzero(pl & pat_r[bj])
            r_mat[np.ix_(ci, cj)] = _block_cross_corr(
                left[np.ix_(rows, ci)], right[np.ix_(rows, cj)], rank=rank,
            )
    return r_mat, ns_mat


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

    Groups with ``n < min_n`` or a non-finite correlation / sample size are
    skipped. Requires ``min_n >= 4`` so every weight ``n − 3`` is strictly
    positive. Returns ``(r_combined, p_two_sided, n_groups_used)`` — scalars
    for 1-D input, arrays over the trailing axes otherwise; NaN where no group
    qualifies.
    """
    if min_n < 4:
        msg = f"fisher_z_combine requires min_n >= 4 (got {min_n}); variance 1/(n-3) is undefined for n <= 3."
        raise ValueError(msg)
    r = np.asarray(correlations if isinstance(correlations, (np.ndarray, Sequence)) else list(correlations), dtype=np.float64)
    n = np.asarray(sample_sizes if isinstance(sample_sizes, (np.ndarray, Sequence)) else list(sample_sizes), dtype=np.float64)
    if r.shape != n.shape:
        msg = f"correlations shape {r.shape} != sample_sizes shape {n.shape}."
        raise ValueError(msg)
    use = np.isfinite(r) & np.isfinite(n) & (n >= min_n)
    clip_bound = 1.0 - 1e-12
    z = np.arctanh(np.clip(np.where(use, r, 0.0), -clip_bound, clip_bound))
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

    Cells in which the RBP is unexpressed are dropped per RBP, unlabelled
    (NaN) cells are excluded when ``cluster_labels`` is provided, and a
    cluster contributes only when the pair has ``min_cells_per_group``
    usable cells there. Returns long-form ``target_id, rbp, spearman_r,
    p_value, n_cells``.
    """
    cols = ["target_id", "rbp", "spearman_r", "p_value", "n_cells"]
    common = target_matrix.index.intersection(expression_matrix.index)
    if len(common) == 0 or target_matrix.shape[1] == 0 or expression_matrix.shape[1] == 0:
        return pd.DataFrame(columns=cols)
    T = target_matrix.loc[common].to_numpy(dtype=np.float64)
    E = expression_matrix.loc[common].to_numpy(dtype=np.float64)
    E = np.where(E > 0, E, np.nan)
    cl_raw = pd.Series("all", index=common) if cluster_labels is None else cluster_labels.reindex(common)
    valid_cl = cl_raw.notna().to_numpy()
    cl_str = cl_raw[valid_cl].astype(str)
    T_v, E_v = T[valid_cl], E[valid_cl]

    rs, ns = [], []
    for c in label_order(cl_str):
        rows = (cl_str == c).to_numpy()
        if int(rows.sum()) < min_cells_per_group:
            continue
        r, n = _cross_corr_nan_aware(T_v[rows], E_v[rows], min_shared=min_cells_per_group)
        rs.append(r)
        ns.append(n)
    if not rs:
        return pd.DataFrame(columns=cols)
    rs_arr, ns_arr = np.stack(rs), np.stack(ns)
    r_comb, p_comb, _ = fisher_z_combine(rs_arr, ns_arr, min_n=min_cells_per_group)
    n_cells = np.where(np.isfinite(rs_arr), ns_arr, 0).sum(axis=0)
    ti, ri = np.nonzero(np.isfinite(r_comb))
    return pd.DataFrame({
        "target_id": np.asarray(target_matrix.columns, dtype=object)[ti],
        "rbp": np.asarray(expression_matrix.columns, dtype=object)[ri],
        "spearman_r": r_comb[ti, ri],
        "p_value": p_comb[ti, ri],
        "n_cells": n_cells[ti, ri].astype(np.int64),
    }, columns=cols)
