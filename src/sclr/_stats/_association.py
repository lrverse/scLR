"""NaN-aware correlation primitives and the RBP-association layer built
on them.

:func:`corr_matrix_nan_aware` is the shared kernel: pairwise-complete
Spearman (or Pearson) over the columns of a matrix, answering every
pair in one pass per distinct NaN pattern instead of one call per pair.
The coordination nulls in :mod:`sclr._stats._testing` and the long-form
wrapper here both go through it.

The RBP functions are association statistics, not causal claims —
output column names use ``association``, ``correlation``, ``delta_*``
and never ``driver`` / ``regulator``.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, rankdata, spearmanr

__all__ = [
    "CORR_METHODS",
    "corr_matrix_nan_aware",
    "pairwise_spearman_nan_aware",
    "spearman_per_group",
    "fisher_z_combine",
    "rbp_target_correlation",
    "rbp_differential_correlation",
]

#: Correlation methods the matrix kernel understands.
CORR_METHODS = ("spearman", "pearson")


def _block_corr(block: np.ndarray, *, rank: bool) -> np.ndarray:
    """Correlation matrix of a complete (NaN-free) ``(n_obs, k)`` block.

    Spearman is Pearson on average ranks, so one rank pass per column
    plus a single Gram product answers every pair at once. A constant
    column has a zero centred norm and yields NaN correlations, which
    is what :func:`scipy.stats.spearmanr` returns for it.
    """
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


def corr_matrix_nan_aware(
    arr: np.ndarray, *, min_shared: int = 30, method: str = "spearman",
) -> tuple[np.ndarray, np.ndarray]:
    """All-pairs correlation over the columns of ``arr``, pairwise-complete.

    Each pair is correlated over the rows where **both** columns are
    non-NaN; a pair with fewer than ``min_shared`` such rows is left as
    NaN. Values match :func:`scipy.stats.spearmanr` /
    :func:`scipy.stats.pearsonr` applied to every masked pair.

    Columns are grouped by their NaN pattern first. Every pair drawn
    from the same two patterns shares one observation subset, so the
    transform for that subset is done once for the whole sub-block
    rather than once per pair — worth doing because the rank pass is
    the bulk of the cost. Input where all columns share a pattern (in
    particular, no NaN at all) collapses to a single pass.

    Parameters
    ----------
    arr
        ``(n_obs, k)`` float array; NaN marks a missing observation.
    min_shared
        Minimum pairwise-complete rows for a pair to be evaluated.
    method
        One of :data:`CORR_METHODS`.

    Returns
    -------
    (r, n_shared) : tuple of numpy.ndarray
        Symmetric ``(k, k)`` arrays. ``r`` is NaN wherever the pair was
        not evaluated or the correlation is undefined; ``n_shared``
        counts the rows each pair was evaluated on (0 when skipped).
    """
    if method not in CORR_METHODS:
        raise ValueError(
            f"corr_matrix_nan_aware: method={method!r}; expected one of "
            f"{list(CORR_METHODS)}."
        )
    rank = method == "spearman"
    arr = np.asarray(arr, dtype=np.float64)
    k = arr.shape[1]
    r_mat = np.full((k, k), np.nan, dtype=np.float64)
    ns_mat = np.zeros((k, k), dtype=np.int64)
    if k == 0:
        return r_mat, ns_mat

    patterns, block_of = np.unique(~np.isnan(arr).T, axis=0, return_inverse=True)
    members = [
        np.flatnonzero(np.asarray(block_of).ravel() == b)
        for b in range(len(patterns))
    ]

    for bi, ci in enumerate(members):
        for bj in range(bi, len(members)):
            cj = members[bj]
            shared = patterns[bi] & patterns[bj]
            ns = int(shared.sum())
            if ns < min_shared:
                continue
            take = ci if bi == bj else np.concatenate([ci, cj])
            corr = _block_corr(arr[np.ix_(shared, take)], rank=rank)
            if bi == bj:
                sel = np.ix_(ci, ci)
                r_mat[sel], ns_mat[sel] = corr, ns
            else:
                # Only the cross terms: the within-block correlations
                # belong to the (bi, bi) / (bj, bj) sub-blocks, which
                # use a wider observation set than this intersection.
                cross = corr[: len(ci), len(ci):]
                r_mat[np.ix_(ci, cj)] = cross
                r_mat[np.ix_(cj, ci)] = cross.T
                ns_mat[np.ix_(ci, cj)] = ns
                ns_mat[np.ix_(cj, ci)] = ns
    return r_mat, ns_mat


class _FixedPatternCorr:
    """:func:`corr_matrix_nan_aware` with the NaN pattern hoisted out.

    The permutation nulls in :mod:`sclr._stats._testing` evaluate the
    same correlation kernel thousands of times on matrices whose NaN
    pattern never changes (a cell is valid for a gene or it is not —
    the draws only replace the finite values). This helper does the
    pattern grouping, the pairwise row intersections and the index
    materialisation once, and ``corr(arr)`` then replays exactly the
    per-block :func:`_block_corr` calls the public kernel would make —
    same subsets, same order, bitwise-identical values.

    Only valid while every ``arr`` passed to :meth:`corr` is finite
    exactly where ``finite_mask`` is True.
    """

    def __init__(
        self,
        finite_mask: np.ndarray,
        *,
        min_shared: int = 30,
        method: str = "spearman",
    ) -> None:
        if method not in CORR_METHODS:
            raise ValueError(
                f"_FixedPatternCorr: method={method!r}; expected one of "
                f"{list(CORR_METHODS)}."
            )
        self._rank = method == "spearman"
        finite_mask = np.asarray(finite_mask, dtype=bool)
        self.k = finite_mask.shape[1]
        patterns, block_of = np.unique(
            finite_mask.T, axis=0, return_inverse=True
        )
        members = [
            np.flatnonzero(np.asarray(block_of).ravel() == b)
            for b in range(len(patterns))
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
        """``(k, k)`` correlation matrix; NaN where skipped/undefined."""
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
        n_shared_cells``, ordered by ``(i, j)``. Empty (with the same
        column schema) if every pair fails the threshold.
    """
    cols = list(cols)
    r_mat, ns_mat = corr_matrix_nan_aware(
        df[cols].to_numpy(dtype=np.float64, copy=False), min_shared=min_shared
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

def rbp_target_correlation(
    *,
    target_matrix: pd.DataFrame,
    expression_matrix: pd.DataFrame,
    cluster_labels: Optional[pd.Series],
    min_cells_per_group: int = 20,
    target_type: str = "module",
    target_modality: str = "gene",
    expression_modality: str = "gene",
) -> pd.DataFrame:
    """Per-(target, RBP) correlation aggregated across clusters.

    Parameters
    ----------
    target_matrix
        ``cells × targets`` (e.g. cells × modules — per-cell mean
        dominant-fraction over module genes; or cells × features —
        per-cell dominant-tx fraction per gene). Index = cell ids.
    expression_matrix
        ``cells × rbps``. Index = cell ids. Cells with zero expression
        for a given RBP are dropped per-correlation (dropout cells
        shouldn't anchor a Spearman).
    cluster_labels
        Per-cell cluster label (or None ⇒ no aggregation, single
        global correlation per (target, RBP)).
    min_cells_per_group
        Per-cluster floor.
    target_type / target_modality / expression_modality
        Metadata columns mirrored into the output for downstream
        introspection.

    Returns
    -------
    pandas.DataFrame
        Long-form with columns ``[target_id, target_type, target_modality,
        rbp, spearman_r, p_value, n_cells, n_groups_used,
        expression_modality]``.
    """
    common = target_matrix.index.intersection(expression_matrix.index)
    if len(common) < min_cells_per_group:
        return pd.DataFrame(columns=[
            "target_id", "target_type", "target_modality", "rbp",
            "spearman_r", "p_value", "n_cells",
            "n_groups_used", "expression_modality",
        ])
    T = target_matrix.loc[common]
    E = expression_matrix.loc[common]
    if cluster_labels is None:
        cl = pd.Series("all", index=common, name="cluster").astype(str)
    else:
        cl = cluster_labels.reindex(common).astype(str)
    clusters = sorted(
        cl.dropna().unique(), key=lambda x: int(x) if str(x).isdigit() else x
    )

    rows = []
    target_ids = list(T.columns)
    rbp_ids = list(E.columns)
    # Cluster membership and RBP detection are invariant across the two
    # loops below; rebuilding them per (target, RBP, cluster) dominated
    # the runtime.
    T_arr = T.to_numpy(dtype=np.float64)
    E_arr = E.to_numpy(dtype=np.float64)
    cluster_masks = [(cl == str(c)).to_numpy() for c in clusters]
    E_detected = E_arr > 0

    for ti, t_id in enumerate(target_ids):
        tvec = T_arr[:, ti]
        tvalid = ~np.isnan(tvec)
        if int(tvalid.sum()) < min_cells_per_group:
            continue
        in_cluster = [m & tvalid for m in cluster_masks]
        for ri, rbp in enumerate(rbp_ids):
            evec = E_arr[:, ri]
            detected = E_detected[:, ri]
            rs_per_cl = []
            ns_per_cl = []
            for base in in_cluster:
                cl_mask = base & detected
                n_cl = int(cl_mask.sum())
                if n_cl < min_cells_per_group:
                    continue
                r_cl, _ = spearmanr(tvec[cl_mask], evec[cl_mask])
                if not np.isnan(r_cl):
                    rs_per_cl.append(float(r_cl))
                    ns_per_cl.append(n_cl)
            if not rs_per_cl:
                continue
            r_comb, p_comb, n_used = fisher_z_combine(
                rs_per_cl, ns_per_cl, min_n=min_cells_per_group
            )
            if np.isnan(r_comb):
                continue
            rows.append({
                "target_id": t_id,
                "target_type": target_type,
                "target_modality": target_modality,
                "rbp": rbp,
                "spearman_r": r_comb,
                "p_value": p_comb,
                "n_cells": int(sum(ns_per_cl)),
                "n_groups_used": int(n_used),
                "expression_modality": expression_modality,
            })
    return pd.DataFrame(rows)


def rbp_differential_correlation(
    *,
    target_matrix: pd.DataFrame,
    expression_matrix: pd.DataFrame,
    condition_labels: pd.Series,
    group_a: str,
    group_b: str,
    min_cells_per_group: int = 20,
    target_type: str = "differential_feature",
    target_modality: str = "gene",
    expression_modality: str = "gene",
) -> pd.DataFrame:
    """Per-(target, RBP) condition-stratified correlation comparison.

    For each (target, RBP) pair, computes a Spearman correlation
    independently in cells of ``group_a`` and ``group_b``. Reports the
    difference ``r_diff = r_b − r_a`` and Mann-Whitney U on RBP
    expression itself, to flag whether any apparent rewiring is
    confounded by an expression shift.

    Returns
    -------
    pandas.DataFrame
        Long-form with columns ``[target_id, target_type, target_modality,
        rbp, r_a, r_b, r_diff, p_a, p_b, screen_p, n_a, n_b,
        mean_expr_a, mean_expr_b, delta_expr, wilcoxon_pvalue,
        expression_modality]``.
    """
    common = (
        target_matrix.index
        .intersection(expression_matrix.index)
        .intersection(condition_labels.dropna().index)
    )
    if len(common) < 2 * min_cells_per_group:
        return pd.DataFrame()

    cond = condition_labels.loc[common].astype(str)
    T = target_matrix.loc[common]
    E = expression_matrix.loc[common]
    mask_a = (cond == str(group_a)).to_numpy()
    mask_b = (cond == str(group_b)).to_numpy()
    if int(mask_a.sum()) < min_cells_per_group or int(mask_b.sum()) < min_cells_per_group:
        return pd.DataFrame()

    rows = []
    T_arr = T.to_numpy(dtype=np.float64)
    E_arr = E.to_numpy(dtype=np.float64)
    # The expression-shift screen (means + Mann-Whitney on the RBP's own
    # expression) depends on the RBP alone, so it is computed once per
    # RBP rather than once per (target, RBP).
    rbp_screen = []
    for ri in range(E_arr.shape[1]):
        evec = E_arr[:, ri]
        xa, xb = evec[mask_a], evec[mask_b]
        if (
            len(xa) > 0 and len(xb) > 0
            and not (xa.min() == xa.max() == xb.min() == xb.max())
        ):
            _, w_pv = mannwhitneyu(xa, xb, alternative="two-sided")
        else:
            w_pv = float("nan")
        rbp_screen.append((float(xa.mean()), float(xb.mean()), float(w_pv)))
    E_detected = E_arr > 0

    for ti, t_id in enumerate(T.columns):
        tvec = T_arr[:, ti]
        tvalid = ~np.isnan(tvec)
        if int(tvalid.sum()) < 2 * min_cells_per_group:
            continue
        base_a = mask_a & tvalid
        base_b = mask_b & tvalid
        for ri, rbp in enumerate(E.columns):
            evec = E_arr[:, ri]
            detected = E_detected[:, ri]
            m_a = base_a & detected
            m_b = base_b & detected
            n_a = int(m_a.sum())
            n_b = int(m_b.sum())
            if n_a < min_cells_per_group or n_b < min_cells_per_group:
                continue
            r_a, p_a = spearmanr(tvec[m_a], evec[m_a])
            r_b, p_b = spearmanr(tvec[m_b], evec[m_b])
            if np.isnan(r_a) or np.isnan(r_b):
                continue
            mean_a, mean_b, w_pv = rbp_screen[ri]
            rows.append({
                "target_id": t_id,
                "target_type": target_type,
                "target_modality": target_modality,
                "rbp": rbp,
                "r_a": float(r_a),
                "r_b": float(r_b),
                "r_diff": float(r_b - r_a),
                "p_a": float(p_a),
                "p_b": float(p_b),
                "screen_p": float(min(p_a, p_b)),
                "n_a": n_a,
                "n_b": n_b,
                "mean_expr_a": mean_a,
                "mean_expr_b": mean_b,
                "delta_expr": float(mean_b - mean_a),
                "wilcoxon_pvalue": float(w_pv),
                "expression_modality": expression_modality,
            })
    return pd.DataFrame(rows)
