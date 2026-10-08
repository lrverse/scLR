"""Permutation nulls and Benjamini-Hochberg FDR."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from sclr._stats._association import (
    CORR_METHODS,
    _FixedPatternCorr,
    corr_matrix_nan_aware,
    label_order,
)

__all__ = [
    "apply_bh_per_pair",
    "bh_fdr",
    "cell_shuffle_perm_null_cluster_aware",
    "label_permutation_delta",
    "multinomial_perm_null_cluster_aware",
    "perm_z_p",
]

#: Permutations per parallel chunk. Fixed, so a null depends on the
#: caller's rng state and n_perms only, never on n_jobs.
_PERM_CHUNK = 256


def _perm_chunk_tasks(rng: np.random.Generator, n_perms: int) -> list[tuple[int, int]]:
    """``[(seed, size), ...]`` chunk schedule for ``n_perms`` permutations."""
    n_chunks = -(-n_perms // _PERM_CHUNK)
    sizes = [_PERM_CHUNK] * (n_chunks - 1) + [n_perms - _PERM_CHUNK * (n_chunks - 1)]
    seeds = rng.integers(0, np.iinfo(np.int64).max, size=n_chunks)
    return [(int(s), int(sz)) for s, sz in zip(seeds, sizes, strict=False)]


def _run_chunks(worker: Callable, tasks: Sequence[tuple], n_jobs: int, *args) -> list:
    """``[worker(*task, *args) for task in tasks]``, over joblib processes when ``n_jobs != 1``."""
    if n_jobs is None or n_jobs == 1:
        return [worker(*task, *args) for task in tasks]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=n_jobs)(delayed(worker)(*task, *args) for task in tasks)


def _multinomial_null_chunk(
    seed: int, size: int, plan: list, n_cells: int, n_candidates: int,
    pair_rows: np.ndarray, pair_cols: np.ndarray, min_shared: int,
) -> np.ndarray:
    """``(n_pairs, size)`` draws of the Multinomial null for one chunk."""
    rng = np.random.default_rng(seed)
    finite = np.zeros((n_cells, n_candidates), dtype=bool)
    for gi, (valid_idx, _vt, _groups) in enumerate(plan):
        finite[valid_idx, gi] = True
    cache = _FixedPatternCorr(finite, min_shared=min_shared)
    template = np.where(finite, 0.0, np.nan)
    frac_mat = np.empty((n_cells, n_candidates), dtype=np.float64, order="F")
    null_block = np.full((len(pair_rows), size), np.nan, dtype=np.float64)
    for p in range(size):
        frac_mat[:] = template
        for gi, (valid_idx, vt, groups) in enumerate(plan):
            vf = np.empty(len(vt), dtype=np.float64)
            for rel, p_dom in groups:
                vf[rel] = rng.binomial(vt[rel], p_dom) / vt[rel]
            frac_mat[valid_idx, gi] = vf
        null_block[:, p] = cache.corr(frac_mat)[pair_rows, pair_cols]
    return null_block


def _cell_shuffle_null_chunk(
    seed: int, size: int, arr: np.ndarray, cluster_rows: list,
    pair_rows: np.ndarray, pair_cols: np.ndarray, known: np.ndarray,
    min_shared: int, corr_method: str,
) -> np.ndarray:
    """``(n_pairs, size)`` draws of the cell-shuffle null for one chunk."""
    rng = np.random.default_rng(seed)
    null_block = np.full((len(pair_rows), size), np.nan, dtype=np.float64)
    for p in range(size):
        shuf = arr.copy()
        for rows in cluster_rows:
            if rows.size > 1:
                shuf[rows, :] = rng.permuted(arr[rows, :], axis=0)
        r_mat, _ = corr_matrix_nan_aware(shuf, min_shared=min_shared, method=corr_method)
        vals = r_mat[pair_rows, pair_cols]
        vals[~known] = np.nan
        null_block[:, p] = vals
    return null_block


def _dominant_p(counts: np.ndarray, dom: int) -> float:
    """Pooled share of column ``dom`` in ``counts``, floored at 1e-10."""
    p = np.clip(counts.sum(axis=0), 1e-10, None)
    return float(p[dom] / p.sum())


def multinomial_perm_null_cluster_aware(  # noqa: PLR0913
    X,
    *,
    gene_groups: dict[str, np.ndarray],
    dominant_idx: dict[str, int],
    candidates: Sequence[str],
    pair_keys: Sequence[tuple[str, str]],
    cluster_labels: pd.Series | None,
    n_perms: int,
    rng: np.random.Generator,
    min_count: int = 3,
    min_cells_per_cluster: int = 5,
    min_shared: int = 30,
    n_jobs: int = 1,
) -> np.ndarray:
    """Cluster-aware Multinomial null for dominant-fraction Spearman coordination.

    Under H₀ each gene's per-cell isoform counts are independent
    Multinomial draws with the per-cluster p-vector estimated from the
    data (the global one for clusters below ``min_cells_per_cluster``
    valid cells and for unlabelled cells). Only the dominant component is
    needed, whose marginal is exactly ``Binomial(total, p[dom])``, so
    that is what is drawn. Cells with a gene total below ``min_count``
    are NaN for that gene.

    Returns an ``(n_pairs, n_perms)`` array of null Spearman values, NaN
    where a pair fell below ``min_shared`` cells. The result depends on
    ``rng`` and ``n_perms`` only, never on ``n_jobs``.
    """
    n_cells = X.shape[0]
    if cluster_labels is None:
        clusters, cell_cluster = [], None
    else:
        clusters = label_order(cluster_labels)
        cell_cluster = cluster_labels.astype(str).to_numpy(dtype=object)
        cell_cluster[cluster_labels.isna().to_numpy()] = ""
    plan = []
    for g in candidates:
        c = np.asarray(X[:, gene_groups[g]], dtype=np.float64)
        totals = c.sum(axis=1).astype(np.int64)
        valid_idx = np.flatnonzero(totals >= min_count)
        dom = int(dominant_idx[g])
        p_global = _dominant_p(c, dom)
        groups: list[tuple[np.ndarray, float]] = []
        if cell_cluster is None:
            groups.append((np.arange(len(valid_idx)), p_global))
        else:
            valid_cl = cell_cluster[valid_idx]
            for cl in [*clusters, ""]:
                rel = np.flatnonzero(valid_cl == cl)
                if rel.size:
                    big = cl != "" and rel.size >= min_cells_per_cluster
                    groups.append((rel, _dominant_p(c[valid_idx[rel]], dom) if big else p_global))
        plan.append((valid_idx, totals[valid_idx], groups))

    cand_pos = {g: i for i, g in enumerate(candidates)}
    pair_rows = np.array([cand_pos[a] for a, _ in pair_keys], dtype=np.int64)
    pair_cols = np.array([cand_pos[b] for _, b in pair_keys], dtype=np.int64)
    if n_perms <= 0:
        return np.full((len(pair_keys), 0), np.nan, dtype=np.float64)
    blocks = _run_chunks(
        _multinomial_null_chunk, _perm_chunk_tasks(rng, n_perms), n_jobs,
        plan, n_cells, len(candidates), pair_rows, pair_cols, min_shared,
    )
    return np.concatenate(blocks, axis=1)


def cell_shuffle_perm_null_cluster_aware(
    feature_matrix: pd.DataFrame,
    *,
    pair_keys: Sequence[tuple[str, str]],
    cluster_labels: pd.Series | None,
    n_perms: int,
    rng: np.random.Generator,
    min_shared: int = 30,
    corr_method: str = "spearman",
    n_jobs: int = 1,
) -> np.ndarray:
    """Within-cluster cell-shuffle null for a bounded-ratio feature matrix.

    Each feature's values are permuted independently among the cells of
    each cluster, which breaks cross-feature association while keeping
    every feature's per-cluster marginal. Returns an ``(n_pairs,
    n_perms)`` array, NaN where a pair fell below ``min_shared`` cells or
    names a feature outside the matrix; independent of ``n_jobs``.
    """
    if corr_method not in CORR_METHODS:
        msg = f"corr_method={corr_method!r}; expected one of {list(CORR_METHODS)}."
        raise ValueError(msg)
    cells = feature_matrix.index
    codes = (
        np.zeros(len(cells), dtype=int) if cluster_labels is None
        else pd.Categorical(cluster_labels.reindex(cells).astype(str)).codes
    )
    cluster_rows = [np.flatnonzero(codes == c) for c in np.unique(codes)]
    arr = feature_matrix.to_numpy(dtype=np.float64)
    feat_index = {c: i for i, c in enumerate(feature_matrix.columns)}
    known = np.array([a in feat_index and b in feat_index for a, b in pair_keys], dtype=bool)
    pair_rows = np.array([feat_index.get(a, 0) for a, _ in pair_keys], dtype=np.int64)
    pair_cols = np.array([feat_index.get(b, 0) for _, b in pair_keys], dtype=np.int64)
    if n_perms <= 0:
        return np.full((len(pair_keys), 0), np.nan, dtype=np.float64)
    blocks = _run_chunks(
        _cell_shuffle_null_chunk, _perm_chunk_tasks(rng, n_perms), n_jobs,
        arr, cluster_rows, pair_rows, pair_cols, known, min_shared, corr_method,
    )
    return np.concatenate(blocks, axis=1)


def perm_z_p(
    r_obs: np.ndarray, null: np.ndarray, *, min_valid: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-row z-score and two-sided permutation p from an ``(n, n_perms)`` null.

    ``z = (r_obs − mean) / std`` over the finite draws and ``p = (k + 1) /
    (n_valid + 1)`` with ``k`` the draws at least as extreme as
    ``|r_obs|``. Returns ``(z, p, k, n_valid)``; rows with fewer than
    ``min_valid`` finite draws are NaN with ``k = 0``.
    """
    r_obs = np.atleast_1d(np.asarray(r_obs, dtype=np.float64))
    null = np.atleast_2d(np.asarray(null, dtype=np.float64))
    finite = np.isfinite(null)
    n_valid = finite.sum(axis=1)
    ok = n_valid >= min_valid
    filled = np.where(finite, null, 0.0)
    denom = np.maximum(n_valid, 1)
    mu = filled.sum(axis=1) / denom
    sigma = np.sqrt((np.where(finite, filled - mu[:, None], 0.0) ** 2).sum(axis=1) / denom)
    k = np.where(ok, (np.abs(null) >= np.abs(r_obs)[:, None]).sum(axis=1), 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(ok & (sigma > 1e-10), (r_obs - mu) / sigma, np.nan)
    p = np.where(ok, (k + 1) / (n_valid + 1), np.nan)
    return z, p, k.astype(np.int64), n_valid.astype(np.int64)


def label_permutation_delta(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    fn: Callable[[np.ndarray], float | None],
    *,
    n_perms: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """``fn(perm_b) − fn(perm_a)`` over ``n_perms`` label permutations; draws where ``fn`` returns ``None`` are dropped."""
    combined = np.vstack([counts_a, counts_b])
    n_a = counts_a.shape[0]
    out = []
    for _ in range(n_perms):
        idx = rng.permutation(len(combined))
        ra, rb = fn(combined[idx[:n_a]]), fn(combined[idx[n_a:]])
        if ra is not None and rb is not None:
            out.append(rb - ra)
    return np.asarray(out, dtype=np.float64)


def bh_fdr(p_values: np.ndarray, *, mask: np.ndarray | None = None) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values.

    NaN entries, and positions where ``mask`` is False, are left out of
    the correction and returned as NaN.
    """
    p = np.asarray(p_values, dtype=np.float64)
    eligible = ~np.isnan(p)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != p.shape:
            msg = f"mask shape {mask.shape} != p_values shape {p.shape}."
            raise ValueError(msg)
        eligible &= mask
    out = np.full_like(p, np.nan)
    if eligible.any():
        out[eligible] = multipletests(p[eligible], method="fdr_bh")[1]
    return out


def apply_bh_per_pair(
    df: pd.DataFrame,
    *,
    p_col: str = "p_value",
    pair_cols: Sequence[str] = ("group_a", "group_b"),
    out_col: str = "p_adj",
) -> pd.DataFrame:
    """:func:`bh_fdr` within each ``pair_cols`` stratum; returns a copy with ``out_col``."""
    df = df.copy()
    df[out_col] = np.nan
    for _, sub in df.groupby(list(pair_cols), sort=False):
        df.loc[sub.index, out_col] = bh_fdr(sub[p_col].to_numpy())
    return df
