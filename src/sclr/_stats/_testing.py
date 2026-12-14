"""Permutation nulls, the stratified χ² and Benjamini-Hochberg FDR."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import false_discovery_control, mannwhitneyu

from sclr._stats._association import CORR_METHODS, FixedPatternCorr

__all__ = [
    "StratifiedDesign",
    "apply_bh_per_pair",
    "bh_fdr",
    "cauchy_combine_p",
    "cell_shuffle_perm_null_cluster_aware",
    "label_permutation_delta",
    "mannwhitneyu_two_sided",
    "multinomial_perm_null_cluster_aware",
    "perm_z_p",
    "run_chunks",
    "stratified_chi2",
    "stratified_delta",
    "stratified_design",
    "stratified_permutation_p",
]

#: Permutations per parallel chunk. Fixed, so a null depends on the
#: caller's rng state and n_perms only, never on n_jobs.
_PERM_CHUNK = 256

#: Draws per sparse product in :func:`stratified_chi2`; bounds its
#: transcripts × draws work arrays.
_DRAW_BATCH = 64


def _perm_chunk_tasks(
    rng: np.random.Generator, n_perms: int,
) -> list[tuple[np.random.SeedSequence, int]]:
    """``[(seed_seq, size), ...]`` chunk schedule with independent spawned streams."""
    if n_perms <= 0:
        return []
    n_chunks = -(-n_perms // _PERM_CHUNK)
    sizes = [_PERM_CHUNK] * (n_chunks - 1) + [n_perms - _PERM_CHUNK * (n_chunks - 1)]
    seed_seqs = np.random.SeedSequence(int(rng.integers(0, np.iinfo(np.int64).max))).spawn(n_chunks)
    return [(ss, int(sz)) for ss, sz in zip(seed_seqs, sizes, strict=True)]


def run_chunks(worker: Callable, tasks: Sequence[tuple], n_jobs: int, *args) -> list:
    """``[worker(*task, *args) for task in tasks]``, over joblib processes when ``n_jobs != 1``."""
    if n_jobs == 0:
        msg = "n_jobs must be non-zero."
        raise ValueError(msg)
    if n_jobs is None or n_jobs == 1 or len(tasks) <= 1:
        return [worker(*task, *args) for task in tasks]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=n_jobs)(delayed(worker)(*task, *args) for task in tasks)


def _multinomial_null_chunk(
    seed: np.random.SeedSequence,
    size: int,
    finite: np.ndarray,
    rows_all: np.ndarray,
    cols_all: np.ndarray,
    vt_all: np.ndarray,
    p_all: np.ndarray,
    pair_rows: np.ndarray,
    pair_cols: np.ndarray,
    min_shared: int,
) -> np.ndarray:
    """``(n_pairs, size)`` draws of the Multinomial null for one chunk."""
    rng = np.random.default_rng(seed)
    cache = FixedPatternCorr(finite, min_shared=min_shared)
    frac_mat = np.full(finite.shape, np.nan, dtype=np.float64, order="F")
    null_block = np.full((len(pair_rows), size), np.nan, dtype=np.float64)
    for p in range(size):
        if rows_all.size:
            frac_mat[rows_all, cols_all] = rng.binomial(vt_all, p_all) / vt_all
        null_block[:, p] = cache.corr(frac_mat)[pair_rows, pair_cols]
    return null_block


def _cell_shuffle_null_chunk(
    seed: np.random.SeedSequence,
    size: int,
    arr: np.ndarray,
    finite: np.ndarray,
    buckets: list[tuple[int, np.ndarray]],
    pair_rows: np.ndarray,
    pair_cols: np.ndarray,
    known: np.ndarray,
    min_shared: int,
    corr_method: str,
) -> np.ndarray:
    """``(n_pairs, size)`` draws of the finite-conditioned cell-shuffle null for one chunk."""
    rng = np.random.default_rng(seed)
    cache = FixedPatternCorr(finite, min_shared=min_shared, method=corr_method)
    null_block = np.full((len(pair_rows), size), np.nan, dtype=np.float64)
    for p in range(size):
        shuf = arr.copy()
        for col, fin_rows in buckets:
            shuf[fin_rows, col] = rng.permuted(arr[fin_rows, col])
        r_mat = cache.corr(shuf)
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
    (or ``<= 0``) are NaN for that gene.

    Returns an ``(n_pairs, n_perms)`` array of null Spearman values, NaN
    where a pair fell below ``min_shared`` cells. The result depends on
    ``rng`` and ``n_perms`` only, never on ``n_jobs``.
    """
    n_cells = X.shape[0]
    n_candidates = len(candidates)
    if n_perms <= 0 or not pair_keys or n_candidates == 0:
        return np.full((len(pair_keys), max(n_perms, 0)), np.nan, dtype=np.float64)

    if cluster_labels is None:
        cl_codes = None
        n_cl = 0
    else:
        if len(cluster_labels) != n_cells:
            msg = f"cluster_labels length {len(cluster_labels)} != X rows {n_cells}."
            raise ValueError(msg)
        cl_codes, uniques = pd.factorize(cluster_labels, use_na_sentinel=True)
        n_cl = len(uniques)

    if sp.issparse(X) and not sp.isspmatrix_csc(X):
        X = X.tocsc()
    finite = np.zeros((n_cells, n_candidates), dtype=bool)
    rows_parts: list[np.ndarray] = []
    cols_parts: list[np.ndarray] = []
    vt_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []

    for gi, g in enumerate(candidates):
        sub = X[:, gene_groups[g]]
        c = sub.toarray().astype(np.float64, copy=False) if sp.issparse(sub) else np.asarray(sub, dtype=np.float64)
        totals = np.rint(c.sum(axis=1)).astype(np.int64)
        valid_idx = np.flatnonzero((totals >= min_count) & (totals > 0))
        if valid_idx.size == 0:
            continue
        finite[valid_idx, gi] = True
        dom = int(dominant_idx[g])
        p_global = _dominant_p(c, dom)
        p_vec = np.full(valid_idx.size, p_global, dtype=np.float64)
        if cl_codes is not None:
            valid_cl = cl_codes[valid_idx]
            for cl in range(n_cl):
                rel = np.flatnonzero(valid_cl == cl)
                if rel.size >= min_cells_per_cluster:
                    p_vec[rel] = _dominant_p(c[valid_idx[rel]], dom)
        rows_parts.append(valid_idx.astype(np.int32))
        cols_parts.append(np.full(valid_idx.size, gi, dtype=np.int32))
        vt_parts.append(totals[valid_idx])
        p_parts.append(p_vec)

    if rows_parts:
        rows_all = np.concatenate(rows_parts)
        cols_all = np.concatenate(cols_parts)
        vt_all = np.concatenate(vt_parts)
        p_all = np.concatenate(p_parts)
    else:
        rows_all = np.empty(0, dtype=np.int32)
        cols_all = np.empty(0, dtype=np.int32)
        vt_all = np.empty(0, dtype=np.int64)
        p_all = np.empty(0, dtype=np.float64)

    cand_pos = {g: i for i, g in enumerate(candidates)}
    pair_rows = np.array([cand_pos[a] for a, _ in pair_keys], dtype=np.int64)
    pair_cols = np.array([cand_pos[b] for _, b in pair_keys], dtype=np.int64)
    blocks = run_chunks(
        _multinomial_null_chunk,
        _perm_chunk_tasks(rng, n_perms),
        n_jobs,
        finite, rows_all, cols_all, vt_all, p_all, pair_rows, pair_cols, min_shared,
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

    Conditioned on each feature's observed finite support, finite values are
    permuted independently among the detected cells of each cluster. This
    breaks cross-feature association while preserving per-cluster marginals
    and exact pairwise detection overlap (``n_shared``). Unlabelled (NaN)
    cells are left fixed rather than pooled into a synthetic cluster.
    Returns an ``(n_pairs, n_perms)`` array, NaN where a pair fell below
    ``min_shared`` cells or names a feature outside the matrix; independent
    of ``n_jobs``.
    """
    if corr_method not in CORR_METHODS:
        msg = f"corr_method={corr_method!r}; expected one of {list(CORR_METHODS)}."
        raise ValueError(msg)
    if n_perms <= 0 or not pair_keys or feature_matrix.shape[1] == 0:
        return np.full((len(pair_keys), max(n_perms, 0)), np.nan, dtype=np.float64)

    cells = feature_matrix.index
    if cluster_labels is None:
        codes = np.zeros(len(cells), dtype=np.int64)
        cluster_ids = [0]
    else:
        reindexed = cluster_labels.reindex(cells)
        codes, uniques = pd.factorize(reindexed, use_na_sentinel=True)
        cluster_ids = list(range(len(uniques)))

    arr = feature_matrix.to_numpy(dtype=np.float64)
    finite = np.isfinite(arr)
    buckets: list[tuple[int, np.ndarray]] = []
    for cl in cluster_ids:
        rows = np.flatnonzero(codes == cl)
        if rows.size <= 1:
            continue
        for col in range(arr.shape[1]):
            fin_rows = rows[finite[rows, col]]
            if fin_rows.size > 1:
                buckets.append((col, fin_rows))

    feat_index = {c: i for i, c in enumerate(feature_matrix.columns)}
    known = np.array([a in feat_index and b in feat_index for a, b in pair_keys], dtype=bool)
    if not known.any():
        return np.full((len(pair_keys), n_perms), np.nan, dtype=np.float64)
    pair_rows = np.array([feat_index.get(a, 0) for a, _ in pair_keys], dtype=np.int64)
    pair_cols = np.array([feat_index.get(b, 0) for _, b in pair_keys], dtype=np.int64)
    blocks = run_chunks(
        _cell_shuffle_null_chunk,
        _perm_chunk_tasks(rng, n_perms),
        n_jobs,
        arr, finite, buckets, pair_rows, pair_cols, known, min_shared, corr_method,
    )
    return np.concatenate(blocks, axis=1)


def perm_z_p(
    r_obs: np.ndarray, null: np.ndarray, *, min_valid: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-row z-score and centered two-sided permutation p from an ``(n, n_perms)`` null.

    ``z = (r_obs - mean) / std`` over the finite draws and ``p = (k + 1) /
    (n_valid + 1)`` with ``k`` the finite draws satisfying
    ``|null - mean| >= |r_obs - mean|`` (preserving two-sided power when a
    cluster-aware null has nonzero mean). Rows with fewer than ``min_valid``
    finite draws or a non-finite ``r_obs`` are NaN with ``k = 0``.
    """
    r_obs = np.atleast_1d(np.asarray(r_obs, dtype=np.float64))
    null = np.atleast_2d(np.asarray(null, dtype=np.float64))
    finite = np.isfinite(null)
    n_valid = finite.sum(axis=1)
    ok = (n_valid >= min_valid) & np.isfinite(r_obs)
    filled = np.where(finite, null, 0.0)
    denom = np.maximum(n_valid, 1)
    mu = filled.sum(axis=1) / denom
    sigma = np.sqrt((np.where(finite, filled - mu[:, None], 0.0) ** 2).sum(axis=1) / denom)
    dev_obs = np.where(ok, np.abs(r_obs - mu), np.nan)
    tol = 1e-12 * np.maximum(dev_obs, 1.0)
    extreme = finite & (np.abs(filled - mu[:, None]) >= (dev_obs - tol)[:, None])
    k = np.where(ok, extreme.sum(axis=1), 0)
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
    """``fn(perm_b) − fn(perm_a)`` over ``n_perms`` label permutations; non-finite/None draws are dropped."""
    combined = np.vstack([counts_a, counts_b])
    n_a = counts_a.shape[0]
    out = []
    for _ in range(n_perms):
        idx = rng.permutation(len(combined))
        ra, rb = fn(combined[idx[:n_a]]), fn(combined[idx[n_a:]])
        if ra is not None and rb is not None and np.isfinite(ra) and np.isfinite(rb):
            out.append(float(rb) - float(ra))
    return np.asarray(out, dtype=np.float64)


class StratifiedDesign(NamedTuple):
    """Sparse operators of the stratified χ², over all genes at once.

    A gene-stratum is a (gene, stratum) holding molecules of the gene;
    ``n_c`` is a cell's molecules of the gene, ``n_s`` its stratum's, and
    ``π_sk`` transcript ``k``'s share of the stratum's pooled molecules.
    """

    residual: sp.csr_matrix  #: transcripts × cells, ``x_ck − n_c π_sk``
    molecules: sp.csr_matrix  #: gene-strata × cells, ``n_c``
    weight: sp.csr_matrix  #: transcripts × gene-strata, ``π_sk / n_s``
    n_stratum: np.ndarray  #: gene-strata × 1, ``n_s``
    tx_starts: np.ndarray  #: first transcript of each gene
    stratum_starts: np.ndarray  #: first gene-stratum of each gene


def stratified_design(counts: sp.csr_matrix, gene_of_tx: np.ndarray, codes: np.ndarray) -> StratifiedDesign:
    """Build the :class:`StratifiedDesign` of non-negative ``counts`` (cells × transcripts).

    ``gene_of_tx`` numbers the genes 0, 1, … along the columns, which run
    gene by gene, and every gene holds at least one molecule; ``codes`` are
    integer stratum codes per cell.
    """
    n_cells, n_tx = counts.shape
    if n_cells == 0 or n_tx == 0:
        msg = f"stratified_design requires non-empty counts; got shape {counts.shape}."
        raise ValueError(msg)
    gene_of_tx = np.asarray(gene_of_tx, dtype=np.int64)
    codes = np.asarray(codes, dtype=np.int64)
    n_genes = int(gene_of_tx[-1]) + 1
    n_strata = int(codes.max()) + 1
    gene_columns = sp.csr_matrix((np.ones(n_tx), (np.arange(n_tx), gene_of_tx)), shape=(n_tx, n_genes))
    per_cell = counts @ gene_columns
    per_cell.eliminate_zeros()
    per_cell = per_cell.tocoo()
    keys, gene_stratum = np.unique(per_cell.col.astype(np.int64) * n_strata + codes[per_cell.row], return_inverse=True)
    if np.unique(keys // n_strata).size != n_genes:
        msg = "stratified_design requires every gene to have at least one non-zero molecule."
        raise ValueError(msg)
    molecules = sp.csr_matrix((per_cell.data, (gene_stratum, per_cell.row)), shape=(len(keys), n_cells))
    n_stratum = np.asarray(molecules.sum(axis=1))
    stratum_rows = sp.csr_matrix((np.ones(n_cells), (codes, np.arange(n_cells))), shape=(n_strata, n_cells))
    pooled = (stratum_rows @ counts).tocoo()
    column = np.searchsorted(keys, gene_of_tx[pooled.col].astype(np.int64) * n_strata + pooled.row)
    share = sp.csr_matrix((pooled.data / n_stratum[column, 0], (pooled.col, column)), shape=(n_tx, len(keys)))
    return StratifiedDesign(
        residual=(counts.T - share @ molecules).tocsr(),
        molecules=molecules,
        weight=(share @ sp.diags(1 / n_stratum[:, 0])).tocsr(),
        n_stratum=n_stratum,
        tx_starts=np.searchsorted(gene_of_tx, np.arange(n_genes)),
        stratum_starts=np.searchsorted(keys // n_strata, np.arange(n_genes)),
    )


def stratified_chi2(labels: np.ndarray, design: StratifiedDesign) -> np.ndarray:
    """Pearson-style stratified score statistic per gene (rows) for each row of ``labels`` (draws × cells, True = group b).

    Σ_k (Σ_s D_sk)² / Σ_s W_sk, with D_sk a stratum's group-b count of
    transcript ``k`` minus its expectation ``n_bs π_sk`` and
    ``W_sk = π_sk n_as n_bs / n_s``: equals Pearson's χ² (without Yates'
    correction) when there is one stratum. Computes ``n_as`` directly from
    ``1 − b`` so single-group strata stay bit-exact zero even on fractional
    counts.
    """
    out = np.empty((len(design.tx_starts), len(labels)))
    for start in range(0, len(labels), _DRAW_BATCH):
        b = np.ascontiguousarray(labels[start:start + _DRAW_BATCH].T, dtype=np.float64)
        dev = design.residual @ b
        n_b = design.molecules @ b
        n_a = design.molecules @ (1.0 - b)
        var = design.weight @ (n_b * n_a)
        terms = np.divide(dev * dev, var, out=np.zeros_like(dev), where=var > 0)
        out[:, start:start + _DRAW_BATCH] = np.add.reduceat(terms, design.tx_starts, axis=0)
    return out


def stratified_delta(labels: np.ndarray, design: StratifiedDesign) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Within-stratum Δπ per transcript for one labelling (True = group b), and its support per gene.

    Δπ is Σ_s D_sk / Σ_s w_s with the Mantel–Haenszel weights
    ``w_s = n_as n_bs / n_s``: the weighted mean over strata of group b's
    share minus group a's. Computes ``n_as`` directly from ``1 − b`` so
    single-group strata never leak floating-point rounding dust. The support
    is the number of strata holding molecules of both groups and of their
    cells with molecules; Δπ is NaN for a gene with no such stratum.
    """
    b = labels.astype(np.float64)
    n_b = design.molecules @ b
    n_a = design.molecules @ (1.0 - b)
    n_stratum = design.n_stratum[:, 0]
    weight = (n_b * n_a) / n_stratum
    both = weight > 0
    n_tx = np.diff(np.r_[design.tx_starts, design.residual.shape[0]])
    gene_weight = np.repeat(np.add.reduceat(weight, design.stratum_starts), n_tx)
    return (
        np.divide(design.residual @ b, gene_weight, out=np.full(len(gene_weight), np.nan), where=gene_weight > 0),
        np.add.reduceat(both.astype(np.int64), design.stratum_starts),
        np.add.reduceat(both * np.diff(design.molecules.indptr), design.stratum_starts),
    )


def _within_stratum_permutations(
    codes: np.ndarray, labels: np.ndarray, size: int, rng: np.random.Generator,
) -> np.ndarray:
    """``(size, n)`` draws of ``labels``, each permuted strictly within its integer stratum."""
    codes = np.asarray(codes)
    labels = np.asarray(labels)
    n = len(codes)
    if size == 0 or n == 0:
        return np.empty((size, n), dtype=labels.dtype)
    perm_order = np.argsort(codes, kind="stable")
    sorted_codes = codes[perm_order]
    splits = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, n]
    buf = np.broadcast_to(labels[perm_order], (size, n)).copy()
    for a, b in zip(starts, ends, strict=True):
        if b - a > 1:
            buf[:, a:b] = rng.permuted(buf[:, a:b], axis=1)
    out = np.empty_like(buf)
    out[:, perm_order] = buf
    return out


def _stratified_exceedance_chunk(seed, size, stat, data, floor, codes, labels) -> np.ndarray:
    draws = _within_stratum_permutations(codes, labels, size, np.random.default_rng(seed))
    return (stat(draws, data) >= floor[:, None]).sum(axis=1)


def stratified_permutation_p(
    stat: Callable[[np.ndarray, object], np.ndarray],
    data: object,
    t_obs: np.ndarray,
    codes: np.ndarray,
    labels: np.ndarray,
    *,
    n_perms: int,
    rng: np.random.Generator,
    n_jobs: int = 1,
) -> np.ndarray:
    """Permutation P per item, with ``labels`` permuted among the cells of each stratum.

    ``stat(draws, data)`` maps an ``(n_draws, n_cells)`` label matrix to an
    ``(n_items, n_draws)`` matrix of statistics, ``t_obs`` holds the
    observed ones and ``P = (1 + #draws ≥ t_obs) / (1 + n_perms)`` (NaN where
    ``t_obs`` is non-finite). ``codes`` are integer stratum codes per cell.
    Independent of ``n_jobs``.
    """
    if n_perms < 0:
        msg = f"n_perms must be >= 0 (got {n_perms})."
        raise ValueError(msg)
    t_obs = np.asarray(t_obs, dtype=np.float64)
    finite_obs = np.isfinite(t_obs)
    floor = t_obs - 1e-9 * np.maximum(np.abs(t_obs), 1.0)
    exceedances = sum(
        run_chunks(
            _stratified_exceedance_chunk,
            _perm_chunk_tasks(rng, n_perms),
            n_jobs,
            stat, data, floor, codes, labels,
        ),
        np.zeros(len(t_obs), dtype=np.int64),
    )
    p = (1 + exceedances) / (1 + n_perms)
    return np.where(finite_obs, p, np.nan)


def bh_fdr(p_values: np.ndarray, *, mask: np.ndarray | None = None) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values.

    NaN entries, and positions where ``mask`` is False, are left out of
    the correction and returned as NaN. Non-NaN p-values outside ``[0, 1]``
    raise :class:`ValueError`.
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
        out[eligible] = false_discovery_control(p[eligible], method="bh")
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
    out = np.full(len(df), np.nan, dtype=np.float64)
    p_all = df[p_col].to_numpy(dtype=np.float64, na_value=np.nan)
    for pos in df.groupby(list(pair_cols), sort=False, observed=True).indices.values():
        out[pos] = bh_fdr(p_all[pos])
    df[out_col] = out
    return df
def cauchy_combine_p(p_values: Sequence[float] | np.ndarray) -> float:
    """Combine dependent p-values via the Cauchy combination test (ACAT; Liu & Xie 2020).

    Valid under arbitrary within-gene correlation structure (such as
    compositional transcript tests). Uses the exact small-p tail
    ``1 / (pi * p)`` below ``1e-15`` and returns ``p[0]`` for a single
    p-value.
    """
    p = np.asarray(p_values, dtype=np.float64)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return float("nan")
    if p.size == 1:
        return float(np.clip(p[0], 0.0, 1.0))
    if np.any(p <= 0.0):
        return 0.0
    p = np.minimum(p, 1.0 - 1e-15)
    small = p < 1e-15
    terms = np.empty_like(p)
    terms[small] = 1.0 / (np.pi * p[small])
    terms[~small] = np.tan((0.5 - p[~small]) * np.pi)
    stat = float(terms.mean())
    if stat > 1e15:
        return float(1.0 / (np.pi * stat))
    return float(np.clip(0.5 - np.arctan(stat) / np.pi, 0.0, 1.0))
def mannwhitneyu_two_sided(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sided Mann-Whitney U test matching ``scipy.stats.mannwhitneyu(..., method='auto')``.

    Avoids per-call SciPy validation overhead on large gene × pair loops while
    matching SciPy's exact/asymptotic decision (exact when ``min(n_a, n_b) <= 8``
    and no ties, otherwise continuity- and tie-corrected normal approximation).
    """
    n1, n2 = a.size, b.size
    n = n1 + n2
    xy = np.concatenate((a, b))
    order = np.argsort(xy, kind="quicksort")
    s = xy[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = s[1:] != s[:-1]
    starts = np.flatnonzero(diff)
    if starts.size == 1:
        return float(n1 * n2 / 2.0), 1.0
    if starts.size == n:
        if n1 <= 8 or n2 <= 8:
            res = mannwhitneyu(a, b, alternative="two-sided")
            return float(res.statistic), float(res.pvalue)
        pos_a = np.flatnonzero(order < n1)
        u1 = float(pos_a.sum() + n1) - n1 * (n1 + 1) / 2.0
        tie_term = 0.0
    else:
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n
        lens = ends - starts
        run_ranks = 0.5 * (starts + ends + 1.0)
        ranks = np.repeat(run_ranks, lens)
        u1 = float(ranks[order < n1].sum()) - n1 * (n1 + 1) / 2.0
        tie_term = float(np.sum(lens * (lens * lens - 1.0)))
    mu = n1 * n2 / 2.0
    var = (n1 * n2 / 12.0) * ((n + 1.0) - tie_term / (n * (n - 1.0)))
    if var <= 0.0:
        return u1, 1.0
    u_max = max(u1, n1 * n2 - u1)
    z = (u_max - mu - 0.5) / math.sqrt(var)
    p = min(1.0, math.erfc(z / math.sqrt(2.0)))
    return u1, p
