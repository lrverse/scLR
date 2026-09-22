"""From a table or a null distribution to a p-value, and from p-values to
an error-rate-controlled call.

Three layers of the same pipeline:

- **contingency** — top-K pooling and the Fisher / χ² dispatch. Fisher
  beyond 2×2 is Monte-Carlo in SciPy ≥ 1.15; :func:`fisher_test` seeds
  the resampler so callers are reproducible.
- **permutation** — cluster-aware nulls for coordination tests, and the
  Clopper-Pearson upper bound used to make the significance call robust
  to Monte-Carlo error in the null (rather than the point estimate
  ``(k+1)/(B+1)``).
- **FDR** — Benjamini-Hochberg with an optional mask, so a caller can
  restrict the correction to converged tests and keep biased-but-finite
  statistics out of the denominator.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as sps
from scipy.stats import beta, chi2_contingency, fisher_exact

from sclr._exceptions import StatisticalError
from sclr._stats._association import CORR_METHODS, corr_matrix_nan_aware

__all__ = [
    "topk_or_active_pool",
    "fisher_test",
    "fisher_chi2_dispatch",
    "multinomial_perm_null_cluster_aware",
    "cell_shuffle_perm_null_cluster_aware",
    "perm_p_with_clopper_pearson_upper",
    "label_permutation_delta",
    "bh_fdr",
    "apply_bh_per_pair",
]

#: Seed for the r×c Fisher resampler. SciPy ≥ 1.15 answers tables wider
#: than 2×2 with a Monte-Carlo permutation p-value rather than the
#: (intractable) exact one; left unseeded it makes every caller
#: irreproducible run to run, so the resampler gets a fixed generator.
FISHER_MC_SEED = 0

_FISHER_RXC_MC = (
    sps.MonteCarloMethod
    if "method" in inspect.signature(fisher_exact).parameters
    else None
)


def fisher_test(table: np.ndarray) -> Optional[tuple[float, float]]:
    """``(statistic, p_value)`` from Fisher's test, or ``None``.

    A 2×2 table gets the exact conditional (hypergeometric) test and a
    real odds-ratio statistic. Wider tables have no tractable exact
    test: SciPy ≥ 1.15 answers them by Monte-Carlo permutation — seeded
    here with :data:`FISHER_MC_SEED` so repeated runs agree, and
    reported with a NaN statistic since no odds ratio is defined.
    ``None`` means the installed SciPy has no r×c Fisher at all, and
    the caller should keep whatever asymptotic answer it has.

    Note that r×c p-values carry Monte-Carlo error and cannot resolve
    below roughly ``1/n_resamples``.
    """
    # SciPy casts to int64, which truncates toward zero; counts that
    # passed the integer-like gate at 1e-9 tolerance must round first.
    table = np.rint(np.asarray(table, dtype=np.float64))
    if table.shape == (2, 2):
        res = fisher_exact(table)
        return float(res.statistic), float(res.pvalue)
    if _FISHER_RXC_MC is None:
        return None
    res = fisher_exact(
        table, method=_FISHER_RXC_MC(rng=np.random.default_rng(FISHER_MC_SEED))
    )
    return float("nan"), float(res.pvalue)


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

    For 2×2 tables we always use Fisher (cheap and exact). For larger
    tables Fisher is Monte-Carlo and slow on a (groups × K) layout, so
    χ² is the default; the ``fisher_max_*`` knobs let the caller request
    Fisher on small-K, small-total tables. An installed SciPy without
    r×c Fisher yields χ² for those, reported honestly as ``"chi2"``.

    Returns
    -------
    (statistic, p_value, method)
        ``method ∈ {"fisher", "chi2"}``. The statistic is the odds ratio
        for a 2×2 Fisher result and NaN for a wider one.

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
        result = fisher_test(arr)
        if result is not None:
            return result[0], result[1], "fisher"
    stat, p, _, _ = chi2_contingency(arr)
    return float(stat), float(p), "chi2"

def _to_dense_subset(X, idx):
    """Return ``X[:, idx]`` as a dense float64 array."""
    if sp.issparse(X):
        return np.asarray(X[:, idx].todense(), dtype=np.float64)
    return np.asarray(X[:, idx], dtype=np.float64)


#: Permutations per parallel chunk. Fixed (never derived from n_jobs),
#: so a null is a deterministic function of the caller's rng state and
#: n_perms alone — the same result on 1 worker or 16.
_PERM_CHUNK = 256


def _perm_chunk_tasks(
    rng: np.random.Generator, n_perms: int
) -> list[tuple[int, int]]:
    """``[(seed, size), ...]`` chunk schedule for a permutation null."""
    n_chunks = -(-n_perms // _PERM_CHUNK)
    sizes = [_PERM_CHUNK] * (n_chunks - 1)
    sizes.append(n_perms - _PERM_CHUNK * (n_chunks - 1))
    seeds = rng.integers(0, np.iinfo(np.int64).max, size=n_chunks)
    return [(int(s), int(sz)) for s, sz in zip(seeds, sizes)]


def _run_perm_chunks(worker, tasks, n_jobs: int, *args):
    """Run ``worker(seed, size, *args)`` over ``tasks``, optionally parallel.

    ``worker`` must be a module-level function (picklable for loky).
    """
    if n_jobs is None or n_jobs == 1:
        return [worker(seed, size, *args) for seed, size in tasks]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=n_jobs)(
        delayed(worker)(seed, size, *args) for seed, size in tasks
    )


def _multinomial_null_chunk(
    seed: int,
    size: int,
    plan: list,
    n_cells: int,
    n_candidates: int,
    pair_rows: np.ndarray,
    pair_cols: np.ndarray,
    min_shared: int,
) -> np.ndarray:
    """One chunk of the Multinomial null: ``(n_pairs, size)`` draws."""
    from sclr._stats._association import _FixedPatternCorr

    rng = np.random.default_rng(seed)
    finite = np.zeros((n_cells, n_candidates), dtype=bool)
    for gi, (valid_idx, vt, _groups) in enumerate(plan):
        if len(vt):
            finite[valid_idx, gi] = True
    # NaN pattern is fixed across permutations (a cell is valid for a
    # gene or it is not), so the pattern grouping is hoisted out of the
    # per-permutation correlation.
    cache = _FixedPatternCorr(finite, min_shared=min_shared)
    template = np.where(finite, 0.0, np.nan)
    frac_mat = np.empty((n_cells, n_candidates), dtype=np.float64, order="F")
    null_block = np.full((len(pair_rows), size), np.nan, dtype=np.float64)
    for p in range(size):
        frac_mat[:] = template
        for gi, (valid_idx, vt, groups) in enumerate(plan):
            if not len(vt):
                continue
            vf = np.empty(len(vt), dtype=np.float64)
            for rel, p_dom in groups:
                vf[rel] = rng.binomial(vt[rel], p_dom) / vt[rel]
            frac_mat[valid_idx, gi] = vf
        r_mat = cache.corr(frac_mat)
        null_block[:, p] = r_mat[pair_rows, pair_cols]
    return null_block


def _cell_shuffle_null_chunk(
    seed: int,
    size: int,
    arr: np.ndarray,
    cluster_rows: list,
    pair_rows: np.ndarray,
    pair_cols: np.ndarray,
    known: np.ndarray,
    min_shared: int,
    corr_method: str,
) -> np.ndarray:
    """One chunk of the cell-shuffle null: ``(n_pairs, size)`` draws."""
    rng = np.random.default_rng(seed)
    null_block = np.full((len(pair_rows), size), np.nan, dtype=np.float64)
    for p in range(size):
        shuf = arr.copy()
        for rows in cluster_rows:
            if rows.size < 2:
                continue
            # rng.permuted(axis=0) = an independent uniform permutation
            # of each column — the same law as one rng.permutation per
            # feature, drawn in one vectorized call.
            shuf[rows, :] = rng.permuted(arr[rows, :], axis=0)
        r_mat, _ = corr_matrix_nan_aware(
            shuf, min_shared=min_shared, method=corr_method
        )
        vals = r_mat[pair_rows, pair_cols]
        vals[~known] = np.nan
        null_block[:, p] = vals
    return null_block


def multinomial_perm_null_cluster_aware(
    X,
    *,
    gene_groups: dict[str, np.ndarray],
    dominant_idx: dict[str, int],
    candidates: Sequence[str],
    pair_keys: Sequence[tuple[str, str]],
    cluster_labels: Optional[pd.Series],
    n_perms: int,
    rng: np.random.Generator,
    min_count: int = 3,
    min_cells_per_cluster: int = 5,
    min_shared: int = 30,
    verbose: bool = False,
    n_jobs: int = 1,
) -> np.ndarray:
    """Cluster-aware Multinomial permutation null for dominant-fraction
    Spearman coordination.

    Under H₀ "no cross-gene coordination of dominant-tx fraction", per-
    cell isoform counts for each gene are independent Multinomial draws
    with per-cluster p-vectors estimated from observed data. Clusters
    with fewer than ``min_cells_per_cluster`` valid cells fall back to
    the gene's global p_hat — the fallback count is reported via
    ``verbose=True`` (never silently swallowed).

    The null statistic consumes only each draw's dominant component
    (dominant fraction = draw[dom] / total), and the marginal law of a
    single Multinomial component is exactly ``Binomial(total, p[dom])``
    — so draws are sampled from that marginal directly, one vectorized
    binomial call per (gene, cluster) instead of one K-dimensional
    multinomial call per cell. This is an identity, not an
    approximation.

    Reproducibility: the result is a deterministic function of ``rng``'s
    state and ``n_perms``, and is independent of ``n_jobs`` (fixed-size
    permutation chunks carry chunk seeds drawn once up front).

    Parameters
    ----------
    X
        Cells × isoforms count matrix on the transcript modality.
    gene_groups
        Map gene_id → column indices into ``X``.
    dominant_idx
        Map gene_id → integer index (into ``gene_groups[gene]``) of the
        dominant transcript for that gene.
    candidates
        Gene ids whose dominant-fraction we will generate null draws for.
    pair_keys
        ``[(gene1, gene2), ...]`` pair list to score under the null.
    cluster_labels
        Per-cell cluster label, indexed by row of ``X``. ``None`` →
        single global p_hat per gene.
    n_perms
        Number of permutations.
    rng
        :class:`numpy.random.Generator` for reproducibility.
    min_count, min_cells_per_cluster
        Floors for "valid cell" (per-gene total ≥ min_count) and per-
        cluster cell count threshold for the cluster-specific p_hat.
    min_shared
        Per-pair non-NaN intersection floor for a draw to contribute.
        **Pass the same value the observed correlation used** — a null
        qualified under a different rule is not a null for that
        statistic.
    n_jobs
        Worker processes for the permutation chunks; ``1`` (default)
        runs in-process. Any value yields the identical result.

    Returns
    -------
    numpy.ndarray, shape (n_pairs, n_perms)
        Per-pair, per-permutation null Spearman correlation. NaN where
        the pair fell below ``min_shared`` shared non-NaN cells in that
        draw, or the correlation was undefined.
    """
    n_cells = X.shape[0]

    if cluster_labels is not None:
        clusters = sorted(
            cluster_labels.dropna().unique(),
            key=lambda x: int(x) if str(x).isdigit() else x,
        )
        cell_cluster = np.asarray(cluster_labels.values, dtype=str)
    else:
        clusters = None
        cell_cluster = None

    gene_data: dict[str, dict] = {}
    n_fallback_total = 0
    n_slots_total = 0
    for g in candidates:
        idx = gene_groups[g]
        c = _to_dense_subset(X, idx)
        t = c.sum(axis=1).astype(int)
        valid = t >= min_count
        p_global = np.clip(c.sum(axis=0).astype(float), 1e-10, None)
        p_global /= p_global.sum()
        d = {
            "totals": t,
            "p_global": p_global,
            "dom": int(dominant_idx[g]),
            "valid": valid,
            "K": int(len(idx)),
        }
        if clusters is not None:
            per_cluster = {}
            for cl in clusters:
                cl_str = str(cl)
                mask = (cell_cluster == cl_str) & valid
                n_cl = int(mask.sum())
                if n_cl >= min_cells_per_cluster:
                    p_cl = np.clip(c[mask].sum(axis=0).astype(float), 1e-10, None)
                    p_cl /= p_cl.sum()
                    per_cluster[cl_str] = p_cl
                else:
                    per_cluster[cl_str] = p_global
                    n_fallback_total += 1
                n_slots_total += 1
            d["p_cluster"] = per_cluster
        gene_data[g] = d

    if verbose and clusters is not None and n_fallback_total > 0:
        pct = 100.0 * n_fallback_total / max(n_slots_total, 1)
        warnings.warn(
            f"Cluster-aware null: {n_fallback_total}/{n_slots_total} "
            f"({pct:.1f}%) (gene, cluster) slots had < "
            f"{min_cells_per_cluster} valid cells and fell back to the "
            "global p_hat.",
            stacklevel=2,
        )

    # Sampling plan: per gene, the valid-cell index, totals, and cell
    # groups sharing one dominant-component probability (per cluster,
    # with unlabeled/NaN-cluster cells on the gene's global p_hat).
    plan = []
    for g in candidates:
        d = gene_data[g]
        valid_idx = np.flatnonzero(d["valid"]).astype(np.int64)
        vt = d["totals"][d["valid"]].astype(np.int64)
        dom = d["dom"]
        groups: list[tuple[np.ndarray, float]] = []
        if len(vt):
            if clusters is not None and "p_cluster" in d:
                valid_cl = cell_cluster[d["valid"]]
                assigned = np.zeros(len(vt), dtype=bool)
                for cl in clusters:
                    cl_str = str(cl)
                    rel = np.flatnonzero(valid_cl == cl_str)
                    if rel.size:
                        p_vec = d["p_cluster"].get(cl_str, d["p_global"])
                        groups.append((rel, float(p_vec[dom])))
                        assigned[rel] = True
                rel = np.flatnonzero(~assigned)
                if rel.size:
                    groups.append((rel, float(d["p_global"][dom])))
            else:
                groups.append(
                    (np.arange(len(vt)), float(d["p_global"][dom]))
                )
        plan.append((valid_idx, vt, groups))

    cand_pos = {g: i for i, g in enumerate(candidates)}
    pair_rows = np.array([cand_pos[a] for a, _ in pair_keys], dtype=np.int64)
    pair_cols = np.array([cand_pos[b] for _, b in pair_keys], dtype=np.int64)

    if n_perms <= 0:
        return np.full((len(pair_keys), 0), np.nan, dtype=np.float64)

    tasks = _perm_chunk_tasks(rng, n_perms)
    blocks = _run_perm_chunks(
        _multinomial_null_chunk, tasks, n_jobs,
        plan, n_cells, len(candidates), pair_rows, pair_cols, min_shared,
    )
    return np.concatenate(blocks, axis=1)


def cell_shuffle_perm_null_cluster_aware(
    feature_matrix: pd.DataFrame,
    *,
    pair_keys: Sequence[tuple[str, str]],
    cluster_labels: Optional[pd.Series],
    n_perms: int,
    rng: np.random.Generator,
    min_shared: int = 30,
    corr_method: str = "spearman",
    n_jobs: int = 1,
) -> np.ndarray:
    """Cell-shuffle permutation null for continuous-ratio coordination.

    Used by event-level (PSI) and junction-level (CLR / proportion)
    coordination — values are bounded continuous, not counts, so a
    Multinomial draw is not the right null. Instead, **within each
    cluster**, the rows of the feature matrix are shuffled
    independently per feature; that breaks coordination across
    features while preserving each feature's per-cluster marginal
    distribution.

    Parameters
    ----------
    feature_matrix
        Cells × candidates ratio matrix (NaN-tolerant).
    pair_keys
        ``[(feature1, feature2), ...]`` to score.
    cluster_labels
        Optional per-cell cluster Series (index = feature_matrix.index).
        ``None`` ⇒ single global cluster.
    n_perms, rng
        Permutation count and reproducible RNG.
    min_shared
        Per-pair non-NaN intersection floor for a draw to contribute.
    corr_method
        ``"spearman"`` (default) or ``"pearson"``. Mutual-information
        nulls are not routed here — they have a different statistic
        but the same null structure.
    n_jobs
        Worker processes for the permutation chunks; ``1`` (default)
        runs in-process. Any value yields the identical result (the
        chunk schedule and its seeds are drawn once up front).

    Returns
    -------
    numpy.ndarray, shape (n_pairs, n_perms)
        Per-pair, per-permutation correlation under the null.
        NaN where the pair fell below ``min_shared`` non-NaN cells.
    """
    cell_index = feature_matrix.index
    if cluster_labels is None:
        cluster_array = np.zeros(len(cell_index), dtype=int)
        cluster_ids = [0]
    else:
        cl = cluster_labels.reindex(cell_index).astype(str)
        cluster_array = pd.Categorical(cl).codes
        cluster_ids = list(range(int(cluster_array.max()) + 1))
    cluster_rows = {
        cid: np.where(cluster_array == cid)[0] for cid in cluster_ids
    }

    arr = feature_matrix.to_numpy(dtype=np.float64, copy=False)
    feat_index = {c: i for i, c in enumerate(feature_matrix.columns)}

    n_pairs = len(pair_keys)

    if corr_method not in CORR_METHODS:
        raise ValueError(
            f"cell_shuffle_perm_null_cluster_aware: corr_method="
            f"{corr_method!r}; expected one of {list(CORR_METHODS)}."
        )
    # A pair naming a feature outside the matrix stays NaN for every draw.
    known = np.array(
        [f1 in feat_index and f2 in feat_index for f1, f2 in pair_keys], dtype=bool
    )
    pair_rows = np.array([feat_index.get(f1, 0) for f1, _ in pair_keys], dtype=np.int64)
    pair_cols = np.array([feat_index.get(f2, 0) for _, f2 in pair_keys], dtype=np.int64)

    if n_perms <= 0:
        return np.full((n_pairs, 0), np.nan, dtype=np.float64)

    # Shuffle each feature independently within each cluster — the
    # canonical SCASL / SPLISOSM-style cluster-aware null — vectorized
    # per cluster inside the chunk worker.
    rows_list = [cluster_rows[cid] for cid in cluster_ids]
    tasks = _perm_chunk_tasks(rng, n_perms)
    blocks = _run_perm_chunks(
        _cell_shuffle_null_chunk, tasks, n_jobs,
        arr, rows_list, pair_rows, pair_cols, known, min_shared,
        corr_method,
    )
    return np.concatenate(blocks, axis=1)


def perm_p_with_clopper_pearson_upper(
    r_obs: float, null_row: np.ndarray, *, ci_quantile: float = 0.975,
) -> tuple[float, float, float, int, int]:
    """Permutation p with Clopper-Pearson upper bound.

    Returns
    -------
    (z, p_point, p_upper, k, n_valid)
        ``z``         — (r_obs − mean(null)) / std(null).
        ``p_point``   — ``(k+1)/(n_valid+1)`` two-sided permutation p.
        ``p_upper``   — Clopper-Pearson one-sided upper bound on the
                       binomial proportion ``k/n_valid``. Equivalent to
                       the upper end of a 95% two-sided exact CI; used
                       one-sided here so ``p_upper < α`` ⇔ "the true
                       permutation p is below α with 97.5% confidence".
        ``k``         — count of null draws at least as extreme as r_obs.
        ``n_valid``   — count of non-NaN null draws.
    """
    null = null_row[~np.isnan(null_row)]
    n_valid = int(len(null))
    if n_valid < 10:
        return float("nan"), float("nan"), float("nan"), 0, n_valid
    mu = float(null.mean())
    sigma = float(null.std())
    z = (r_obs - mu) / sigma if sigma > 1e-10 else float("nan")
    k = int(np.sum(np.abs(null) >= abs(r_obs)))
    p_point = (k + 1) / (n_valid + 1)
    if k < n_valid:
        p_upper = float(beta.ppf(ci_quantile, k + 1, n_valid - k))
    else:
        p_upper = 1.0
    return float(z), float(p_point), float(p_upper), k, n_valid


def label_permutation_delta(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    fn: Callable[[np.ndarray], Optional[float]],
    *,
    n_perms: int,
    rng: np.random.Generator,
    min_per_side: int,
) -> np.ndarray:
    """Label-permutation null returning ``fn(perm_a) − fn(perm_b)``.

    Used by :func:`sclr.tl.differential_variability` with ``fn`` set to
    a thin wrapper around :func:`sclr._stats._models.rho_only`.

    Pairs that fail ``fn`` (return None) for either side are dropped
    from the null. The returned array always has length ≤ ``n_perms``.
    """
    combined = np.vstack([counts_a, counts_b])
    n_a = counts_a.shape[0]
    out: list[float] = []
    for _ in range(n_perms):
        idx = rng.permutation(len(combined))
        pa = combined[idx[:n_a]]
        pb = combined[idx[n_a:]]
        ra = fn(pa)
        rb = fn(pb)
        if ra is None or rb is None:
            continue
        out.append(rb - ra)
    return np.asarray(out, dtype=np.float64)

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
