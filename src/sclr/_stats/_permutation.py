"""Permutation primitives for coordination and differential tests.

Two distinct nulls are implemented:

- :func:`multinomial_perm_null_cluster_aware`: under the null of "no
  coordination of dominant-isoform usage across genes", per-cell
  counts of each gene are draws from a Multinomial distribution with
  cluster-specific p-vectors. The cluster-aware structure removes
  cell-type confounding from the null distribution.

- :func:`label_permutation_delta`: classic label-shuffling null for
  ``tl.differential_variability``. Given a per-gene scalar statistic
  ``fn(counts) → float``, returns the null distribution of
  ``fn(perm_a) − fn(perm_b)`` over ``n_perms`` shuffles.

The :func:`perm_p_with_clopper_pearson_upper` helper computes the
significance call that survives Monte-Carlo error: instead of using
the permutation p-value point estimate ``(k+1)/(B+1)``, we use the
Clopper-Pearson 97.5% one-sided upper bound on the binomial
proportion ``k/B``. Calling "significant" iff ``p_upper < threshold``
makes the call robust to permutation noise.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import beta, spearmanr


__all__ = [
    "multinomial_perm_null_cluster_aware",
    "cell_shuffle_perm_null_cluster_aware",
    "perm_p_with_clopper_pearson_upper",
    "label_permutation_delta",
]


def _to_dense_subset(X, idx):
    """Return ``X[:, idx]`` as a dense float64 array."""
    if sp.issparse(X):
        return np.asarray(X[:, idx].todense(), dtype=np.float64)
    return np.asarray(X[:, idx], dtype=np.float64)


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
    verbose: bool = False,
) -> np.ndarray:
    """Cluster-aware Multinomial permutation null for dominant-fraction
    Spearman coordination.

    Under H₀ "no cross-gene coordination of dominant-tx fraction", per-
    cell isoform counts for each gene are independent Multinomial draws
    with per-cluster p-vectors estimated from observed data. Clusters
    with fewer than ``min_cells_per_cluster`` valid cells fall back to
    the gene's global p_hat — the fallback count is reported via
    ``verbose=True`` (never silently swallowed).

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

    Returns
    -------
    numpy.ndarray, shape (n_pairs, n_perms)
        Per-pair, per-permutation null Spearman correlation. NaN where
        a pair has < 30 shared non-NaN cells in a draw (the same
        threshold used by the observed-correlation step).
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

    null = np.full((len(pair_keys), n_perms), np.nan, dtype=np.float64)
    pair_index = {(a, b): i for i, (a, b) in enumerate(pair_keys)}

    for perm in range(n_perms):
        per_gene_frac: dict[str, np.ndarray] = {}
        for g in candidates:
            d = gene_data[g]
            frac = np.full(n_cells, np.nan, dtype=np.float64)
            valid_mask = d["valid"]
            vt = d["totals"][valid_mask]
            if len(vt) == 0:
                per_gene_frac[g] = frac
                continue
            if clusters is not None and "p_cluster" in d:
                valid_cl = cell_cluster[valid_mask]
                draws = np.stack([
                    rng.multinomial(int(t_i), d["p_cluster"].get(cl_i, d["p_global"]))
                    for t_i, cl_i in zip(vt, valid_cl)
                ])
            else:
                draws = np.stack([rng.multinomial(int(t), d["p_global"]) for t in vt])
            pt = draws.sum(axis=1)
            nz = pt > 0
            vf = np.zeros(len(vt))
            vf[nz] = draws[nz, d["dom"]] / pt[nz]
            frac[valid_mask] = vf
            per_gene_frac[g] = frac

        for (g1, g2) in pair_keys:
            v1 = per_gene_frac[g1]
            v2 = per_gene_frac[g2]
            s = ~np.isnan(v1) & ~np.isnan(v2)
            if int(s.sum()) < 30:
                continue
            r, _ = spearmanr(v1[s], v2[s])
            if not np.isnan(r):
                null[pair_index[(g1, g2)], perm] = r

    return null


def cell_shuffle_perm_null_cluster_aware(
    feature_matrix: pd.DataFrame,
    *,
    pair_keys: Sequence[tuple[str, str]],
    cluster_labels: Optional[pd.Series],
    n_perms: int,
    rng: np.random.Generator,
    min_shared: int = 30,
    corr_method: str = "spearman",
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
    n_cells, n_feat = arr.shape
    feat_index = {c: i for i, c in enumerate(feature_matrix.columns)}

    n_pairs = len(pair_keys)
    null = np.full((n_pairs, n_perms), np.nan, dtype=np.float64)

    if corr_method == "spearman":
        corr_fn = spearmanr
    elif corr_method == "pearson":
        from scipy.stats import pearsonr
        corr_fn = lambda a, b: pearsonr(a, b)
    else:
        raise ValueError(
            f"cell_shuffle_perm_null_cluster_aware: unknown corr_method={corr_method!r}."
        )

    for perm in range(n_perms):
        # Shuffle each feature independently within each cluster — that
        # is the canonical SCASL / SPLISOSM-style cluster-aware null.
        shuf = arr.copy()
        for cid in cluster_ids:
            rows = cluster_rows[cid]
            if rows.size < 2:
                continue
            for j in range(n_feat):
                shuf[rows, j] = arr[rng.permutation(rows), j]

        for pi, (f1, f2) in enumerate(pair_keys):
            i = feat_index.get(f1)
            j = feat_index.get(f2)
            if i is None or j is None:
                continue
            v1 = shuf[:, i]
            v2 = shuf[:, j]
            mask = ~np.isnan(v1) & ~np.isnan(v2)
            if int(mask.sum()) < min_shared:
                continue
            r, _ = corr_fn(v1[mask], v2[mask])
            if not np.isnan(r):
                null[pi, perm] = float(r)
    return null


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
    a thin wrapper around :func:`sclr._stats._dm.rho_only`.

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
