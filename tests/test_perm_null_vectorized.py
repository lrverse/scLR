"""Correctness of the vectorized permutation nulls.

The Multinomial null samples the dominant component's exact Binomial
marginal (one vectorized call per (gene, cluster)) instead of a
K-dimensional multinomial per cell, and both nulls run in fixed-size
seeded chunks so the result is independent of ``n_jobs``. These tests
pin (a) statistical equivalence to a per-cell multinomial reference,
(b) bitwise ``n_jobs`` invariance and seed reproducibility, and (c) the
fixed-pattern correlation cache against the public kernel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sclr._stats._association import (
    _FixedPatternCorr,
    corr_matrix_nan_aware,
)
from sclr._stats._testing import (
    cell_shuffle_perm_null_cluster_aware,
    multinomial_perm_null_cluster_aware,
)


def _toy_counts(rng, n_cells=180, k_per_gene=(3, 4), base=40):
    """Two-gene transcript count matrix + groups/dominant maps."""
    blocks, gene_groups, dominant_idx = [], {}, {}
    col = 0
    for gi, K in enumerate(k_per_gene):
        p = rng.dirichlet(np.ones(K) * 2.0)
        totals = rng.poisson(base, size=n_cells)
        counts = np.vstack([
            rng.multinomial(int(t), p) if t > 0 else np.zeros(K, dtype=int)
            for t in totals
        ])
        blocks.append(counts)
        g = f"G{gi}"
        gene_groups[g] = np.arange(col, col + K)
        dominant_idx[g] = int(np.argmax(counts.sum(axis=0)))
        col += K
    X = np.hstack(blocks).astype(np.float64)
    return X, gene_groups, dominant_idx


def _reference_null_per_cell_multinomial(
    X, gene_groups, dominant_idx, candidates, pair_keys, cluster_labels,
    n_perms, rng, min_count=3, min_cells_per_cluster=5, min_shared=30,
):
    """Compute the per-cell K-dimensional multinomial null, the oracle for the vectorized kernel.

    Statistical equivalence to the production null is asserted against it.
    """
    n_cells = X.shape[0]
    if cluster_labels is not None:
        clusters = sorted(cluster_labels.dropna().unique(), key=str)
        cell_cluster = np.asarray(cluster_labels.values, dtype=str)
    else:
        clusters, cell_cluster = None, None
    gene_data = {}
    for g in candidates:
        idx = gene_groups[g]
        c = np.asarray(X[:, idx], dtype=np.float64)
        t = c.sum(axis=1).astype(int)
        valid = t >= min_count
        p_global = np.clip(c.sum(axis=0), 1e-10, None)
        p_global /= p_global.sum()
        d = {"totals": t, "p_global": p_global,
             "dom": int(dominant_idx[g]), "valid": valid}
        if clusters is not None:
            per_cluster = {}
            for cl in clusters:
                mask = (cell_cluster == str(cl)) & valid
                if int(mask.sum()) >= min_cells_per_cluster:
                    p_cl = np.clip(c[mask].sum(axis=0), 1e-10, None)
                    per_cluster[str(cl)] = p_cl / p_cl.sum()
                else:
                    per_cluster[str(cl)] = p_global
            d["p_cluster"] = per_cluster
        gene_data[g] = d

    cand_pos = {g: i for i, g in enumerate(candidates)}
    pr = np.array([cand_pos[a] for a, _ in pair_keys])
    pc = np.array([cand_pos[b] for _, b in pair_keys])
    frac_mat = np.empty((n_cells, len(candidates)), order="F")
    null = np.full((len(pair_keys), n_perms), np.nan)
    for perm in range(n_perms):
        for gi, g in enumerate(candidates):
            d = gene_data[g]
            frac = frac_mat[:, gi]
            frac.fill(np.nan)
            vm = d["valid"]
            vt = d["totals"][vm]
            if len(vt) == 0:
                continue
            if clusters is not None:
                vcl = cell_cluster[vm]
                draws = np.stack([
                    rng.multinomial(int(t), d["p_cluster"].get(c_, d["p_global"]))
                    for t, c_ in zip(vt, vcl, strict=False)
                ])
            else:
                draws = np.stack(
                    [rng.multinomial(int(t), d["p_global"]) for t in vt])
            frac[vm] = draws[:, d["dom"]] / vt
        r_mat, _ = corr_matrix_nan_aware(frac_mat, min_shared=min_shared)
        null[:, perm] = r_mat[pr, pc]
    return null


class TestMultinomialNullVectorized:
    def _setup(self, seed=0):
        rng = np.random.default_rng(seed)
        X, gg, dom = _toy_counts(rng)
        clusters = pd.Series(
            np.repeat(["a", "b", "c"], X.shape[0] // 3),
            index=[f"c{i}" for i in range(X.shape[0])],
        )
        kwargs = {
            "gene_groups": gg, "dominant_idx": dom, "candidates": ["G0", "G1"],
            "pair_keys": [("G0", "G1")], "cluster_labels": clusters,
            "min_shared": 30,
        }
        return X, kwargs

    def test_statistically_matches_per_cell_multinomial_reference(self):
        X, kwargs = self._setup()
        n_perms = 300
        new = multinomial_perm_null_cluster_aware(
            X, n_perms=n_perms, rng=np.random.default_rng(1), **kwargs)
        ref = _reference_null_per_cell_multinomial(
            X, kwargs["gene_groups"], kwargs["dominant_idx"],
            kwargs["candidates"], kwargs["pair_keys"],
            kwargs["cluster_labels"], n_perms, np.random.default_rng(2))
        assert new.shape == ref.shape == (1, n_perms)
        # Same null law: means and spreads agree within Monte-Carlo error.
        se = np.sqrt(np.nanvar(ref) / n_perms + np.nanvar(new) / n_perms)
        assert abs(np.nanmean(new) - np.nanmean(ref)) < 5 * se
        assert np.nanstd(new) == pytest.approx(np.nanstd(ref), rel=0.25)

    def test_n_jobs_invariance_and_reproducibility(self):
        X, kwargs = self._setup()
        a = multinomial_perm_null_cluster_aware(
            X, n_perms=300, rng=np.random.default_rng(7), n_jobs=1, **kwargs)
        b = multinomial_perm_null_cluster_aware(
            X, n_perms=300, rng=np.random.default_rng(7), n_jobs=2, **kwargs)
        c = multinomial_perm_null_cluster_aware(
            X, n_perms=300, rng=np.random.default_rng(7), n_jobs=1, **kwargs)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)

    def test_no_cluster_labels_path(self):
        X, kwargs = self._setup()
        kwargs["cluster_labels"] = None
        out = multinomial_perm_null_cluster_aware(
            X, n_perms=64, rng=np.random.default_rng(3), **kwargs)
        assert out.shape == (1, 64)
        assert np.isfinite(out).all()
        assert (np.abs(out[np.isfinite(out)]) <= 1).all()


class TestFixedPatternCorr:
    @pytest.mark.parametrize("method", ["spearman", "pearson"])
    def test_matches_public_kernel_bitwise(self, method):
        rng = np.random.default_rng(11)
        arr = rng.normal(size=(200, 8))
        # distinct per-column NaN patterns, incl. one all-NaN column
        for j in range(7):
            arr[rng.choice(200, size=20 + 10 * j, replace=False), j] = np.nan
        arr[:, 7] = np.nan
        cache = _FixedPatternCorr(
            np.isfinite(arr), min_shared=30, method=method)
        r_ref, ns_ref = corr_matrix_nan_aware(
            arr, min_shared=30, method=method)
        np.testing.assert_array_equal(cache.corr(arr), r_ref)
        np.testing.assert_array_equal(cache.ns_mat, ns_ref)
        # replay on NEW values with the SAME pattern stays exact
        arr2 = np.where(np.isfinite(arr), rng.normal(size=arr.shape), np.nan)
        r_ref2, _ = corr_matrix_nan_aware(arr2, min_shared=30, method=method)
        np.testing.assert_array_equal(cache.corr(arr2), r_ref2)


class TestCellShuffleNullVectorized:
    def _matrix(self, seed=5, n=180, k=6):
        rng = np.random.default_rng(seed)
        arr = rng.normal(size=(n, k))
        arr[rng.random(size=arr.shape) < 0.1] = np.nan
        cells = [f"c{i}" for i in range(n)]
        fm = pd.DataFrame(arr, index=cells,
                          columns=[f"F{j}" for j in range(k)])
        clusters = pd.Series(np.repeat(["x", "y"], n // 2), index=cells)
        return fm, clusters

    def test_n_jobs_invariance_and_reproducibility(self):
        fm, cl = self._matrix()
        pairs = [("F0", "F1"), ("F2", "F5")]
        a = cell_shuffle_perm_null_cluster_aware(
            fm, pair_keys=pairs, cluster_labels=cl, n_perms=300,
            rng=np.random.default_rng(9), n_jobs=1)
        b = cell_shuffle_perm_null_cluster_aware(
            fm, pair_keys=pairs, cluster_labels=cl, n_perms=300,
            rng=np.random.default_rng(9), n_jobs=2)
        np.testing.assert_array_equal(a, b)
        assert a.shape == (2, 300)

    def test_null_centered_and_bounded(self):
        fm, cl = self._matrix()
        out = cell_shuffle_perm_null_cluster_aware(
            fm, pair_keys=[("F0", "F1")], cluster_labels=cl, n_perms=300,
            rng=np.random.default_rng(4))
        vals = out[np.isfinite(out)]
        assert (np.abs(vals) <= 1).all()
        # shuffling destroys association: null mean ~ 0
        assert abs(vals.mean()) < 0.05

    def test_unknown_feature_pair_stays_nan(self):
        fm, cl = self._matrix()
        out = cell_shuffle_perm_null_cluster_aware(
            fm, pair_keys=[("F0", "NOT_A_FEATURE")], cluster_labels=cl,
            n_perms=16, rng=np.random.default_rng(0))
        assert np.isnan(out).all()
