"""Unit tests for the private ``sclr._stats`` kernels.

These exercise the math directly without going through any public
tool. A failure here usually means a public tool will misbehave; the
suite is the foundation layer for every higher-level statistical
test in scLR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from sclr._stats._association import (
    fisher_z_combine,
    pairwise_spearman_nan_aware,
)
from sclr._stats._models import (
    bb_lrt_pooled_vs_split,
    bb_neg_loglik,
    dirichlet_multinomial_loglik,
    dm_lrt_overdispersion,
    dm_lrt_pooled_vs_split,
    fit_bb_nll,
    fit_dm,
    multinomial_loglik,
    rho_only,
)
from sclr._stats._network import classify_edges_between_conditions
from sclr._stats._testing import (
    _within_stratum_permutations,
    apply_bh_per_pair,
    label_permutation_delta,
    perm_z_p,
    stratified_permutation_p,
)
from sclr._stats._usage import gene_passes_coordination_filter


class TestFDR:
    def test_apply_bh_per_pair(self):
        df = pd.DataFrame({
            "group_a": ["A", "A", "B", "B"],
            "group_b": ["B", "B", "C", "C"],
            "p_value": [0.01, 0.5, 0.1, 0.8],
        })
        out = apply_bh_per_pair(df, p_col="p_value", pair_cols=("group_a", "group_b"))
        np.testing.assert_allclose(out["p_adj"], [0.02, 0.5, 0.2, 0.8], rtol=0, atol=1e-12)


def _dm_counts(rng, pi, rho, depth, n_cells):
    pi = np.asarray(pi, dtype=float)
    return np.array([rng.multinomial(depth, q) for q in rng.dirichlet(pi * (1 - rho) / rho, size=n_cells)], dtype=float)


def _grid_max_loglik(counts):
    """Largest K = 2 DM log-likelihood over a (π, ρ) grid, the Multinomial (ρ = 0) included."""
    best = multinomial_loglik(counts, counts.sum(axis=0) / counts.sum())
    for rho in np.logspace(-5, -0.3, 60):
        for q in np.linspace(0.005, 0.995, 199):
            best = max(best, dirichlet_multinomial_loglik(counts, np.array([q, 1 - q]) * (1 - rho) / rho))
    return best


class TestDM:
    def test_fit_on_pure_multinomial(self):
        rng = np.random.default_rng(0)
        p = np.array([0.5, 0.3, 0.2])
        fit = fit_dm(rng.multinomial(20, p, size=200).astype(float))
        assert fit.converged
        assert fit.rho < 0.05
        np.testing.assert_allclose(fit.pi, p, atol=0.03)

    def test_fit_on_dm(self):
        rng = np.random.default_rng(0)
        fit = fit_dm(_dm_counts(rng, [0.5, 0.3, 0.2], 1 / 11, 20, 200))
        assert fit.converged
        assert 0.05 < fit.rho < 0.15
        np.testing.assert_allclose(fit.pi, [0.5, 0.3, 0.2], atol=0.05)

    def test_fit_boundary_is_the_multinomial(self):
        counts = np.tile([2.0, 1.0, 1.0], (50, 1))
        fit = fit_dm(counts)
        p_hat = counts.sum(axis=0) / counts.sum()
        assert fit.rho == 0.0
        assert fit.converged
        np.testing.assert_array_equal(fit.pi, p_hat)
        assert fit.loglik == multinomial_loglik(counts, p_hat)

    def test_fit_ignores_an_unexpressed_column(self):
        rng = np.random.default_rng(1)
        counts = _dm_counts(rng, [0.6, 0.4], 0.2, 8, 300)
        with_zero = fit_dm(np.column_stack([counts[:, 0], np.zeros(len(counts)), counts[:, 1]]))
        assert with_zero.pi[1] == 0.0
        assert with_zero.loglik == pytest.approx(fit_dm(counts).loglik, abs=1e-9)

    def test_fit_reaches_the_maximum_on_near_multinomial_data(self):
        rng = np.random.default_rng(0)
        counts = _dm_counts(rng, [0.7, 0.3], 0.01, 4, 2000)
        fit = fit_dm(counts)
        grid = _grid_max_loglik(counts)
        assert fit.converged
        assert grid - 1e-9 <= fit.loglik < grid + 0.05

    def test_fit_recovers_rho(self):
        rng = np.random.default_rng(0)
        counts = _dm_counts(rng, [0.6, 0.3, 0.1], 0.2, 6, 500)
        fit = fit_dm(counts)
        assert fit.converged
        assert abs(fit.rho - 0.2) < 0.03
        assert rho_only(counts, min_cells=10) == pytest.approx(fit.rho)

    def test_fit_needs_a_count(self):
        with pytest.raises(ValueError, match="at least one count"):
            fit_dm(np.zeros((5, 3)))

    def test_lrt_rejects_dm_against_multi(self):
        rng = np.random.default_rng(0)
        res = dm_lrt_overdispersion(_dm_counts(rng, [0.5, 0.3, 0.2], 1 / 11, 20, 150), min_cells=20)
        assert res is not None
        assert res["p_value"] < 1e-10

    def test_lrt_null_is_half_chi2_mixture(self):
        rng = np.random.default_rng(0)
        res = [
            dm_lrt_overdispersion(rng.multinomial(4, [0.6, 0.3, 0.1], size=60).astype(float), min_cells=20)
            for _ in range(400)
        ]
        p = np.array([r["p_value"] for r in res])
        assert 0.45 < np.mean(p == 1.0) < 0.75
        assert 0.01 < np.mean(p < 0.05) < 0.09
        r = next(r for r in res if r["statistic"] > 0)
        assert r["p_value"] == pytest.approx(0.5 * chi2.sf(r["statistic"], 1))

    def test_pooled_vs_split_distinguishes_compositions(self):
        rng = np.random.default_rng(0)
        ca = rng.multinomial(20, [0.5, 0.3, 0.2], size=100).astype(float)
        cb = rng.multinomial(20, [0.5, 0.3, 0.2], size=100).astype(float)
        cc = rng.multinomial(20, [0.1, 0.3, 0.6], size=100).astype(float)
        res_same = dm_lrt_pooled_vs_split(ca, cb)
        res_diff = dm_lrt_pooled_vs_split(ca, cc)
        assert res_same["p_value"] > 0.1
        assert res_diff["p_value"] < 1e-20
        np.testing.assert_allclose(res_diff["pi_b"], [0.1, 0.3, 0.6], atol=0.03)

    def test_pooled_vs_split_near_multinomial_matches_the_grid(self):
        rng = np.random.default_rng(2)
        ca, cb = _dm_counts(rng, [0.7, 0.3], 0.01, 4, 1500), _dm_counts(rng, [0.62, 0.38], 0.01, 4, 1500)
        res = dm_lrt_pooled_vs_split(ca, cb)
        lr_grid = 2 * (_grid_max_loglik(ca) + _grid_max_loglik(cb) - _grid_max_loglik(np.vstack([ca, cb])))
        assert res["statistic"] == pytest.approx(lr_grid, abs=0.1)

    def test_rho_only_returns_none_on_small_input(self):
        assert rho_only(np.zeros((2, 3)), min_cells=10) is None


class TestBetaBinomial:
    def test_pooled_vs_split_distinguishes(self):
        rng = np.random.default_rng(0)
        n_a = np.full(100, 20.0)
        n_b = np.full(100, 20.0)
        k_a = rng.binomial(20, 0.3, 100).astype(float)
        k_b = rng.binomial(20, 0.6, 100).astype(float)
        stat = bb_lrt_pooled_vs_split(k_a, n_a, k_b, n_b)
        assert stat is not None
        assert stat > 10

    def test_fit_converges_when_the_moment_start_stalls(self):
        # Nine cells of one or two reads: Nelder-Mead from the moment start does not converge here.
        k = np.array([1, 1, 0, 0, 0, 1, 0, 1, 0], dtype=float)
        n = np.array([2, 2, 1, 1, 1, 1, 1, 1, 1], dtype=float)
        nll = fit_bb_nll(k, n)
        mu, rho = np.meshgrid(np.linspace(0.02, 0.98, 97), np.logspace(-4, -0.05, 80))
        grid = [
            bb_neg_loglik([np.log(m / (1 - m)), np.log(r / (1 - r))], k, n)
            for m, r in zip(mu.ravel(), rho.ravel(), strict=False)
        ]
        assert np.isfinite(nll)
        assert nll <= min(grid) + 1e-3

    @pytest.mark.parametrize("mu", [5e-4, 0.3, 0.9995])
    def test_tiny_rho_tends_to_the_binomial(self, mu):
        from scipy.stats import binom

        rng = np.random.default_rng(0)
        n = rng.integers(200, 1200, size=400).astype(float)
        k = rng.binomial(n.astype(int), mu).astype(float)
        nll_binomial = -binom.logpmf(k, n, mu).sum()
        for logit_rho in (-30.0, -40.0):
            nll = bb_neg_loglik([np.log(mu / (1 - mu)), logit_rho], k, n)
            assert abs(nll - nll_binomial) < 0.05

    def test_pooled_vs_split_none_on_thin_input(self):
        # 1 cell each side ⇒ skipped
        assert bb_lrt_pooled_vs_split(
            np.array([1.0]), np.array([2.0]),
            np.array([1.0]), np.array([2.0]),
        ) is None


class TestCorrelation:
    def test_pairwise_nan_aware(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "g1": rng.normal(size=80),
            "g2": rng.normal(size=80),
        })
        df.iloc[5:25, 0] = np.nan
        out = pairwise_spearman_nan_aware(df, ["g1", "g2"], min_shared=30)
        assert out.shape[0] == 1
        assert out.iloc[0]["n_shared_cells"] == 60

    def test_pairwise_min_shared_drops(self):
        df = pd.DataFrame({"g1": [1.0, 2, np.nan], "g2": [3, 4, 5.0]})
        out = pairwise_spearman_nan_aware(df, ["g1", "g2"], min_shared=10)
        assert out.empty

    def test_fisher_z_combine(self):
        r, p, n = fisher_z_combine([0.3, 0.4], [100, 100], min_n=20)
        assert 0.3 < r < 0.4
        assert n == 2
        assert p < 0.001

    def test_fisher_z_combine_no_input(self):
        _r, _p, n = fisher_z_combine([], [], min_n=20)
        assert n == 0


class TestPermutation:
    def test_zero_extreme_draws(self):
        # Observed = +5, null is ~N(0, 1), n_perms=200 → k=0, p = 1/201
        rng = np.random.default_rng(0)
        _z, p, k, nv = perm_z_p(5.0, rng.normal(0, 1, 200))
        assert k[0] == 0
        assert nv[0] == 200
        assert p[0] == pytest.approx(1 / 201)

    def test_small_null_is_nan(self):
        # Fewer than 10 valid null draws ⇒ NaN
        z, p, k, nv = perm_z_p(1.0, np.array([0.1, 0.2, np.nan]))
        assert np.isnan(z[0])
        assert np.isnan(p[0])
        assert k[0] == 0
        assert nv[0] == 2

    def test_label_permutation_paired_seed(self):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        ca = np.ones((20, 3))
        cb = np.ones((20, 3)) * 2
        def fn(c):
            return float(c.sum())

        out1 = label_permutation_delta(ca, cb, fn, n_perms=10, rng=rng1)
        out2 = label_permutation_delta(ca, cb, fn, n_perms=10, rng=rng2)
        assert np.allclose(out1, out2)


class TestStratifiedPermutation:
    codes = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    labels = np.array([1, 1, 0, 0, 0, 1, 0, 0], dtype=bool)

    @staticmethod
    def _labels_of(draws, cells):
        """Statistic of item i: the label of cell ``cells[i]`` (items × draws)."""
        return draws[:, cells].T.astype(float)

    def _p(self, cells, t_obs, **kw):
        return stratified_permutation_p(
            self._labels_of, np.array(cells), t_obs, self.codes, self.labels, rng=np.random.default_rng(1), **kw,
        )

    def test_draws_are_uniform_within_each_stratum(self):
        draws = _within_stratum_permutations(self.codes, self.labels, 4000, np.random.default_rng(0))
        assert (draws[:, :5].sum(axis=1) == 2).all()
        assert (draws[:, 5:].sum(axis=1) == 1).all()
        for cols, n_arrangements in ((slice(0, 5), 10), (slice(5, 8), 3)):
            _, counts = np.unique(draws[:, cols], axis=0, return_counts=True)
            assert len(counts) == n_arrangements
            assert np.abs(counts / 4000 - 1 / n_arrangements).max() < 0.03

    def test_p_is_the_exceedance_share(self):
        # A cell's label is True in 2 of 5 draws in the first stratum and 1 of 3 in the second.
        np.testing.assert_allclose(self._p([0, 5], [1.0, 1.0], n_perms=4000), [2 / 5, 1 / 3], atol=0.03)

    def test_p_bounds(self):
        assert self._p([0, 0], [0.0, 2.0], n_perms=99).tolist() == [1.0, 0.01]
        assert self._p([0, 5], [1.0, 1.0], n_perms=0).tolist() == [1.0, 1.0]

    def test_p_is_independent_of_n_jobs(self):
        serial, parallel = (self._p([0, 5], [1.0, 1.0], n_perms=600, n_jobs=n_jobs) for n_jobs in (1, 2))
        np.testing.assert_array_equal(serial, parallel)


class TestNetwork:
    def test_classify_edges_5_classes(self):
        a = pd.DataFrame({
            "feature1": ["A", "A", "B", "C", "D"],
            "feature2": ["B", "C", "C", "D", "E"],
            "r_obs": [0.5, -0.3, 0.4, 0.0, 0.1],
            "z_score": [4.5, -3.5, 2.0, 0.5, 1.0],
            "p_value_perm": [0.001, 0.002, 0.05, 0.5, 0.3],
            "significant": [True, True, False, False, False],
        })
        b = a.copy()
        b["r_obs"] = [0.5, 0.3, 0.4, 0.1, 0.1]
        b["significant"] = [True, True, False, True, False]
        ec = classify_edges_between_conditions(a, b)
        counts = ec["classification"].value_counts().to_dict()
        # AB: sig both, same sign → conserved
        # AC: sig both, opposite sign → rewired
        # BC: ns both → ns_in_both
        # CD: gained in B (sig only in B)
        # DE: ns both
        assert counts.get("conserved", 0) == 1
        assert counts.get("rewired", 0) == 1
        assert counts.get("gained", 0) == 1
        assert len(ec) == 5


class TestCoverageGate:
    def test_filters_low_multi_isoform(self):
        import scipy.sparse as sp
        from anndata import AnnData
        rng = np.random.default_rng(0)
        # 60 cells × 6 transcripts split between two genes
        X = sp.csr_matrix(
            (rng.poisson(2, size=(60, 6))).astype(np.int64)
        )
        var = pd.DataFrame(
            {"gene_id": ["G1"] * 3 + ["G2"] * 3},
            index=[f"t{i}" for i in range(6)],
        )
        obs = pd.DataFrame(index=[f"c{i}" for i in range(60)])
        tx = AnnData(X=X, obs=obs, var=var)
        gene_groups = {
            "G1": np.array([0, 1, 2]),
            "G2": np.array([3, 4, 5]),
        }
        kept, stats = gene_passes_coordination_filter(
            tx, counts_layer=None, gene_groups=gene_groups,
            min_cells_expressed=10, min_cells_multi_isoform=5,
            min_cells_per_isoform=5, min_isoforms_with_enough_cells=2,
        )
        # With poisson(2) on 60 cells, both genes should pass.
        assert set(kept) == {"G1", "G2"}
        assert stats.shape[0] == 2
