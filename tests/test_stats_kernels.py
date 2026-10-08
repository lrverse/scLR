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

from sclr._stats._association import (
    fisher_z_combine,
    pairwise_spearman_nan_aware,
)
from sclr._stats._models import (
    bb_lrt_pooled_vs_split,
    bb_neg_loglik,
    dm_lrt_overdispersion,
    dm_lrt_pooled_vs_split,
    fit_bb_nll,
    fit_dm_minka,
    rho_only,
)
from sclr._stats._network import classify_edges_between_conditions
from sclr._stats._testing import apply_bh_per_pair, bh_fdr, label_permutation_delta, perm_z_p
from sclr._stats._usage import gene_passes_coordination_filter


class TestFDR:
    def test_bh_basic(self):
        out = bh_fdr(np.array([0.01, 0.02, 0.5, 0.001]))
        # BH monotone-non-decreasing in sorted order
        order = np.argsort([0.01, 0.02, 0.5, 0.001])
        sorted_out = out[order]
        assert np.all(np.diff(sorted_out) >= -1e-12)
        assert np.all(out <= 1.0)

    def test_bh_nan_passthrough(self):
        out = bh_fdr(np.array([0.01, np.nan, 0.2]))
        assert np.isnan(out[1])
        assert not np.isnan(out[0])

    def test_bh_mask_restricts(self):
        # Without mask, three tests get corrected together (BH n=3).
        # With a smaller mask, only the unmasked rows participate.
        out_all = bh_fdr(np.array([0.005, 0.04, 0.04]))
        # BH for n=3 sorted ascending [0.005, 0.04, 0.04]:
        #   ranks 1, 2, 3 → adj = 0.015, 0.06, 0.04 → cumulative_min from right = 0.015, 0.04, 0.04
        assert out_all[0] == pytest.approx(0.015, rel=1e-9)
        # Mask out the 0.005 row; remaining two tests are corrected at n=2.
        out_masked = bh_fdr(
            np.array([0.005, 0.04, 0.04]),
            mask=np.array([False, True, True]),
        )
        assert np.isnan(out_masked[0])
        # n=2: adj[0] = 0.04*2/1 = 0.08 (capped 0.08), adj[1] = 0.04*2/2 = 0.04 → cmin = 0.04, 0.04
        assert out_masked[1] == pytest.approx(0.04, rel=1e-9)
        assert out_masked[2] == pytest.approx(0.04, rel=1e-9)

    def test_apply_bh_per_pair(self):
        df = pd.DataFrame({
            "group_a": ["A", "A", "B", "B"],
            "group_b": ["B", "B", "C", "C"],
            "p_value": [0.01, 0.5, 0.01, 0.5],
        })
        out = apply_bh_per_pair(df, p_col="p_value", pair_cols=("group_a", "group_b"))
        # Each pair has 2 tests so BH = p * 2 / rank (rank 1 → p*2; rank 2 → p)
        # Each pair's BH should monotone
        for _, sub in out.groupby(["group_a", "group_b"]):
            assert sub["p_adj"].isna().sum() == 0


class TestDM:
    def test_fit_on_pure_multinomial(self):
        """On multinomial data the log-likelihood plateaus (converged=True) and ρ → 0.

        α itself grows without settling.
        """
        rng = np.random.default_rng(0)
        p = np.array([0.5, 0.3, 0.2])
        counts = np.array([rng.multinomial(20, p) for _ in range(200)], dtype=float)
        alpha, conv = fit_dm_minka(counts)
        assert conv
        rho = 1.0 / (1.0 + alpha.sum())
        assert rho < 0.05  # essentially Multinomial

    def test_fit_on_dm(self):
        rng = np.random.default_rng(0)
        alpha_true = np.array([5.0, 3.0, 2.0])  # rho ≈ 0.091
        counts = []
        for _ in range(200):
            p = rng.dirichlet(alpha_true)
            counts.append(rng.multinomial(20, p))
        counts = np.array(counts, dtype=float)
        alpha, conv = fit_dm_minka(counts)
        assert conv
        rho = 1.0 / (1.0 + alpha.sum())
        assert 0.05 < rho < 0.15

    def test_lrt_rejects_dm_against_multi(self):
        rng = np.random.default_rng(0)
        alpha_true = np.array([5.0, 3.0, 2.0])
        counts = np.array(
            [rng.multinomial(20, rng.dirichlet(alpha_true)) for _ in range(150)],
            dtype=float,
        )
        res = dm_lrt_overdispersion(counts, min_cells=20)
        assert res is not None
        assert res["p_value"] < 1e-10

    def test_lrt_does_not_reject_multinomial(self):
        rng = np.random.default_rng(0)
        counts = np.array(
            [rng.multinomial(20, [0.5, 0.3, 0.2]) for _ in range(150)],
            dtype=float,
        )
        res = dm_lrt_overdispersion(counts, min_cells=20)
        assert res["p_value"] > 0.5

    def test_pooled_vs_split_distinguishes_compositions(self):
        rng = np.random.default_rng(0)
        ca = np.array([rng.multinomial(20, [0.5, 0.3, 0.2]) for _ in range(100)], dtype=float)
        cb = np.array([rng.multinomial(20, [0.5, 0.3, 0.2]) for _ in range(100)], dtype=float)
        cc = np.array([rng.multinomial(20, [0.1, 0.3, 0.6]) for _ in range(100)], dtype=float)
        res_same = dm_lrt_pooled_vs_split(ca, cb)
        res_diff = dm_lrt_pooled_vs_split(ca, cc)
        assert res_same["p_value"] > 0.1
        assert res_diff["p_value"] < 1e-20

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
