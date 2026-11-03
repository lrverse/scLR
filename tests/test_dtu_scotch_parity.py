"""Parity tests for ``tl.dtu(method='dirichlet_multinomial')`` against SCOTCH's ``LRT_test``.

The oracle is ``WGLab/SCOTCH/R/DTU.R``, ported inline.

Two divergences are kept on purpose. SCOTCH evaluates its per-transcript
``[iso_i, sum(others)]`` LRT against the whole matrix's df, scLR uses the
collapsed model's 2 df; the oracle keeps SCOTCH's df, so ``p_transcript``
is not asserted equal and :class:`TestPerTranscriptDf` pins scLR's side.
And SCOTCH's ``perform_mle`` runs ``optim`` L-BFGS-B on α from α = 1 with
finite-difference gradients and never reads its convergence code, so on
near-Multinomial data it can stop short of the maximum; scLR fits every DM
to its maximum likelihood (``fit_dm``). The statistics are asserted equal
where SCOTCH's optimizer converges (:class:`TestGeneLevelStatistic`), and
scLR's likelihood is never below it (:class:`TestExactMaximum`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import chi2

from sclr import LongData, tl
from sclr.tl.dtu import _dtu_dirichlet_multinomial

# ===========================================================================
# Oracle: Python port of SCOTCH/R/DTU.R::LRT_test
# ===========================================================================


def _dirmnom_loglik(X: np.ndarray, alpha: np.ndarray) -> float:
    """Dirichlet-multinomial log-likelihood (extraDistr::ddirmnom)."""
    X = np.asarray(X, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    n_c = X.sum(axis=1)
    alpha_sum = alpha.sum()
    mc = gammaln(n_c + 1).sum() - gammaln(X + 1).sum()
    return (
        mc
        + X.shape[0] * gammaln(alpha_sum)
        - gammaln(n_c + alpha_sum).sum()
        + gammaln(X + alpha).sum()
        - X.shape[0] * gammaln(alpha).sum()
    )


def _oracle_perform_mle(X: np.ndarray) -> dict | None:
    """SCOTCH ``perform_mle``: L-BFGS-B with two starting points."""
    X = np.asarray(X, dtype=np.float64)
    K = X.shape[1]
    if X.sum() == 0 or K == 0:
        return None

    def neg_ll(alpha):
        if (alpha <= 0).any():
            return np.inf
        return -_dirmnom_loglik(X, alpha)

    for start in (np.ones(K), X.sum(axis=0) / X.sum()):
        out = minimize(
            neg_ll, x0=start, method="L-BFGS-B",
            bounds=[(1e-4, None)] * K,
            options={"maxiter": 200, "ftol": 1e-10},
        )
        if out.success and np.isfinite(out.fun):
            return {"par": out.x, "value": float(out.fun)}
    return None


def _oracle_LRT_test(
    X1: np.ndarray,
    X2: np.ndarray,
    *,
    rare_isoform_threshold: float = 0.05,
    min_reads_per_group: int = 20,
) -> dict | None:
    """Port of SCOTCH ``LRT_test`` (no novel grouping, no bootstrap)."""
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    s1, s2 = X1.sum(), X2.sum()
    if s1 == 0 or s2 == 0:
        return None
    keep = ((X1.sum(axis=0) / s1) >= rare_isoform_threshold) | (
        (X2.sum(axis=0) / s2) >= rare_isoform_threshold
    )
    if not keep.any():
        return None
    if (~keep).any():
        X1 = np.hstack([X1[:, keep], X1[:, ~keep].sum(axis=1, keepdims=True)])
        X2 = np.hstack([X2[:, keep], X2[:, ~keep].sum(axis=1, keepdims=True)])
    else:
        X1, X2 = X1[:, keep], X2[:, keep]
    K_post = X1.shape[1]
    X1 = X1[X1.sum(axis=1) > 0]
    X2 = X2[X2.sum(axis=1) > 0]
    if X1.sum() < min_reads_per_group or X2.sum() < min_reads_per_group:
        return None

    H0 = _oracle_perform_mle(np.vstack([X1, X2]))
    H1 = _oracle_perform_mle(X1)
    H2 = _oracle_perform_mle(X2)
    if H0 is None or H1 is None or H2 is None:
        return None
    stat = 2 * (H0["value"] - H1["value"] - H2["value"])
    return {
        "p_DTU_gene": float(chi2.sf(stat, df=K_post)),
        "statistic_gene": float(stat),
        "K_post": K_post,
    }


def _simulate_dm_counts(n_cells, K, alpha, mean_reads, seed) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pi = rng.dirichlet(alpha, size=n_cells)
    n_reads = rng.poisson(mean_reads, size=n_cells)
    counts = np.zeros((n_cells, K), dtype=np.int64)
    for c in np.flatnonzero(n_reads > 0):
        counts[c] = rng.multinomial(n_reads[c], pi[c])
    return counts.astype(np.float64)


def _stack(counts_a, counts_b):
    mask_a = np.r_[np.ones(len(counts_a), bool), np.zeros(len(counts_b), bool)]
    return np.vstack([counts_a, counts_b]), mask_a, ~mask_a


class TestPreprocessingParity:
    @pytest.mark.parametrize("seed", range(5))
    def test_rare_pool_matches_oracle(self, seed):
        rng = np.random.default_rng(seed)
        K = int(rng.integers(4, 9))
        alpha = rng.uniform(0.5, 5.0, size=K)
        alpha[-1] = 0.01
        counts_a = _simulate_dm_counts(120, K, alpha, 15, seed)
        counts_b = _simulate_dm_counts(120, K, alpha * rng.uniform(0.6, 1.4, size=K), 15, seed + 100)
        oracle = _oracle_LRT_test(counts_a, counts_b)
        res = _dtu_dirichlet_multinomial(*_stack(counts_a, counts_b))
        assert oracle is not None, f"SCOTCH reference fit failed for seed={seed}"
        assert res is not None, f"scLR fit failed for seed={seed}"
        assert res["n_active_isoforms"] == oracle["K_post"] - 1


class TestGeneLevelStatistic:
    @pytest.mark.parametrize("seed", range(8))
    def test_statistic_close_to_oracle(self, seed):
        rng = np.random.default_rng(seed)
        K = 5
        alpha_a = rng.uniform(0.5, 3.0, size=K)
        alpha_b = alpha_a * rng.uniform(0.4, 2.5, size=K)
        counts_a = _simulate_dm_counts(150, K, alpha_a, 20, seed)
        counts_b = _simulate_dm_counts(150, K, alpha_b, 20, seed + 999)
        oracle = _oracle_LRT_test(counts_a, counts_b)
        res = _dtu_dirichlet_multinomial(*_stack(counts_a, counts_b))
        assert oracle is not None, f"SCOTCH reference fit failed for seed={seed}"
        assert res is not None, f"scLR fit failed for seed={seed}"
        assert abs(res["statistic"] - oracle["statistic_gene"]) < 1e-3
        assert (res["p_value"] < 0.05) == (oracle["p_DTU_gene"] < 0.05)

    def test_under_20_reads_returns_none(self):
        rng = np.random.default_rng(0)
        counts_a = rng.poisson(0.05, size=(20, 5)).astype(float)
        counts_b = rng.poisson(0.05, size=(20, 5)).astype(float)
        assert _dtu_dirichlet_multinomial(*_stack(counts_a, counts_b)) is None


def _make_long_data_for_dtu(seed: int = 0) -> LongData:
    """Two genes × 4 transcripts; G1 shifts between groups, G2 does not."""
    n_per = 80
    cells = [f"a{i}" for i in range(n_per)] + [f"b{i}" for i in range(n_per)]
    K = 4
    g1_a = _simulate_dm_counts(n_per, K, np.array([2.0, 2.0, 0.3, 0.3]), 30, seed)
    g1_b = _simulate_dm_counts(n_per, K, np.array([0.5, 0.5, 2.0, 2.0]), 30, seed + 1)
    g2_a = _simulate_dm_counts(n_per, K, np.ones(K), 30, seed + 2)
    g2_b = _simulate_dm_counts(n_per, K, np.ones(K), 30, seed + 3)
    tx_counts = np.hstack([np.vstack([g1_a, g1_b]), np.vstack([g2_a, g2_b])]).astype(np.float32)
    obs = pd.DataFrame({"group": ["A"] * n_per + ["B"] * n_per}, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(tx_counts), obs=obs.copy(),
        var=pd.DataFrame(
            {"gene_id": ["G1"] * K + ["G2"] * K},
            index=[f"G1_T{i}" for i in range(K)] + [f"G2_T{i}" for i in range(K)],
        ),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.column_stack([
            tx_counts[:, :K].sum(axis=1), tx_counts[:, K:].sum(axis=1),
        ]).astype(np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=["G1", "G2"]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


class TestEndToEndDtu:
    def test_dtu_surfaces_scotch_columns(self):
        ld = _make_long_data_for_dtu(seed=7)
        tl.dtu(ld, groupby="group", method="dirichlet_multinomial")
        res = ld.mod["gene"].uns["dtu"]["tables"]["results"]
        assert (res.xs("G1", level="gene_id")["p_value"] < 0.05).any()
        assert not (res.xs("G2", level="gene_id")["p_value"] < 0.05).any()
        assert "p_transcript_min" in res.columns
        assert (res["n_active_isoforms"] <= 4).all()


class TestExactMaximum:
    @pytest.mark.parametrize("seed", range(6))
    def test_loglik_never_below_scotchs_optimizer(self, seed):
        from sclr._stats._models import fit_dm

        rng = np.random.default_rng(seed)
        X = np.array([rng.multinomial(4, q) for q in rng.dirichlet([69.3, 19.8, 9.9], size=1200)], dtype=float)
        oracle = _oracle_perform_mle(X)
        multinomial_coef = gammaln(X.sum(axis=1) + 1).sum() - gammaln(X + 1).sum()
        assert fit_dm(X).loglik + multinomial_coef >= -oracle["value"] - 1e-6


class TestPerTranscriptDf:
    """The collapsed ``[iso_i, sum(others)]`` LRT has 2 free α under H₀ and 4 under H₁."""

    def test_collapsed_test_uses_two_degrees_of_freedom(self):
        from sclr._stats._models import dm_lrt_pooled_vs_split

        rng = np.random.default_rng(4)
        a = rng.multinomial(40, [0.7, 0.3], size=60)
        b = rng.multinomial(40, [0.3, 0.7], size=60)
        res = dm_lrt_pooled_vs_split(a, b)
        assert res["df"] == 2
        assert res["p_value"] == pytest.approx(float(chi2.sf(res["statistic"], df=2)), rel=0, abs=1e-15)

    def test_gene_p_uses_k_degrees_of_freedom(self):
        from sclr._stats._models import dm_lrt_pooled_vs_split

        rng = np.random.default_rng(5)
        K = 5
        a = rng.multinomial(60, [0.5, 0.2, 0.15, 0.1, 0.05], size=80)
        b = rng.multinomial(60, [0.2, 0.5, 0.15, 0.1, 0.05], size=80)
        res = dm_lrt_pooled_vs_split(a, b)
        assert res["df"] == K
        assert res["p_value"] == pytest.approx(float(chi2.sf(res["statistic"], df=K)), rel=0, abs=1e-15)
