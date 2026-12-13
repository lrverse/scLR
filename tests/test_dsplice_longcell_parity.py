"""Parity tests for ``tl.dsplice(method='beta_binomial')`` against Longcell's GLRT.

The reference is ``yuntianf/Longcell/R/GLRT_functions.R``. Longcell fits per-cell ``(inclusion, total)`` counts as beta-binomial per
group and pooled and compares them with a χ² LRT on 2 df. Three layers:
the log-likelihood at a fixed (α, β), the fitted negative log-likelihood,
and the full statistic / p-value.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import chi2

from sclr._stats._models import bb_neg_loglik, fit_bb_nll
from sclr.tl.dsplice import _dsplice_bb

# ===========================================================================
# Oracle: Longcell's `ll` and `mle_bb` ported
# ===========================================================================


def _oracle_ll(exon_count, n, alpha, beta):
    """Longcell ``ll``: -extraDistr::dbbinom summed over cells."""
    if alpha <= 0 or beta <= 0:
        return np.inf
    exon_count = np.asarray(exon_count, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    log_dbbinom = (
        gammaln(n + 1) - gammaln(exon_count + 1) - gammaln(n - exon_count + 1)
        + gammaln(alpha + exon_count) + gammaln(beta + n - exon_count)
        + gammaln(alpha + beta) - gammaln(alpha) - gammaln(beta)
        - gammaln(alpha + beta + n)
    )
    return -float(log_dbbinom.sum())


def _oracle_mle_bb(exon_count, gene_count):
    """Longcell ``mle_bb``: L-BFGS-B on (α, β) with a moment start and fallbacks."""
    exon_count = np.asarray(exon_count, dtype=np.float64)
    gene_count = np.asarray(gene_count, dtype=np.float64)
    keep = gene_count > 0
    psi = exon_count[keep] / gene_count[keep]
    m = float(psi.mean())
    v = float(psi.var(ddof=1)) if keep.sum() > 1 else 0.0
    if v > 0 and 0 < m < 1:
        alpha0 = m * (m * (1 - m) / v - 1)
        beta0 = alpha0 * (1 - m) / m
    else:
        alpha0, beta0 = 1.0, 1.0
    starts = [(alpha0, beta0)] if alpha0 > 0 and beta0 > 0 else []
    starts.extend([(0.5, 0.5), (2.0, 2.0), (1.0, 3.0), (3.0, 1.0)])

    best = None
    for a0, b0 in starts:
        res = minimize(
            lambda p: _oracle_ll(exon_count, gene_count, p[0], p[1]),
            x0=[a0, b0], method="L-BFGS-B",
            bounds=[(1e-6, None), (1e-6, None)],
            options={"maxiter": 200, "ftol": 1e-10},
        )
        if res.success and np.isfinite(res.fun) and (best is None or res.fun < best["fun"]):
            best = {"fun": float(res.fun), "x": res.x}
    return best


def _oracle_GLRT(exon_count1, gene_count1, exon_count2, gene_count2):
    """Longcell ``GLRT``: 2 · (nll_pooled − nll_1 − nll_2), χ² with 2 df."""
    H1_1 = _oracle_mle_bb(exon_count1, gene_count1)
    H1_2 = _oracle_mle_bb(exon_count2, gene_count2)
    H0 = _oracle_mle_bb(
        np.concatenate([exon_count1, exon_count2]),
        np.concatenate([gene_count1, gene_count2]),
    )
    if H1_1 is None or H1_2 is None or H0 is None:
        return None
    chi_stat = max(2 * (H0["fun"] - H1_1["fun"] - H1_2["fun"]), 0.0)
    return {"statistic": float(chi_stat), "p_value": float(chi2.sf(chi_stat, df=2))}


def _bb_sample(rng, a, b, n_cells, mean_n=20):
    n = rng.poisson(mean_n, size=n_cells).clip(min=1).astype(float)
    k = rng.binomial(n.astype(int), rng.beta(a, b, size=n_cells)).astype(float)
    return k, n


class TestBBLogLikelihoodParity:
    @pytest.mark.parametrize("seed", range(40))
    def test_ll_matches_oracle(self, seed):
        rng = np.random.default_rng(seed)
        k, n = _bb_sample(rng, rng.uniform(0.5, 5.0), rng.uniform(0.5, 5.0), int(rng.integers(20, 80)))
        a_eval = float(rng.uniform(0.5, 5.0))
        b_eval = float(rng.uniform(0.5, 5.0))
        # (α, β) → logit(μ), logit(ρ) with μ = α/(α+β), ρ = 1/(α+β+1)
        mu = a_eval / (a_eval + b_eval)
        rho = 1.0 / (a_eval + b_eval + 1.0)
        params = np.array([np.log(mu / (1.0 - mu)), np.log(rho / (1.0 - rho))])
        assert abs(bb_neg_loglik(params, k, n) - _oracle_ll(k, n, a_eval, b_eval)) < 1e-6


class TestMLEParity:
    @pytest.mark.parametrize("seed", range(5))
    def test_mle_log_likelihood_matches(self, seed):
        rng = np.random.default_rng(seed)
        k, n = _bb_sample(rng, rng.uniform(0.5, 5.0), rng.uniform(0.5, 5.0), int(rng.integers(40, 120)), 15)
        oracle = _oracle_mle_bb(k, n)
        assert oracle is not None, f"Longcell reference fit failed for seed={seed}"
        assert abs(fit_bb_nll(k, n) - oracle["fun"]) < 0.05


class TestGLRTParity:
    @pytest.mark.parametrize(
        ("seed", "n_cells"),
        [(0, 50), (1, 50), (2, 50), (3, 50), (0, 100), (1, 100)],
    )
    def test_statistic_close_to_oracle(self, seed, n_cells):
        rng = np.random.default_rng(seed)
        k_a, n_a = _bb_sample(rng, 2.0, 4.0, n_cells)   # mean ψ ≈ 0.33
        k_b, n_b = _bb_sample(rng, 4.0, 2.0, n_cells)   # mean ψ ≈ 0.67
        incl = np.concatenate([k_a, k_b])
        excl = np.concatenate([n_a - k_a, n_b - k_b])
        mask_a = np.r_[np.ones(n_cells, bool), np.zeros(n_cells, bool)]
        scLR = _dsplice_bb(np.full(2 * n_cells, np.nan), incl, excl, mask_a, ~mask_a)
        assert scLR is not None
        oracle = _oracle_GLRT(k_a, n_a, k_b, n_b)
        assert oracle is not None, f"Longcell reference fit failed for seed={seed}"
        assert abs(scLR["statistic"] - oracle["statistic"]) < 1.0
        assert (scLR["p_value"] < 0.05) == (oracle["p_value"] < 0.05)

    def test_df_2(self):
        """A statistic of 5 is not significant under df = 2 but would be under df = 1."""
        assert chi2.sf(5.0, df=2) > 0.05
        assert chi2.sf(5.0, df=1) < 0.05
        rng = np.random.default_rng(0)
        k, n = _bb_sample(rng, 2.0, 2.0, 80)
        psi_arr = np.full(160, np.nan)
        mask_a = np.r_[np.ones(80, bool), np.zeros(80, bool)]
        res = _dsplice_bb(psi_arr, np.concatenate([k, k]), np.concatenate([n - k, n - k]), mask_a, ~mask_a)
        assert res is not None
        assert res["p_value"] > 0.5

        k_b = rng.binomial(n.astype(int), rng.beta(6.0, 2.0, size=80)).astype(float)
        res_alt = _dsplice_bb(
            psi_arr, np.concatenate([k, k_b]), np.concatenate([n - k, n - k_b]), mask_a, ~mask_a,
        )
        assert res_alt is not None
        assert res_alt["statistic"] > 5.0
        assert res_alt["p_value"] == pytest.approx(
            float(chi2.sf(res_alt["statistic"], df=2)), rel=0, abs=1e-12
        )


@pytest.fixture
def ldata_se_event():
    """LongData with synthetic junction + SE event modalities and 2 clusters."""
    import pandas as pd
    import scipy.sparse as sp
    from anndata import AnnData

    from sclr import LongData, pp
    from tests._fixtures.builders import attach_synthetic_junctions, make_se_catalog

    cat = make_se_catalog(detect_events=True)
    rng = np.random.default_rng(7)
    n_cells = 30
    cells = [f"c_{i}" for i in range(n_cells)]
    obs = pd.DataFrame({"cluster": ["A"] * 15 + ["B"] * 15}, index=cells)
    X = np.zeros((n_cells, 2), dtype=np.float32)
    X[:15, 0], X[:15, 1] = rng.poisson(40, 15), rng.poisson(4, 15)
    X[15:, 0], X[15:, 1] = rng.poisson(4, 15), rng.poisson(40, 15)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=["G1"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=list(cat.transcripts.index)),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    attach_synthetic_junctions(ld)
    pp.compute_psi(ld, min_total=0)
    return ld


class TestDspliceAPI:
    @pytest.mark.parametrize("method", ["t_test", "wilcoxon", "beta_binomial"])
    def test_methods_write_results(self, ldata_se_event, method):
        from sclr import tl

        tl.dsplice(
            ldata_se_event, groupby="cluster", method=method,
            min_coverage=0, min_cells_per_group=3,
        )
        res = ldata_se_event.mod["event"].uns["dsplice"]["tables"]["results"]
        assert len(res) >= 1
        assert "statistic" in res.columns
        assert (res["p_value"] < 0.05).any()

    def test_event_types_filter_and_unmeasured_count(self, ldata_se_event):
        from sclr import tl

        tl.dsplice(
            ldata_se_event, groupby="cluster", event_types=["RI"],
            min_coverage=0, min_cells_per_group=3,
        )
        assert len(ldata_se_event.mod["event"].uns["dsplice"]["tables"]["results"]) == 0

        tl.dsplice(
            ldata_se_event, groupby="cluster", event_types=["SE"],
            min_coverage=0, min_cells_per_group=3,
        )
        assert ldata_se_event.mod["event"].uns["dsplice"]["summary"]["n_events_unmeasured"] == 0

    def test_no_event_modality_raises(self, gene_adata, tx_adata):
        from sclr import LongData, tl

        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="modality 'event' not present"):
            tl.dsplice(ld, groupby="cluster")
