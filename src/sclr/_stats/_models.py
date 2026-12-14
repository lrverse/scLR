"""Dirichlet-Multinomial and Beta-Binomial likelihoods, fitters and LRTs.

Multinomial-coefficient terms cancel in every LRT and are dropped from
both DM log-likelihoods; :func:`fit_bb_nll` keeps its binomial coefficient
(:func:`log_binom_coeff`) because callers expect the full Beta-Binomial NLL,
while delegating MLE optimization to the two-category Dirichlet-Multinomial
fitter :func:`fit_dm`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import chi2

__all__ = [
    "DMFit",
    "bb_lrt_pooled_vs_split",
    "bb_neg_loglik",
    "dirichlet_multinomial_loglik",
    "dm_lrt_overdispersion",
    "dm_lrt_pooled_vs_split",
    "fit_bb_nll",
    "fit_dm",
    "log_binom_coeff",
    "multinomial_loglik",
    "rho_only",
]

#: Maximum per-cell depth for the exact log1p Pochhammer survival-count kernel.
_MAX_EXACT_INT_DEPTH = 4096
_LOG_ALPHA_BOUNDS = (float(np.log(1e-8)), float(np.log(1e7)))


def multinomial_loglik(counts: np.ndarray, p: np.ndarray) -> float:
    """Multinomial log-likelihood, multinomial coefficient dropped.

    L(p | counts) = Σ_{c,k} counts[c,k] · log(p[k])
    """
    counts = np.asarray(counts, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    col_sums = counts.sum(axis=0) if counts.ndim > 1 else counts
    return float(np.dot(col_sums, np.log(np.clip(p, 1e-300, None))))


def _survival_counts(ints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(j, S(j))`` for ``j = 1 .. max-1`` where ``S(j) = #{x > j}``."""
    m = int(ints.max()) if ints.size else 0
    if m < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    cnt = np.bincount(ints, minlength=m + 1)
    surv = np.cumsum(cnt[::-1])[::-1][2:].astype(np.float64)
    return np.arange(1, m, dtype=np.float64), surv


def _is_small_integer_counts(counts: np.ndarray, max_n: float) -> bool:
    return max_n <= _MAX_EXACT_INT_DEPTH and bool(np.array_equal(counts, np.floor(counts)))


def dirichlet_multinomial_loglik(
    counts: np.ndarray, alpha: np.ndarray,
) -> float:
    """Dirichlet-Multinomial log-likelihood, multinomial coefficient dropped.

    Uses the exact ``log1p`` Pochhammer survival-count representation for
    integer counts (avoiding float64 ``gammaln`` cancellation at large ``α``)
    and paired nonzero ``gammaln`` differences for fractional / extreme-depth
    counts.
    """
    counts = np.asarray(counts, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    n = counts.sum(axis=1)
    pos = n > 0
    if not pos.any():
        return 0.0
    ca = counts[pos]
    n_pos = n[pos]
    a_sum = float(alpha.sum())
    if _is_small_integer_counts(ca, float(n_pos.max())):
        col_sums = ca.sum(axis=0)
        ll = float(np.dot(col_sums, np.log(np.clip(alpha / a_sum, 1e-300, None))))
        j_n, surv_n = _survival_counts(n_pos.astype(np.int64))
        if j_n.size:
            ll -= float(np.dot(surv_n, np.log1p(j_n / a_sum)))
        for k in range(ca.shape[1]):
            j_k, surv_k = _survival_counts(ca[:, k].astype(np.int64))
            if j_k.size:
                ll += float(np.dot(surv_k, np.log1p(j_k / alpha[k])))
        return ll

    ll = float(np.sum(gammaln(a_sum) - gammaln(n_pos + a_sum)))
    r_idx, c_idx = np.nonzero(ca)
    if r_idx.size:
        a_c = alpha[c_idx]
        ll += float(np.sum(gammaln(ca[r_idx, c_idx] + a_c) - gammaln(a_c)))
    return ll


def _positive_value_multiplicity(
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(values[:, None], multiplicity)`` over strictly positive counts, or ``None`` if dense."""
    n_cells, K = counts.shape
    r_idx, c_idx = np.nonzero(counts)
    if r_idx.size == 0:
        return None
    nz_vals = counts[r_idx, c_idx]
    uvals, inv = np.unique(nz_vals, return_inverse=True)
    if 2 * len(uvals) > n_cells:
        return None
    mult = np.zeros((len(uvals), K), dtype=np.float64)
    np.add.at(mult, (inv, c_idx), 1.0)
    return uvals[:, None], mult


class DMFit(NamedTuple):
    """Maximum-likelihood Dirichlet-Multinomial fit returned by :func:`fit_dm`."""

    pi: np.ndarray
    rho: float
    loglik: float
    converged: bool


def fit_dm(counts: np.ndarray, *, max_iter: int = 1000) -> DMFit:
    """Maximum-likelihood Dirichlet-Multinomial fit of one cells × isoforms block.

    Columns without counts get π = 0 and all-zero rows are dropped. When
    ``K < 2``, ``Σ N_c (N_c − 1) ≤ 0``, or every cell has identical observed
    proportions, the MLE lies strictly on the Multinomial boundary (ρ = 0).
    Otherwise α is fitted by L-BFGS-B on ``log α`` with analytic gradient from
    two starts (Tarone moment start when score > 0, else ``p_hat · 10``, plus
    ``α = 1``) within ``[1e-8, 1e7]``. Integer counts optimize the exact
    cancellation-free ``log1p`` Pochhammer log-likelihood difference
    ``L_DM(α) − L_Mult(p̂)`` so the Multinomial boundary is resolved to full
    float64 precision.
    """
    counts = np.asarray(counts, dtype=np.float64)
    active = counts.sum(axis=0) > 0
    if not active.any():
        msg = "fit_dm needs at least one count"
        raise ValueError(msg)
    ca = counts[:, active]
    n = ca.sum(axis=1)
    pos_rows = n > 0
    ca = ca[pos_rows]
    n = n[pos_rows]
    K = ca.shape[1]
    col_sums = ca.sum(axis=0)
    total_reads = float(n.sum())
    p_hat = col_sums / total_reads
    pi = np.zeros(counts.shape[1], dtype=np.float64)
    loglik_m = multinomial_loglik(ca, p_hat)
    nn = float(np.sum(n * (n - 1.0)))
    if K < 2 or nn <= 0.0 or np.allclose(ca / n[:, None], p_hat, rtol=0.0, atol=1e-12):
        pi[active] = p_hat
        return DMFit(pi, 0.0, loglik_m, converged=True)

    use_exact_int = _is_small_integer_counts(ca, float(n.max()))
    if use_exact_int:
        j_n, surv_n = _survival_counts(n.astype(np.int64))
        col_surv = [_survival_counts(ca[:, k].astype(np.int64)) for k in range(K)]

        def neg_delta_ll(theta):
            a = np.exp(theta)
            a_sum = float(a.sum())
            p = a / a_sum
            dll = float(np.dot(col_sums, np.log(p / p_hat)))
            grad_theta = col_sums - total_reads * p
            if j_n.size:
                dll -= float(np.dot(surv_n, np.log1p(j_n / a_sum)))
                grad_theta += p * float(np.dot(surv_n, j_n / (a_sum + j_n)))
            for k in range(K):
                jk, sk = col_surv[k]
                if jk.size:
                    ak = float(a[k])
                    dll += float(np.dot(sk, np.log1p(jk / ak)))
                    grad_theta[k] -= float(np.dot(sk, jk / (ak + jk)))
            return -dll, -grad_theta

        objective = neg_delta_ll
    else:
        n_uvals, n_counts = np.unique(n, return_counts=True)
        if 2 * len(n_uvals) <= len(n):
            n_vals, n_mult = n_uvals, n_counts.astype(np.float64)
        else:
            n_vals, n_mult = n, 1.0

        dedup = _positive_value_multiplicity(ca)
        if dedup is not None:
            vals_pos, mult_pos = dedup

            def neg_ll_dedup(theta):
                a = np.exp(theta)
                a_sum = float(a.sum())
                ll = (
                    float(np.sum(n_mult * (gammaln(a_sum) - gammaln(n_vals + a_sum))))
                    + float(np.sum(mult_pos * (gammaln(vals_pos + a) - gammaln(a))))
                )
                grad_n = float(np.sum(n_mult * (digamma(a_sum) - digamma(n_vals + a_sum))))
                grad_c = np.sum(mult_pos * (digamma(vals_pos + a) - digamma(a)), axis=0)
                return -(ll - loglik_m), -(grad_n + grad_c) * a

            objective = neg_ll_dedup
        else:
            r_idx, c_idx = np.nonzero(ca)
            nz_vals = ca[r_idx, c_idx]

            def neg_ll_nz(theta):
                a = np.exp(theta)
                a_sum = float(a.sum())
                a_c = a[c_idx]
                ll = (
                    float(np.sum(n_mult * (gammaln(a_sum) - gammaln(n_vals + a_sum))))
                    + float(np.sum(gammaln(nz_vals + a_c) - gammaln(a_c)))
                )
                grad_n = float(np.sum(n_mult * (digamma(a_sum) - digamma(n_vals + a_sum))))
                grad_c = np.bincount(c_idx, weights=digamma(nz_vals + a_c) - digamma(a_c), minlength=K)
                return -(ll - loglik_m), -(grad_n + grad_c) * a

            objective = neg_ll_nz

    lo, hi = _LOG_ALPHA_BOUNDS
    score = float(np.sum(ca * (ca - 1.0) / p_hat)) - nn
    if score > 0.0:
        rho0 = min(score / ((K - 1) * nn), 0.99)
        starts = (p_hat * (1.0 / rho0 - 1.0), np.ones(K))
    else:
        starts = (np.ones(K), p_hat * 10.0)

    results = [
        minimize(
            objective,
            np.clip(np.log(np.clip(a0, 1e-12, None)), lo, hi),
            jac=True,
            method="L-BFGS-B",
            bounds=[(lo, hi)] * K,
            options={"maxiter": max_iter, "ftol": 1e-12},
        )
        for a0 in starts
    ]
    best = min(results, key=lambda r: r.fun if np.isfinite(r.fun) else float("inf"))
    if not np.isfinite(best.fun):
        pi[active] = p_hat
        return DMFit(pi, 0.0, loglik_m, converged=False)

    delta_ll = -float(best.fun)
    if not np.isfinite(delta_ll) or delta_ll <= 0.0:
        pi[active] = p_hat
        return DMFit(pi, 0.0, loglik_m, converged=best.status != 1)
    alpha = np.exp(best.x)
    pi[active] = alpha / alpha.sum()
    return DMFit(pi, float(1.0 / (1.0 + alpha.sum())), loglik_m + delta_ll, converged=best.status != 1)


def _active_block(counts: np.ndarray, min_cells: int) -> np.ndarray | None:
    """Keep positive-count rows and expressed columns; ``None`` below ``min_cells`` rows or 2 columns."""
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts.sum(axis=1) > 0]
    if counts.shape[0] < min_cells:
        return None
    active = counts.sum(axis=0) > 0
    return counts[:, active] if int(active.sum()) >= 2 else None


def rho_only(
    counts: np.ndarray, *, min_cells: int, max_iter: int = 1000,
) -> float | None:
    """DM over-dispersion ρ of :func:`fit_dm`, or ``None`` below thresholds or on non-convergence."""
    ca = _active_block(counts, min_cells)
    if ca is None:
        return None
    fit = fit_dm(ca, max_iter=max_iter)
    return fit.rho if fit.converged else None


def dm_lrt_overdispersion(
    counts: np.ndarray, *, min_cells: int,
) -> dict | None:
    """Multinomial (H₀) vs Dirichlet-Multinomial (H₁) LRT for one (gene, group).

    ρ = 0 is the boundary of the parameter space, so the null of the
    likelihood ratio is the half-and-half mixture of a point mass at 0 and
    χ²₁: ``p = ½ · P(χ²₁ ≥ LR)`` for ``LR > 0`` and 1 on the boundary.
    Returns ``{rho, p_value, statistic, n_cells, n_active_transcripts,
    converged}``, or ``None`` below ``min_cells`` positive-count rows or 2
    active transcripts.
    """
    ca = _active_block(counts, min_cells)
    if ca is None:
        return None
    fit = fit_dm(ca)
    lr = max(2.0 * (fit.loglik - multinomial_loglik(ca, ca.sum(axis=0) / ca.sum())), 0.0)
    return {
        "rho": fit.rho,
        "p_value": 0.5 * float(chi2.sf(lr, df=1)) if lr > 0.0 else 1.0,
        "statistic": lr,
        "n_cells": int(ca.shape[0]),
        "n_active_transcripts": int(ca.shape[1]),
        "converged": fit.converged,
    }


def dm_lrt_pooled_vs_split(
    counts_a: np.ndarray, counts_b: np.ndarray,
) -> dict | None:
    """Dirichlet-Multinomial LRT for differential composition between two groups.

    SCOTCH's ``LRT_test``: H₀ fits one DM to both groups, H₁ one per
    group, each by :func:`fit_dm`; χ² with ``K_active`` df (the number of
    expressed columns in the pooled counts; unexpressed columns carry 0 free
    parameters). Used by ``tl.dtu(method='dirichlet_multinomial')``.

    Returns
    -------
    ``{statistic, p_value, df, pi_a, pi_b}``, or ``None`` when either
    group has no count, fewer than 2 columns are active overall, or a fit
    stops at its iteration cap.
    """
    counts_a = np.asarray(counts_a, dtype=np.float64)
    counts_b = np.asarray(counts_b, dtype=np.float64)
    if counts_a.sum() == 0 or counts_b.sum() == 0:
        return None
    K = counts_a.shape[1]
    if counts_b.shape[1] != K:
        msg = f"counts_a has {K} columns but counts_b has {counts_b.shape[1]}"
        raise ValueError(msg)
    pooled_counts = np.vstack([counts_a, counts_b])
    k_active = int((pooled_counts.sum(axis=0) > 0).sum())
    if k_active < 2:
        return None
    pooled, fit_a, fit_b = fit_dm(pooled_counts), fit_dm(counts_a), fit_dm(counts_b)
    if not (pooled.converged and fit_a.converged and fit_b.converged):
        return None
    lr = max(2.0 * (fit_a.loglik + fit_b.loglik - pooled.loglik), 0.0)
    return {
        "statistic": lr,
        "p_value": float(chi2.sf(lr, df=k_active)),
        "df": k_active,
        "pi_a": fit_a.pi,
        "pi_b": fit_b.pi,
    }


def log_binom_coeff(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``log C(n, k)`` per observation, the parameter-free part of the Beta-Binomial log-likelihood."""
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


#: Bounds on μ and ρ in :func:`bb_neg_loglik` to prevent ``gammaln(0)`` and float64 cancellation.
_BB_MU_MIN = 1e-15
_BB_RHO_MIN = 1e-6


def bb_neg_loglik(
    params: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    log_binom: np.ndarray | None = None,
) -> float:
    """Beta-Binomial negative log-likelihood at ``params = [logit(μ), logit(ρ)]``.

    μ and ρ are clipped away from 0 and 1 so ``gammaln(0)`` never triggers and
    log-gamma differences stay accurate in float64. ``log_binom`` optionally
    supplies a precomputed :func:`log_binom_coeff`.
    """
    p0 = float(np.clip(params[0], -35.0, 35.0))
    p1 = float(np.clip(params[1], -35.0, 35.0))
    mu = min(max(1.0 / (1.0 + np.exp(-p0)), _BB_MU_MIN), 1.0 - _BB_MU_MIN)
    rho = min(max(1.0 / (1.0 + np.exp(-p1)), _BB_RHO_MIN), 1.0 - _BB_RHO_MIN)
    a = mu * (1.0 - rho) / rho
    b = (1.0 - mu) * (1.0 - rho) / rho
    if log_binom is None:
        log_binom = log_binom_coeff(k, n)
    return -float(
        (
            log_binom
            + (gammaln(k + a) - gammaln(a))
            + (gammaln(n - k + b) - gammaln(b))
            + (gammaln(a + b) - gammaln(n + a + b))
        ).sum()
    )


def _bb_counts_matrix(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Pack ``(k, n)`` into a 2-column ``[k, n - k]`` count matrix for :func:`fit_dm`."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if np.any(k < 0) or np.any(k > n):
        msg = "Beta-Binomial requires 0 <= k <= n."
        raise ValueError(msg)
    return np.column_stack([k, n - k])


def fit_bb_nll(k: np.ndarray, n: np.ndarray) -> float:
    """Beta-Binomial NLL at the MLE for one set of ``(k, n)`` pairs.

    Delegates to the two-category Dirichlet-Multinomial MLE :func:`fit_dm`
    (with analytic gradient and exact integer Pochhammer kernel) and adds back
    the binomial coefficient term. Returns ``+inf`` when optimization does not
    converge.
    """
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if (n == 0).all():
        return 0.0
    counts = _bb_counts_matrix(k, n)
    fit = fit_dm(counts)
    if not fit.converged:
        return float("inf")
    nll = -(fit.loglik + float(log_binom_coeff(k, n).sum()))
    return float(max(nll, 0.0))


def bb_lrt_pooled_vs_split(
    k_a: np.ndarray, n_a: np.ndarray, k_b: np.ndarray, n_b: np.ndarray,
) -> float | None:
    """Pooled-vs-split BB LRT contribution for one transcript/event.

    Returns ``2 · (LL_split − LL_pooled)`` (binomial coefficients cancel
    identically), or ``None`` if either side has < 2 cells with positive
    denominator or any fit fails to converge.
    """
    keep_a = np.asarray(n_a) > 0
    keep_b = np.asarray(n_b) > 0
    if int(keep_a.sum()) < 2 or int(keep_b.sum()) < 2:
        return None
    ca = _bb_counts_matrix(k_a[keep_a], n_a[keep_a])
    cb = _bb_counts_matrix(k_b[keep_b], n_b[keep_b])
    fit_pool = fit_dm(np.vstack([ca, cb]))
    fit_a = fit_dm(ca)
    fit_b = fit_dm(cb)
    if not (fit_pool.converged and fit_a.converged and fit_b.converged):
        return None
    stat = 2.0 * (fit_a.loglik + fit_b.loglik - fit_pool.loglik)
    if not np.isfinite(stat):
        return None
    return float(max(stat, 0.0))
