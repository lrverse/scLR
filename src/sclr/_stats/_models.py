"""Dirichlet-Multinomial and Beta-Binomial likelihoods, fitters and LRTs.

Multinomial-coefficient terms cancel in every LRT and are dropped from
both DM log-likelihoods; the BB keeps its binomial coefficient
(:func:`log_binom_coeff`) because the optimizer needs a real NLL.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import chi2

__all__ = [
    "bb_lrt_pooled_vs_split",
    "bb_neg_loglik",
    "dirichlet_multinomial_loglik",
    "dm_lrt_overdispersion",
    "dm_lrt_pooled_vs_split",
    "fit_bb_nll",
    "fit_dm_minka",
    "log_binom_coeff",
    "multinomial_loglik",
    "rho_only",
]

def multinomial_loglik(counts: np.ndarray, p: np.ndarray) -> float:
    """Multinomial log-likelihood, multinomial coefficient dropped.

    L(p | counts) = Σ_{c,k} counts[c,k] · log(p[k])

    The multinomial coefficient ``log(N!) − Σ log(counts[c,k]!)`` cancels
    against the matching term in :func:`dirichlet_multinomial_loglik` in
    every LRT they participate in, so we omit it everywhere.
    """
    counts = np.asarray(counts, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.sum(counts * np.log(np.clip(p, 1e-300, None))))


def dirichlet_multinomial_loglik(
    counts: np.ndarray, alpha: np.ndarray
) -> float:
    """Dirichlet-Multinomial log-likelihood, multinomial coefficient dropped.

    L(α | counts)
      = Σ_c [ logΓ(Σα) − logΓ(N_c + Σα)
              + Σ_k logΓ(counts[c,k] + α_k) − logΓ(α_k) ]
    """
    counts = np.asarray(counts, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    n_cells = counts.shape[0]
    n = counts.sum(axis=1)
    alpha_sum = alpha.sum()
    ll = (
        n_cells * gammaln(alpha_sum)
        - float(np.sum(gammaln(n + alpha_sum)))
    )
    # Σ_{c,k} logΓ(counts[c,k] + α_k) − n_cells · Σ_k logΓ(α_k)
    ll += (
        float(np.sum(gammaln(counts + alpha)))
        - n_cells * float(np.sum(gammaln(alpha)))
    )
    return ll


def _value_multiplicity(
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(values[:, None], multiplicity)`` so ψ and logΓ are evaluated once per distinct count value.

    ``multiplicity[v, k]`` counts the cells holding ``values[v]`` in
    column ``k``. ``None`` when deduplication would not halve the rows
    (fractional EM counts).
    """
    n_cells = counts.shape[0]
    values, inverse = np.unique(counts, return_inverse=True)
    if 2 * len(values) > n_cells:
        return None
    inverse = inverse.reshape(counts.shape)
    mult = np.stack([
        np.bincount(col, minlength=len(values)) for col in inverse.T
    ], axis=1).astype(np.float64)
    return values[:, None], mult


def fit_dm_minka(
    counts: np.ndarray,
    *,
    max_iter: int = 2000,
    tol: float = 1e-6,
    ll_check_every: int = 5,
) -> tuple[np.ndarray, bool]:
    """Fit Dirichlet-Multinomial α by Minka's (2000) fixed-point iteration.

    ``α_k ← α_k · Σ_c [ψ(counts[c,k] + α_k) − ψ(α_k)] / Σ_c [ψ(N_c + Σα) − ψ(Σα)]``.
    Convergence is a log-likelihood plateau rather than a small Δα, so
    Multinomial-like data (α → ∞) converges once the likelihood has
    reached its asymptote.

    Returns
    -------
    ``(alpha, converged)`` with ``alpha`` floored at 1e-10.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n_cells, K = counts.shape
    if n_cells == 0 or K == 0:
        return np.zeros(K, dtype=np.float64), False
    n = counts.sum(axis=1)
    total = float(counts.sum())
    # init: alpha = p_hat * 10 (mass = 10) keeps the starting point
    # well-defined for both sparse and dense composition input
    p_hat = np.clip(counts.sum(axis=0) / max(total, 1e-300), 1e-10, None)
    alpha = p_hat * 10.0
    converged = False

    dedup = _value_multiplicity(counts)
    if dedup is None:
        def sweep_numer(a):
            return (digamma(counts + a) - digamma(a)).sum(axis=0)

        def loglik(a):
            return dirichlet_multinomial_loglik(counts, a)
    else:
        values, mult = dedup

        def sweep_numer(a):
            return (mult * digamma(values + a)).sum(axis=0) - n_cells * digamma(a)

        def loglik(a):
            a_sum = a.sum()
            return (
                n_cells * gammaln(a_sum)
                - float(np.sum(gammaln(n + a_sum)))
                + float(np.sum(mult * gammaln(values + a)))
                - n_cells * float(np.sum(gammaln(a)))
            )

    ll_old = loglik(alpha)
    for it in range(max_iter):
        alpha_sum = alpha.sum()
        denom = float(np.sum(digamma(n + alpha_sum) - digamma(alpha_sum)))
        if abs(denom) < 1e-300:
            break
        # Each component's numerator depends only on its own α_k, and
        # denom is fixed before the sweep, so the K updates are
        # independent and go in one pass.
        alpha = np.maximum(alpha * sweep_numer(alpha) / denom, 1e-10)

        if (it + 1) % ll_check_every == 0 or it + 1 == max_iter:
            ll_new = loglik(alpha)
            denom_ll = max(abs(ll_old), 1.0)
            if abs(ll_new - ll_old) / denom_ll < tol:
                converged = True
                break
            ll_old = ll_new
    return alpha, converged


def rho_only(
    counts: np.ndarray, *, min_cells: int, max_iter: int = 200
) -> float | None:
    """DM over-dispersion ``ρ = 1 / (1 + Σα)``, or ``None`` below ``min_cells`` rows or 2 active transcripts.

    An unconverged fit still returns its ρ: on Multinomial-like data it
    sits near zero, which is the right answer.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape[0] < min_cells:
        return None
    active = counts.sum(axis=0) > 0
    if int(active.sum()) < 2:
        return None
    alpha, _ = fit_dm_minka(counts[:, active], max_iter=max_iter)
    return float(1.0 / (1.0 + alpha.sum()))


def dm_lrt_overdispersion(
    counts: np.ndarray, *, min_cells: int
) -> dict | None:
    """Multinomial (H₀) vs Dirichlet-Multinomial (H₁) LRT for one (gene, group).

    ``LR = max(2 · (ll_DM − ll_M), 0)`` against the conservative χ²₁
    (the boundary null is half-χ²₁ + half-δ₀). Returns ``{rho, p_value,
    statistic, n_cells, n_active_transcripts, converged}``, or ``None``
    below ``min_cells`` rows or 2 active transcripts.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape[0] < min_cells:
        return None
    active = counts.sum(axis=0) > 0
    n_active = int(active.sum())
    if n_active < 2:
        return None
    ca = counts[:, active]
    p_hat = ca.sum(axis=0) / max(ca.sum(), 1e-300)
    ll_M = multinomial_loglik(ca, p_hat)
    alpha, converged = fit_dm_minka(ca)
    ll_DM = dirichlet_multinomial_loglik(ca, alpha)
    LR = max(2.0 * (ll_DM - ll_M), 0.0)
    pval = float(chi2.sf(LR, df=1))
    return {
        "rho": float(1.0 / (1.0 + alpha.sum())),
        "p_value": pval,
        "statistic": float(LR),
        "n_cells": int(counts.shape[0]),
        "n_active_transcripts": n_active,
        "converged": bool(converged),
    }


def dm_lrt_pooled_vs_split(
    counts_a: np.ndarray, counts_b: np.ndarray
) -> dict | None:
    """Run the Dirichlet-Multinomial LRT for differential composition between two groups.

    H₀ is a shared α, H₁ separate α per group. Used by
    ``tl.dtu(method='dirichlet_multinomial')``.

    χ² df = K (separate α adds K free params on top of H₀'s K params,
    minus the implicit normalization both share).

    Returns dict ``{statistic, p_value, df, alpha_a, alpha_b}`` or None
    if either side is degenerate.
    """
    counts_a = np.asarray(counts_a, dtype=np.float64)
    counts_b = np.asarray(counts_b, dtype=np.float64)
    if counts_a.sum() == 0 or counts_b.sum() == 0:
        return None
    K = counts_a.shape[1]
    if counts_b.shape[1] != K:
        msg = f"counts_a has {K} columns but counts_b has {counts_b.shape[1]}"
        raise ValueError(msg)

    alpha_pool, _ = fit_dm_minka(np.vstack([counts_a, counts_b]))
    ll_pool = dirichlet_multinomial_loglik(np.vstack([counts_a, counts_b]), alpha_pool)
    alpha_a, _ = fit_dm_minka(counts_a)
    alpha_b, _ = fit_dm_minka(counts_b)
    ll_split = (
        dirichlet_multinomial_loglik(counts_a, alpha_a)
        + dirichlet_multinomial_loglik(counts_b, alpha_b)
    )
    LR = max(2.0 * (ll_split - ll_pool), 0.0)
    if not np.isfinite(LR):
        return None
    pval = float(chi2.sf(LR, df=K))
    return {
        "statistic": float(LR),
        "p_value": pval,
        "df": int(K),
        "alpha_a": alpha_a,
        "alpha_b": alpha_b,
    }

def log_binom_coeff(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``log C(n, k)`` per observation, the parameter-free part of the Beta-Binomial log-likelihood."""
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


#: Bound on the over-dispersion ρ (see :func:`bb_neg_loglik`).
_BB_RHO_MIN = 1e-6


def bb_neg_loglik(
    params: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    log_binom: np.ndarray | None = None,
) -> float:
    """Beta-Binomial negative log-likelihood at ``params = [logit(μ), logit(ρ)]``.

    ρ is clipped to ``[_BB_RHO_MIN, 1 − _BB_RHO_MIN]``: below that the
    log-gamma differences cancel catastrophically in float64, while the
    model is already indistinguishable from a Binomial at single-cell
    depths. ``log_binom`` optionally supplies a precomputed
    :func:`log_binom_coeff`.
    """
    mu = 1.0 / (1.0 + np.exp(-params[0]))
    rho = min(max(1.0 / (1.0 + np.exp(-params[1])), _BB_RHO_MIN), 1.0 - _BB_RHO_MIN)
    a = mu * (1.0 - rho) / rho
    b = (1.0 - mu) * (1.0 - rho) / rho
    if log_binom is None:
        log_binom = log_binom_coeff(k, n)
    return -float(
        (
            log_binom
            + gammaln(k + a) + gammaln(n - k + b) - gammaln(n + a + b)
            + gammaln(a + b) - gammaln(a) - gammaln(b)
        ).sum()
    )


#: (α, β) starts tried when the moment-based start does not converge, as in Longcell's ``mle_bb``.
_BB_FALLBACK_STARTS = ((0.5, 0.5), (2.0, 2.0), (1.0, 3.0), (3.0, 1.0))


def fit_bb_nll(k: np.ndarray, n: np.ndarray) -> float:
    """Beta-Binomial NLL at the MLE for one set of ``(k, n)`` pairs.

    Nelder-Mead from the moment-based start; if that does not converge,
    from each of :data:`_BB_FALLBACK_STARTS`, keeping the best converged
    fit. ``+inf`` when no start converges.
    """
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if (n == 0).all():
        return 0.0
    log_binom = log_binom_coeff(k, n)
    p_init = (float(k.sum()) + 0.5) / (float(n.sum()) + 1.0)
    starts = [(p_init, 0.1)]
    starts += [(a / (a + b), 1.0 / (a + b + 1.0)) for a, b in _BB_FALLBACK_STARTS]
    best = float("inf")
    for i, (mu, rho) in enumerate(starts):
        with np.errstate(invalid="ignore", over="ignore"):
            res = minimize(
                bb_neg_loglik,
                [np.log(mu / (1.0 - mu)), np.log(rho / (1.0 - rho))],
                args=(k, n, log_binom),
                method="Nelder-Mead",
                options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 400},
            )
        if res.success and res.fun < best:
            best = max(float(res.fun), 0.0)
        if i == 0 and np.isfinite(best):
            break
    return best


def bb_lrt_pooled_vs_split(
    k_a: np.ndarray, n_a: np.ndarray, k_b: np.ndarray, n_b: np.ndarray,
) -> float | None:
    """Pooled-vs-split BB LRT contribution for one transcript.

    Returns ``2 · (NLL_pooled − NLL_split)`` — additive across
    transcripts in a per-gene LRT. None if either side has < 2
    cells with positive denominator.
    """
    keep_a = n_a > 0
    keep_b = n_b > 0
    if int(keep_a.sum()) < 2 or int(keep_b.sum()) < 2:
        return None
    nll_pool = fit_bb_nll(
        np.concatenate([k_a[keep_a], k_b[keep_b]]),
        np.concatenate([n_a[keep_a], n_b[keep_b]]),
    )
    nll_split = fit_bb_nll(k_a[keep_a], n_a[keep_a]) + fit_bb_nll(
        k_b[keep_b], n_b[keep_b]
    )
    stat = 2.0 * (nll_pool - nll_split)
    if not np.isfinite(stat):
        return None
    return float(max(stat, 0.0))
