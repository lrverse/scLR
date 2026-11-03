"""Dirichlet-Multinomial and Beta-Binomial likelihoods, fitters and LRTs.

Multinomial-coefficient terms cancel in every LRT and are dropped from
both DM log-likelihoods; the BB keeps its binomial coefficient
(:func:`log_binom_coeff`) because the optimizer needs a real NLL.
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
    """``(values[:, None], multiplicity)`` so the DM likelihood is evaluated once per distinct count value.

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


_LOG_ALPHA_BOUNDS = (float(np.log(1e-8)), float(np.log(1e7)))


class DMFit(NamedTuple):
    """Maximum-likelihood Dirichlet-Multinomial fit returned by :func:`fit_dm`."""

    pi: np.ndarray
    rho: float
    loglik: float
    converged: bool


def fit_dm(counts: np.ndarray, *, max_iter: int = 1000) -> DMFit:
    """Maximum-likelihood Dirichlet-Multinomial fit of one cells × isoforms block.

    A column without counts gets π = 0, where its likelihood is maximal.
    The maximum lies on the Multinomial boundary (ρ = 0, π the pooled
    proportions) when Tarone's score
    ``S = Σ_{c,k} n_ck (n_ck − 1) / π̂_k − Σ_c N_c (N_c − 1)`` is not
    positive. Otherwise α is fitted by L-BFGS-B on ``log α`` from two
    starts, the moment estimate ``ρ = S / ((K − 1) Σ_c N_c (N_c − 1))`` and
    SCOTCH's α = 1, within ``[1e-8, 1e7]`` where the log-Γ differences stay
    accurate; the Multinomial stays a candidate, so the maximum returned is
    never below it.

    Returns
    -------
    :class:`DMFit` with ``pi`` (one entry per column), ``rho = 1 / (1 + Σα)``,
    ``loglik`` (multinomial coefficient dropped, as in
    :func:`dirichlet_multinomial_loglik`) and ``converged`` (False when
    L-BFGS-B stopped at ``max_iter``).
    """
    counts = np.asarray(counts, dtype=np.float64)
    active = counts.sum(axis=0) > 0
    if not active.any():
        msg = "fit_dm needs at least one count"
        raise ValueError(msg)
    ca = counts[:, active]
    n_cells, K = ca.shape
    n = ca.sum(axis=1)
    p_hat = ca.sum(axis=0) / ca.sum()
    pi = np.zeros(counts.shape[1])
    nn = float(np.sum(n * (n - 1.0)))
    score = float(np.sum(ca * (ca - 1.0) / p_hat)) - nn
    if nn <= 0 or score <= 0:
        pi[active] = p_hat
        return DMFit(pi, 0.0, multinomial_loglik(ca, p_hat), converged=True)

    vals, mult = _value_multiplicity(ca) or (ca, 1.0)

    def neg_loglik(theta):
        a = np.exp(theta)
        a_sum = a.sum()
        ll = (n_cells * gammaln(a_sum) - np.sum(gammaln(n + a_sum))
              + np.sum(mult * gammaln(vals + a)) - n_cells * np.sum(gammaln(a)))
        grad = (n_cells * digamma(a_sum) - np.sum(digamma(n + a_sum))
                + np.sum(mult * digamma(vals + a), axis=0) - n_cells * digamma(a))
        return -ll, -grad * a

    lo, hi = _LOG_ALPHA_BOUNDS
    rho0 = min(score / ((K - 1) * nn), 0.99)
    best = min(
        (minimize(neg_loglik, np.clip(np.log(a0), lo, hi), jac=True, method="L-BFGS-B",
                  bounds=[(lo, hi)] * K, options={"maxiter": max_iter, "ftol": 1e-12})
         for a0 in (p_hat * (1.0 / rho0 - 1.0), np.ones(K))),
        key=lambda r: r.fun,
    )
    alpha = np.exp(best.x)
    loglik, loglik_m = dirichlet_multinomial_loglik(ca, alpha), multinomial_loglik(ca, p_hat)
    if loglik <= loglik_m:
        pi[active] = p_hat
        return DMFit(pi, 0.0, loglik_m, converged=best.status != 1)
    pi[active] = alpha / alpha.sum()
    return DMFit(pi, float(1.0 / (1.0 + alpha.sum())), loglik, converged=best.status != 1)


def _active_block(counts: np.ndarray, min_cells: int) -> np.ndarray | None:
    """Keep the expressed columns of ``counts``; ``None`` below ``min_cells`` rows or 2 of them."""
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape[0] < min_cells:
        return None
    active = counts.sum(axis=0) > 0
    return counts[:, active] if int(active.sum()) >= 2 else None


def rho_only(
    counts: np.ndarray, *, min_cells: int, max_iter: int = 1000
) -> float | None:
    """DM over-dispersion ρ of :func:`fit_dm`, or ``None`` below ``min_cells`` rows or 2 active transcripts."""
    ca = _active_block(counts, min_cells)
    return None if ca is None else fit_dm(ca, max_iter=max_iter).rho


def dm_lrt_overdispersion(
    counts: np.ndarray, *, min_cells: int
) -> dict | None:
    """Multinomial (H₀) vs Dirichlet-Multinomial (H₁) LRT for one (gene, group).

    ρ = 0 is the boundary of the parameter space, so the null of the
    likelihood ratio is the half-and-half mixture of a point mass at 0 and
    χ²₁: ``p = ½ · P(χ²₁ ≥ LR)`` for ``LR > 0`` and 1 on the boundary.
    Returns ``{rho, p_value, statistic, n_cells, n_active_transcripts,
    converged}``, or ``None`` below ``min_cells`` rows or 2 active
    transcripts.
    """
    ca = _active_block(counts, min_cells)
    if ca is None:
        return None
    fit = fit_dm(ca)
    lr = max(2.0 * (fit.loglik - multinomial_loglik(ca, ca.sum(axis=0) / ca.sum())), 0.0)
    return {
        "rho": fit.rho,
        "p_value": 0.5 * float(chi2.sf(lr, df=1)) if lr > 0 else 1.0,
        "statistic": lr,
        "n_cells": int(ca.shape[0]),
        "n_active_transcripts": int(ca.shape[1]),
        "converged": fit.converged,
    }


def dm_lrt_pooled_vs_split(
    counts_a: np.ndarray, counts_b: np.ndarray
) -> dict | None:
    """Dirichlet-Multinomial LRT for differential composition between two groups.

    SCOTCH's ``LRT_test``: H₀ fits one DM to both groups, H₁ one per
    group, each by :func:`fit_dm`; χ² with K df (separate α adds K free
    parameters). Used by ``tl.dtu(method='dirichlet_multinomial')``.

    Returns
    -------
    ``{statistic, p_value, df, pi_a, pi_b}``, or ``None`` when either
    group has no count or a fit stops at its iteration cap.
    """
    counts_a = np.asarray(counts_a, dtype=np.float64)
    counts_b = np.asarray(counts_b, dtype=np.float64)
    if counts_a.sum() == 0 or counts_b.sum() == 0:
        return None
    K = counts_a.shape[1]
    if counts_b.shape[1] != K:
        msg = f"counts_a has {K} columns but counts_b has {counts_b.shape[1]}"
        raise ValueError(msg)
    pooled, fit_a, fit_b = fit_dm(np.vstack([counts_a, counts_b])), fit_dm(counts_a), fit_dm(counts_b)
    if not (pooled.converged and fit_a.converged and fit_b.converged):
        return None
    lr = max(2.0 * (fit_a.loglik + fit_b.loglik - pooled.loglik), 0.0)
    return {
        "statistic": lr,
        "p_value": float(chi2.sf(lr, df=K)),
        "df": K,
        "pi_a": fit_a.pi,
        "pi_b": fit_b.pi,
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
