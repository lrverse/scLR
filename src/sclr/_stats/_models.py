"""Over-dispersed count-composition models: Dirichlet-Multinomial and
Beta-Binomial.

Both answer the same question — is a bounded count composition more
variable than its one-parameter null — and both expose the same three
pieces: a log-likelihood, a fitter, and a pooled-vs-split LRT that a
caller sums across features. They live together so the pair stays
consistent; the DM works on a K-way composition, the BB on a single
success/total ratio.

Multinomial-coefficient terms cancel in every LRT here and are dropped
from both DM log-likelihoods. The BB keeps its binomial coefficient
(:func:`log_binom_coeff`) because the optimizer needs a real NLL, but
computes it once per fit rather than once per objective evaluation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import chi2

__all__ = [
    "multinomial_loglik",
    "dirichlet_multinomial_loglik",
    "fit_dm_minka",
    "rho_only",
    "dm_lrt_overdispersion",
    "dm_lrt_pooled_vs_split",
    "log_binom_coeff",
    "bb_neg_loglik",
    "fit_bb_nll",
    "bb_lrt_pooled_vs_split",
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
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Rewrite ``counts`` as distinct values × per-column multiplicity.

    Both ``ψ`` and ``logΓ`` are evaluated at ``counts[c, k] + α_k`` on
    every Minka sweep, but they only ever see as many distinct
    arguments as there are distinct count *values* — and read counts
    are small integers, so a few dozen values typically stand in for
    thousands of cells.

    Returns ``(values[:, None], multiplicity)`` with
    ``multiplicity[v, k]`` = how many cells hold ``values[v]`` in
    column *k*, or ``None`` when deduplication would not at least halve
    the rows. That happens with fractional EM counts, where every entry
    is distinct and the rewrite is pure overhead.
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
    """Fit Dirichlet-Multinomial α via Minka's fixed-point iteration.

    Minka (2000) update::

        α_k ← α_k · Σ_c [ψ(counts[c,k] + α_k) − ψ(α_k)]
                       / Σ_c [ψ(N_c + Σα)       − ψ(Σα)]

    Convergence test
    ----------------
    Test on **log-likelihood plateau** (not absolute Δα). This handles
    both regimes:

      1. *Finite-α MLE* (true DM data): both criteria agree.
      2. *α → ∞ boundary* (essentially-Multinomial data): the update
         never settles α itself, but the likelihood asymptotes to
         ``ll_Multi``. The plateau criterion calls this converged —
         which is what the LRT downstream actually needs.

    Returns
    -------
    alpha : numpy.ndarray, shape (K,)
        Fitted concentration parameters (≥ 1e-10 floor).
    converged : bool
        True iff the relative change in log-likelihood fell below ``tol``
        within ``max_iter`` iterations.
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
) -> Optional[float]:
    """Fit DM and return ρ = 1/(1+Σα), or None on degenerate input.

    Used by :func:`sclr.tl.differential_variability` where we need only
    the over-dispersion scalar.

    Returns None if:
      - fewer than ``min_cells`` rows;
      - fewer than 2 active transcripts (column sums > 0).

    Otherwise returns the floating-point ρ. The fit is allowed to be
    unconverged: ρ from an unconverged Minka run on Multinomial-boundary
    data is meaningful (it sits near zero, as expected); we do not
    silently return None just because ``converged=False``.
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
) -> Optional[dict]:
    """LRT for one (gene, group): Multinomial (H₀) vs DM (H₁).

    Statistic: ``LR = max(2 · (ll_DM − ll_M), 0)``, χ² with 1 degree of
    freedom. Returns dict with keys::

        rho, p_value, statistic, n_cells, n_active_transcripts, converged

    or None if the group has < ``min_cells`` rows or < 2 active
    transcripts (column sum > 0).

    The 1-df comes from the boundary nature of the test: DM nests
    Multinomial as Σα → ∞, so the asymptotic null is half-χ²₁ + half-δ₀.
    We report the conservative χ²₁ p-value.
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
) -> Optional[dict]:
    """LRT for differential composition between two groups (H₀: shared
    α, H₁: separate α). Used by ``tl.dtu(method='dirichlet_multinomial')``.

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
    if K != counts_b.shape[1]:
        raise ValueError(
            f"dm_lrt_pooled_vs_split: K mismatch ({K} vs {counts_b.shape[1]})."
        )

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
    """``log C(n, k)`` per observation — the parameter-free part of the
    Beta-Binomial log-likelihood.

    Split out so an optimizer can compute it once instead of on every
    objective evaluation; it is the same three ``gammaln`` calls the
    likelihood would otherwise repeat per step.
    """
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def bb_neg_loglik(
    params: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    log_binom: Optional[np.ndarray] = None,
) -> float:
    """Negative log-likelihood of a Beta-Binomial with (μ, ρ) log-odds.

    ``params = [logit(μ), logit(ρ)]``. Returns ``+inf`` if μ or ρ leave
    (0, 1) numerically. ``log_binom`` optionally supplies a precomputed
    :func:`log_binom_coeff`; omitting it computes the same values.
    """
    mu = 1.0 / (1.0 + np.exp(-params[0]))
    rho = 1.0 / (1.0 + np.exp(-params[1]))
    if rho >= 1.0 or rho <= 0.0:
        return np.inf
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


def fit_bb_nll(k: np.ndarray, n: np.ndarray) -> float:
    """Fit BB(μ, ρ) and return NLL at MLE for one cell of (k, n) pairs.

    Returns ``+inf`` when the optimizer reports failure — callers treat
    ``inf`` as "skip this transcript". This is the only legitimate
    inf-returning helper in scLR.
    """
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if (n == 0).all():
        return 0.0
    p_init = (float(k.sum()) + 0.5) / (float(n.sum()) + 1.0)
    x0 = [np.log(p_init / (1.0 - p_init)), np.log(0.1 / 0.9)]
    res = minimize(
        bb_neg_loglik,
        x0,
        args=(k, n, log_binom_coeff(k, n)),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 200},
    )
    return float(res.fun) if res.success else float("inf")


def bb_lrt_pooled_vs_split(
    k_a: np.ndarray, n_a: np.ndarray, k_b: np.ndarray, n_b: np.ndarray,
) -> Optional[float]:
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
