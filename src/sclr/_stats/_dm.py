"""Dirichlet-Multinomial likelihoods, Minka fit, LRTs.

The DM model is the workhorse of compositional single-cell long-read
analyses: it captures cell-to-cell over-dispersion of within-gene
isoform proportions that a plain Multinomial cannot. Three public
primitives live here:

- :func:`multinomial_loglik` and :func:`dirichlet_multinomial_loglik`:
  the multinomial-coefficient-dropped log-likelihoods. The constant
  cancels in any LRT they participate in, so it is omitted.
- :func:`fit_dm_minka`: Minka fixed-point fit with **log-likelihood
  plateau** convergence. This is the only fitter in scLR for the DM —
  it correctly handles the α→∞ Multinomial boundary, where absolute-α
  convergence criteria diverge but the log-likelihood does asymptote
  to ``ll_Multi``.
- :func:`dm_lrt_overdispersion` and :func:`dm_lrt_pooled_vs_split`: the
  two LRTs used by ``tl.splicing_variability`` and
  ``tl.dtu(method='dirichlet_multinomial')`` respectively. They share
  the fitter so parity between the two public tools is guaranteed.

A tiny convenience, :func:`rho_only`, fits just to extract
ρ = 1 / (1 + Σα) for ``tl.differential_variability`` where the LRT
against Multinomial is not needed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import digamma, gammaln
from scipy.stats import chi2


__all__ = [
    "multinomial_loglik",
    "dirichlet_multinomial_loglik",
    "fit_dm_minka",
    "rho_only",
    "dm_lrt_overdispersion",
    "dm_lrt_pooled_vs_split",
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
    ll_old = dirichlet_multinomial_loglik(counts, alpha)
    converged = False

    for it in range(max_iter):
        alpha_sum = alpha.sum()
        denom = float(np.sum(digamma(n + alpha_sum) - digamma(alpha_sum)))
        if abs(denom) < 1e-300:
            break
        for k in range(K):
            numer = float(
                np.sum(digamma(counts[:, k] + alpha[k]) - digamma(alpha[k]))
            )
            alpha[k] = max(alpha[k] * numer / denom, 1e-10)

        if (it + 1) % ll_check_every == 0 or it + 1 == max_iter:
            ll_new = dirichlet_multinomial_loglik(counts, alpha)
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
