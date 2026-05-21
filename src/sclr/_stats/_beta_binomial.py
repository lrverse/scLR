"""Beta-Binomial primitives shared by ``tl.dtu(method='beta_binomial')``
and event-level :mod:`sclr.tl.dsplice` (BB path).

The model is parameterised as ``(μ, ρ)`` with ``(μ, ρ) ∈ (0, 1)²``
mapped to log-odds for numerical stability:

    a = μ · (1 − ρ) / ρ
    b = (1 − μ) · (1 − ρ) / ρ

so ``ρ`` is the dispersion (ρ → 0 ≈ Binomial, ρ → 1 ≈ degenerate). The
fitting routine here is the same Nelder-Mead path used in the original
scLR ``tl/dtu.py``; centralising it avoids reimplementing the BB fit in
every event tool.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


__all__ = ["bb_neg_loglik", "fit_bb_nll", "bb_lrt_pooled_vs_split"]


def bb_neg_loglik(params: np.ndarray, k: np.ndarray, n: np.ndarray) -> float:
    """Negative log-likelihood of a Beta-Binomial with (μ, ρ) log-odds.

    ``params = [logit(μ), logit(ρ)]``. Returns ``+inf`` if μ or ρ leave
    (0, 1) numerically.
    """
    mu = 1.0 / (1.0 + np.exp(-params[0]))
    rho = 1.0 / (1.0 + np.exp(-params[1]))
    if rho >= 1.0 or rho <= 0.0:
        return np.inf
    a = mu * (1.0 - rho) / rho
    b = (1.0 - mu) * (1.0 - rho) / rho
    return -float(
        (
            gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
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
        args=(k, n),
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
