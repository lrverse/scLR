"""Differential transcript usage (DTU) — four methods on the same API.

Per-gene tests for whether the *composition* of transcript counts (the
within-gene proportions) differs across cell groups. All four methods
operate on the transcript modality and write results to
``ldata.tx.uns[key_added]``.

Methods
-------
``"chi2"``
    Pearson χ² on the (groups × transcripts) contingency table.
    Allos's fast-screen choice. No dispersion correction.

``"beta_binomial"``
    Per-transcript one-vs-rest beta-binomial. For each transcript in a
    gene, model its count vs the gene total as BetaBinomial, with
    a per-group π_i. Likelihood-ratio test of "same π across groups"
    against "free π per group". Per-gene statistic = sum of transcript
    LR stats, χ² with ``(K-1)·(n_groups-1)`` df.

``"dirichlet_multinomial"``
    Principled compositional test. Fits a Dirichlet-Multinomial:
    H₀ — shared α across groups; H₁ — separate α per group.
    LR statistic, χ² df = ``K·(n_groups-1)``.

``"pseudobulk_glm"``
    edgeR-style: aggregate counts to one pseudobulk per cell-group, fit
    a per-transcript NB GLM with the gene total as an offset, test the
    group coefficient. Robust to read-depth variation; needs replication
    to be principled (we run it even on a single cell pool, with the
    obvious caveat).
"""

from __future__ import annotations

import warnings
from typing import Iterable, Literal, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import chi2, chi2_contingency
from statsmodels.api import GLM, families
from statsmodels.tools.sm_exceptions import (
    PerfectSeparationError,
    PerfectSeparationWarning,
)

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.tl._utils import apply_bh_per_pair, gene_tx_groups, resolve_group_pairs

DTUMethod = Literal[
    "chi2", "beta_binomial", "dirichlet_multinomial", "pseudobulk_glm"
]


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def dtu(
    ldata: LongData,
    groupby: str,
    *,
    method: DTUMethod = "chi2",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    min_gene_total: int = 20,
    min_isoforms_per_gene: int = 2,
    key_added: str = "dtu",
    copy: bool = False,
) -> Optional[LongData]:
    """Differential transcript usage between groups.

    Parameters
    ----------
    groupby
        Column in ``ldata.gene.obs`` providing cell group labels.
    method
        Which test (see module docstring).
    reference
        If given, only one-vs-rest with ``reference`` as ``group_a`` of
        each comparison. ``None`` → all unordered pairs.
    layer
        Layer on transcript modality to read counts from. ``None``
        (default) reads ``.X``.
    min_gene_total
        Skip genes whose total count across cells is below this.
    min_isoforms_per_gene
        Skip genes with fewer than this many transcripts.
    key_added
        Key under which results are written: ``ldata.tx.uns[key_added]``.
    copy
        Standard semantics.

    Results
    -------
    Written under ``ldata.tx.uns[key_added]``::

        {
            "params": {...call args...},
            "results": pd.DataFrame indexed by (gene_id, group_a, group_b)
                       with columns [statistic, p_value, p_adj, effect_size,
                                     n_transcripts]
        }

    ``effect_size`` is the signed Δπ for the transcript with the largest
    absolute change between ``group_a`` and ``group_b`` (positive = the
    transcript's proportion is higher in ``group_b``).
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(TRANSCRIPT, _caller="tl.dtu")
    tx_ad = ldata.tx

    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "tl.dtu requires var['gene_id'] on the transcript modality."
        )

    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.dtu: groupby={groupby!r} not in gene.obs.columns."
        )

    # gather count matrix
    if layer is None:
        X = tx_ad.X
    else:
        if layer not in tx_ad.layers:
            raise ValidationError(f"tl.dtu: layer {layer!r} not found.")
        X = tx_ad.layers[layer]
    X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
    X_dense = X_dense.astype(np.float64)

    groups = ldata.gene.obs[groupby].astype(str).to_numpy()
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValidationError(
            f"tl.dtu: need ≥2 groups in obs[{groupby!r}]; got "
            f"{group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference)

    gene_to_idx = gene_tx_groups(tx_ad.var["gene_id"])

    dispatch = {
        "chi2": _dtu_chi2,
        "beta_binomial": _dtu_beta_binomial,
        "dirichlet_multinomial": _dtu_dirichlet_multinomial,
        "pseudobulk_glm": _dtu_pseudobulk_glm,
    }
    if method not in dispatch:
        raise ValidationError(
            f"tl.dtu: method={method!r}; expected one of {list(dispatch)}."
        )
    fn = dispatch[method]

    rows: list[dict] = []
    for gene, idx in gene_to_idx.items():
        if len(idx) < min_isoforms_per_gene:
            continue
        gene_counts = X_dense[:, idx]  # (n_cells, n_tx_in_gene)
        if gene_counts.sum() < min_gene_total:
            continue
        for g_a, g_b in pairs:
            mask_a = (groups == g_a)
            mask_b = (groups == g_b)
            if not mask_a.any() or not mask_b.any():
                continue
            row = fn(gene_counts, mask_a, mask_b)
            if row is None:
                continue
            row["gene_id"] = gene
            row["group_a"] = g_a
            row["group_b"] = g_b
            row["n_transcripts"] = int(len(idx))
            rows.append(row)

    if rows:
        df = pd.DataFrame(rows).set_index(["gene_id", "group_a", "group_b"])
        df = (
            df.reset_index()
            .pipe(apply_bh_per_pair, p_col="p_value")
            .set_index(["gene_id", "group_a", "group_b"])
        )
        df = df[["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]]
    else:
        df = pd.DataFrame(
            columns=["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]
        )

    tx_ad.uns[key_added] = {
        "params": {
            "method": method,
            "reference": reference,
            "layer": layer,
            "min_gene_total": min_gene_total,
            "min_isoforms_per_gene": min_isoforms_per_gene,
            "groupby": groupby,
        },
        "results": df,
    }
    return ldata if copy else None


# ---------------------------------------------------------------------------
# method: chi2
# ---------------------------------------------------------------------------


def _dtu_chi2(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    counts_a = gene_counts[mask_a].sum(axis=0)
    counts_b = gene_counts[mask_b].sum(axis=0)
    table = np.vstack([counts_a, counts_b])
    if (table.sum(axis=1) == 0).any() or (table.sum(axis=0) == 0).any():
        return None
    try:
        stat, pval, _, _ = chi2_contingency(table)
    except ValueError:
        return None
    pi_a = counts_a / counts_a.sum()
    pi_b = counts_b / counts_b.sum()
    delta = pi_b - pi_a
    j = int(np.abs(delta).argmax())
    return {
        "statistic": float(stat),
        "p_value": float(pval),
        "effect_size": float(delta[j]),
    }


# ---------------------------------------------------------------------------
# method: beta_binomial (per-transcript one-vs-rest, summed)
# ---------------------------------------------------------------------------


def _bb_neg_loglik_params(params, k, n):
    """Beta-binomial NLL parameterized as (mu, log(rho_over_one_minus_rho))."""
    mu = 1.0 / (1.0 + np.exp(-params[0]))
    rho = 1.0 / (1.0 + np.exp(-params[1]))
    if rho >= 1.0 or rho <= 0.0:
        return np.inf
    a = mu * (1.0 - rho) / rho
    b = (1.0 - mu) * (1.0 - rho) / rho
    return -(
        gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
        + gammaln(k + a) + gammaln(n - k + b) - gammaln(n + a + b)
        + gammaln(a + b) - gammaln(a) - gammaln(b)
    ).sum()


def _fit_bb(k: np.ndarray, n: np.ndarray) -> float:
    """Return NLL at MLE for one BB cell."""
    if (n == 0).all():
        return 0.0
    p_init = (k.sum() + 0.5) / (n.sum() + 1.0)
    x0 = [np.log(p_init / (1 - p_init)), np.log(0.1 / 0.9)]
    res = minimize(
        _bb_neg_loglik_params, x0, args=(k, n),
        method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 200},
    )
    return float(res.fun) if res.success else float("inf")


def _dtu_beta_binomial(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    n_tx = gene_counts.shape[1]
    total_per_cell = gene_counts.sum(axis=1)
    if (total_per_cell == 0).all():
        return None

    stat_sum = 0.0
    df_sum = 0
    for j in range(n_tx):
        k_j_a = gene_counts[mask_a, j]
        n_j_a = total_per_cell[mask_a]
        k_j_b = gene_counts[mask_b, j]
        n_j_b = total_per_cell[mask_b]
        keep_a = n_j_a > 0
        keep_b = n_j_b > 0
        if keep_a.sum() < 2 or keep_b.sum() < 2:
            continue
        nll_pooled = _fit_bb(
            np.concatenate([k_j_a[keep_a], k_j_b[keep_b]]),
            np.concatenate([n_j_a[keep_a], n_j_b[keep_b]]),
        )
        nll_split = _fit_bb(k_j_a[keep_a], n_j_a[keep_a]) + _fit_bb(
            k_j_b[keep_b], n_j_b[keep_b]
        )
        stat_sum += 2.0 * (nll_pooled - nll_split)
        df_sum += 1
    if df_sum == 0 or not np.isfinite(stat_sum):
        return None
    stat_sum = max(stat_sum, 0.0)
    pval = float(chi2.sf(stat_sum, df=df_sum))

    counts_a = gene_counts[mask_a].sum(axis=0)
    counts_b = gene_counts[mask_b].sum(axis=0)
    delta = counts_b / counts_b.sum() - counts_a / counts_a.sum()
    j = int(np.abs(delta).argmax())
    return {
        "statistic": float(stat_sum),
        "p_value": pval,
        "effect_size": float(delta[j]),
    }


# ---------------------------------------------------------------------------
# method: dirichlet_multinomial (LR test of shared vs per-group alpha)
# ---------------------------------------------------------------------------


def _dm_neg_loglik(log_alpha: np.ndarray, counts: np.ndarray) -> float:
    """Dirichlet-Multinomial NLL. ``counts`` shape (n_cells, K)."""
    alpha = np.exp(log_alpha)
    if not np.all(np.isfinite(alpha)) or (alpha <= 0).any():
        return np.inf
    sum_alpha = alpha.sum()
    N = counts.sum(axis=1)
    ll = (
        (gammaln(sum_alpha) - gammaln(N + sum_alpha)).sum()
        + (gammaln(counts + alpha) - gammaln(alpha)).sum()
    )
    return -float(ll)


def _fit_dm(counts: np.ndarray) -> float:
    K = counts.shape[1]
    if counts.sum() == 0:
        return 0.0
    pi = (counts.sum(axis=0) + 1.0) / (counts.sum() + K)
    log_alpha0 = np.log(pi * 10.0)  # mass = 10 as rough init
    res = minimize(
        _dm_neg_loglik, log_alpha0, args=(counts,),
        method="L-BFGS-B", options={"maxiter": 100},
    )
    return float(res.fun) if res.success else float("inf")


def _dtu_dirichlet_multinomial(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    counts_a = gene_counts[mask_a]
    counts_b = gene_counts[mask_b]
    if counts_a.sum() == 0 or counts_b.sum() == 0:
        return None
    K = gene_counts.shape[1]

    nll_pooled = _fit_dm(np.vstack([counts_a, counts_b]))
    nll_split = _fit_dm(counts_a) + _fit_dm(counts_b)
    stat = max(2.0 * (nll_pooled - nll_split), 0.0)
    if not np.isfinite(stat):
        return None
    pval = float(chi2.sf(stat, df=K))

    delta = counts_b.sum(axis=0) / counts_b.sum() - counts_a.sum(axis=0) / counts_a.sum()
    j = int(np.abs(delta).argmax())
    return {
        "statistic": float(stat),
        "p_value": pval,
        "effect_size": float(delta[j]),
    }


# ---------------------------------------------------------------------------
# method: pseudobulk_glm (NB GLM per-transcript with gene total offset)
# ---------------------------------------------------------------------------


def _dtu_pseudobulk_glm(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    counts_a = gene_counts[mask_a].sum(axis=0)
    counts_b = gene_counts[mask_b].sum(axis=0)
    total_a = float(counts_a.sum())
    total_b = float(counts_b.sum())
    if total_a == 0 or total_b == 0:
        return None
    K = gene_counts.shape[1]

    # Per-transcript Poisson test with offsets: y ~ Poisson(mu),
    # log(mu) = beta_0 + beta_group + log(gene_total).
    # We use a per-transcript Poisson GLM with one 0/1 group covariate.
    # (We don't have replicates in the pseudobulk-from-cells sense, so
    # Poisson is the right limit; NB would estimate dispersion = 0.)
    stat_sum = 0.0
    df_sum = 0
    # The 2-point Poisson GLM emits PerfectSeparationWarning when one
    # group's count is 0, and "divide by zero" in the scale calc because
    # df_resid is 0 (saturated). Both are expected on pseudobulks of
    # cell pools; suppress here so callers don't see them.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerfectSeparationWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning,
                                message="divide by zero")
        for j in range(K):
            y = np.array([counts_a[j], counts_b[j]], dtype=np.float64)
            if y.sum() == 0:
                continue
            offset = np.log(np.array([total_a, total_b]))
            X = np.column_stack([np.ones(2), np.array([0.0, 1.0])])
            try:
                model = GLM(y, X, family=families.Poisson(), offset=offset)
                res = model.fit()
                beta = res.params[1]
                se = res.bse[1]
                if se > 0 and np.isfinite(se):
                    stat_sum += (beta / se) ** 2
                    df_sum += 1
            except (PerfectSeparationError, ValueError, np.linalg.LinAlgError):
                continue
    if df_sum == 0 or not np.isfinite(stat_sum):
        return None
    pval = float(chi2.sf(stat_sum, df=df_sum))

    delta = counts_b / total_b - counts_a / total_a
    j = int(np.abs(delta).argmax())
    return {
        "statistic": float(stat_sum),
        "p_value": pval,
        "effect_size": float(delta[j]),
    }
