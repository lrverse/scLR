"""Differential transcript usage (DTU) — four methods on the same API.

Per-gene tests for whether the *composition* of transcript counts (the
within-gene proportions) differs across cell groups. All four methods
operate on the transcript modality and write results to
``ldata.gene.uns[key_added]``.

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
from scipy.stats import chi2_contingency
from statsmodels.api import GLM, families
from statsmodels.tools.sm_exceptions import (
    PerfectSeparationError,
    PerfectSeparationWarning,
)

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._beta_binomial import bb_lrt_pooled_vs_split
from sclr._stats._dm import dm_lrt_pooled_vs_split
from sclr._stats._fdr import apply_bh_per_pair
from sclr.core.longdata import LongData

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
        Key under which results are written: ``ldata.gene.uns[key_added]``.
    copy
        Standard semantics.

    Results
    -------
    Written under ``ldata.gene.uns[key_added]``::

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

    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.dtu: groupby={groupby!r} not in gene.obs.columns."
        )

    # `layer=` here historically meant any layer, not just count-like;
    # we keep that loose validation: a user may run chi² on a smoothed
    # layer for exploration. The DM / BB methods inherit count-likeness
    # from their kernels (which assume integer counts but do not enforce).
    if layer is None:
        X = tx_ad.X
    else:
        if layer not in tx_ad.layers:
            raise ValidationError(f"tl.dtu: layer {layer!r} not found.")
        X = tx_ad.layers[layer]
    X_dense = (X.toarray() if sp.issparse(X) else np.asarray(X)).astype(np.float64)

    groups = ldata.gene.obs[groupby].astype(str).to_numpy()
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValidationError(
            f"tl.dtu: need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference=reference)

    gene_to_idx = resolve_gene_groups(tx_ad)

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
        gene_counts = X_dense[:, idx]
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
        df = (
            pd.DataFrame(rows)
            .pipe(apply_bh_per_pair, p_col="p_value")
            .set_index(["gene_id", "group_a", "group_b"])
        )
        df = df[["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]]
    else:
        df = pd.DataFrame(
            columns=["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]
        )
        df.index = pd.MultiIndex.from_tuples([], names=["gene_id", "group_a", "group_b"])

    write_uns_payload(
        ldata.gene,
        key_added,
        params={
            "method": method,
            "reference": reference,
            "layer": layer,
            "min_gene_total": min_gene_total,
            "min_isoforms_per_gene": min_isoforms_per_gene,
            "groupby": groupby,
        },
        tables={"results": df},
        source_modality="transcript",
        feature_axis="gene",
    )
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


def _dtu_beta_binomial(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    """Per-transcript BB LRTs summed into one per-gene χ² statistic.

    Delegates the BB fit + LRT contribution to
    :func:`sclr._stats._beta_binomial.bb_lrt_pooled_vs_split`; the
    statistic is the sum of contributions across transcripts and the
    degrees of freedom equal the number of contributing transcripts.
    """
    n_tx = gene_counts.shape[1]
    total_per_cell = gene_counts.sum(axis=1)
    if (total_per_cell == 0).all():
        return None

    stat_sum = 0.0
    df_sum = 0
    for j in range(n_tx):
        contrib = bb_lrt_pooled_vs_split(
            gene_counts[mask_a, j], total_per_cell[mask_a],
            gene_counts[mask_b, j], total_per_cell[mask_b],
        )
        if contrib is None:
            continue
        stat_sum += contrib
        df_sum += 1
    if df_sum == 0 or not np.isfinite(stat_sum):
        return None
    from scipy.stats import chi2 as _chi2
    pval = float(_chi2.sf(stat_sum, df=df_sum))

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


def _dtu_dirichlet_multinomial(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    """DM-LRT of shared α (H₀) vs separate α (H₁) between two groups.

    Delegates to :func:`sclr._stats._dm.dm_lrt_pooled_vs_split`, which
    uses the Minka fixed-point fitter with log-likelihood-plateau
    convergence (correct on the α→∞ Multinomial boundary). Shared
    kernel with :func:`sclr.tl.splicing_variability` so parity between
    DTU and overdispersion testing is guaranteed by construction.
    """
    counts_a = gene_counts[mask_a]
    counts_b = gene_counts[mask_b]
    res = dm_lrt_pooled_vs_split(counts_a, counts_b)
    if res is None:
        return None
    delta = counts_b.sum(axis=0) / counts_b.sum() - counts_a.sum(axis=0) / counts_a.sum()
    j = int(np.abs(delta).argmax())
    return {
        "statistic": res["statistic"],
        "p_value": res["p_value"],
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
    from scipy.stats import chi2 as _chi2
    pval = float(_chi2.sf(stat_sum, df=df_sum))

    delta = counts_b / total_b - counts_a / total_a
    j = int(np.abs(delta).argmax())
    return {
        "statistic": float(stat_sum),
        "p_value": pval,
        "effect_size": float(delta[j]),
    }
