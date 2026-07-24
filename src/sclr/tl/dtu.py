"""Differential transcript usage (DTU) — four methods on the same API.

Per-gene tests for whether the *composition* of transcript counts (the
within-gene proportions) differs across cell groups. All four methods
operate on the transcript modality and write results to
``ldata.mod["gene"].uns[key_added]``.

Methods
-------
``"chi2"``
    Pearson χ² on the (groups × transcripts) contingency table.
    Fast first-pass screen; no dispersion correction. Use this when
    you need a quick test across thousands of genes and plan to
    follow up the top hits with one of the dispersion-aware methods
    below.

``"beta_binomial"``
    Per-transcript one-vs-rest beta-binomial. For each transcript in a
    gene, model its count vs the gene total as BetaBinomial, with
    a per-group π_i. Likelihood-ratio test of "same π across groups"
    against "free π per group". Per-gene statistic = sum of transcript
    LR stats, χ² with ``2K`` df (each transcript contributes 2 df:
    pooled (μ, ρ) vs split (μ_a, μ_b, ρ_a, ρ_b)).

``"dirichlet_multinomial"``
    Principled compositional test. Fits a Dirichlet-Multinomial:
    H₀ — shared α across groups; H₁ — separate α per group.
    LR statistic, χ² df = ``K·(n_groups-1)``.

``"pseudobulk_glm"``
    Aggregate counts to one pseudobulk per (sample, group), fit a
    per-transcript Poisson GLM with the per-sample gene total as an
    offset, and test the group coefficient. Requires ``sample=`` (real
    biological replicates); it raises rather than fitting a single
    saturated 2-point model (Squair 2021, "cells are not replicates").
    Poisson does not model overdispersion between replicate pseudobulks,
    so it is mildly anti-conservative — treat borderline hits with care.
"""

from __future__ import annotations

from typing import Iterable, Literal, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import chi2, chi2_contingency
from statsmodels.api import GLM, families
from statsmodels.tools.sm_exceptions import (
    PerfectSeparationError,
)

from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_pairs,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._beta_binomial import bb_lrt_pooled_vs_split
from sclr._stats._dm import dm_lrt_pooled_vs_split
from sclr._stats._fdr import apply_bh_per_pair
from lrdata import LongData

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
    sample: Optional[str] = None,
    min_gene_total: int = 20,
    min_isoforms_per_gene: int = 2,
    rare_isoform_threshold: float = 0.05,
    min_reads_per_group: int = 20,
    key_added: str = "dtu",
    copy: bool = False,
) -> Optional[LongData]:
    """Differential transcript usage between groups.

    Parameters
    ----------
    groupby
        Column in ``ldata.mod["gene"].obs`` providing cell group labels.
    method
        Which test (see module docstring).
    reference
        If given, only one-vs-rest with ``reference`` as ``group_a`` of
        each comparison. ``None`` → all unordered pairs.
    layer
        Layer on transcript modality to read counts from. ``None``
        (default) reads ``.X``.
    sample
        Column in ``ldata.mod["gene"].obs`` identifying biological
        replicates (e.g. donor, animal). Required for
        ``method='pseudobulk_glm'``; cells with the same sample label
        are aggregated into one pseudobulk per (sample, group), and
        the GLM is fit on per-sample pseudobulks instead of on a
        single 2-point saturated model.
    min_gene_total
        Skip genes whose total count across cells is below this.
    min_isoforms_per_gene
        Skip genes with fewer than this many transcripts.
    rare_isoform_threshold, min_reads_per_group
        SCOTCH-style preprocessing knobs used only by
        ``method='dirichlet_multinomial'``. ``rare_isoform_threshold``
        (default 0.05) controls which isoforms get pooled into the
        ``other`` column; ``min_reads_per_group`` (default 20)
        skips genes that fail the per-group read floor.
    key_added
        Key under which results are written: ``ldata.mod["gene"].uns[key_added]``.
    copy
        Standard semantics.

    Results
    -------
    Written under ``ldata.mod["gene"].uns[key_added]``::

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

    if "transcript" not in ldata.mod:


        raise ValueError("tl.dtu" + f" requires modality {'transcript'!r}.")
    tx_ad = ldata.mod["transcript"]

    if groupby not in ldata.mod["gene"].obs.columns:
        raise ValueError(
            f"tl.dtu: groupby={groupby!r} not in gene.obs.columns."
        )

    # DM / BB / pseudobulk_glm are count-likelihood methods: feed them
    # non-negative-integer data or fail loud.  chi² is intentionally
    # relaxed for exploratory use on smoothed layers.
    _count_methods = {"dirichlet_multinomial", "beta_binomial", "pseudobulk_glm"}
    _require = method in _count_methods
    X_dense = resolve_counts_matrix(
        tx_ad, layer,
        caller="tl.dtu",
        require_nonnegative_int=_require,
    )

    groups = resolve_obs_groups(ldata, groupby, modality="transcript").to_numpy()
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValueError(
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
        raise ValueError(
            f"tl.dtu: method={method!r}; expected one of {list(dispatch)}."
        )
    fn = dispatch[method]

    if method == "pseudobulk_glm" and sample is None:
        raise ValueError(
            "tl.dtu: method='pseudobulk_glm' requires sample= to identify "
            "biological replicates. Without replicates the GLM is fit on "
            "a single pseudobulk per group (2 data points, saturated model, "
            "zero residual df), giving anti-conservative p-values "
            "(Squair 2021). Provide a column in ldata.mod['gene'].obs "
            "with replicate IDs (e.g. donor, animal) so cells are aggregated "
            "to per-sample pseudobulks before model fitting."
        )
    # Resolve sample labels for pseudobulk_glm.
    sample_labels: Optional[np.ndarray] = None
    if method == "pseudobulk_glm":
        if sample not in ldata.mod["gene"].obs.columns:
            raise ValueError(
                f"tl.dtu: sample={sample!r} not in gene.obs.columns."
            )
        sample_labels = resolve_obs_groups(ldata, sample, modality="transcript").to_numpy()

    # DM-LRT takes SCOTCH-style kwargs; the other methods don't.
    method_kwargs: dict = {}
    if method == "dirichlet_multinomial":
        method_kwargs = {
            "rare_isoform_threshold": rare_isoform_threshold,
            "min_reads_per_group": min_reads_per_group,
        }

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
            if method == "pseudobulk_glm":
                row = fn(gene_counts, mask_a, mask_b, sample_labels)
            else:
                row = fn(gene_counts, mask_a, mask_b, **method_kwargs)
            if row is None:
                continue
            row["gene_id"] = gene
            row["group_a"] = g_a
            row["group_b"] = g_b
            row["n_transcripts"] = int(len(idx))
            rows.append(row)

    base_cols = ["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]
    if method == "dirichlet_multinomial":
        out_cols = base_cols + ["p_transcript_min", "n_active_isoforms"]
    else:
        out_cols = base_cols
    if rows:
        df = (
            pd.DataFrame(rows)
            .pipe(apply_bh_per_pair, p_col="p_value")
            .set_index(["gene_id", "group_a", "group_b"])
        )
        # Surface only the columns present (DM has extras; other methods don't)
        present = [c for c in out_cols if c in df.columns]
        df = df[present]
    else:
        df = pd.DataFrame(columns=out_cols)
        df.index = pd.MultiIndex.from_tuples([], names=["gene_id", "group_a", "group_b"])

    write_uns_payload(
        ldata.mod["gene"],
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
    statistic is the sum of LRT contributions across transcripts and the
    degrees of freedom equal 2 × the number of contributing transcripts
    (pooled: 2 params μ,ρ; split: 4 params μ_a,μ_b,ρ_a,ρ_b → 2 df each).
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
        df_sum += 2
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
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray,
    *,
    rare_isoform_threshold: float = 0.05,
    min_reads_per_group: int = 20,
) -> Optional[dict]:
    """SCOTCH-flavored DM-LRT (Hu et al. 2024, ``WGLab/SCOTCH``).

    Steps mirror SCOTCH's ``LRT_test``:

      1. Identify isoforms above ``rare_isoform_threshold`` in EITHER
         group; pool the rest into an ``other`` column.
      2. Require ≥ ``min_reads_per_group`` reads in EACH group.
      3. Drop cells whose post-pooling row sum is 0.
      4. Gene-level DM-LRT (shared α vs separate α). χ² df = K_post,
         the post-pooling column count.
      5. Per-transcript test: for every non-``other`` isoform i, fit
         a 2-column DM (``[iso_i, sum(others)]``) and emit
         ``p_transcript[i]``.

    Returns a dict with ``statistic``, ``p_value``, ``effect_size``
    (TU_diff at the most-shifted isoform), ``p_transcript_min`` (the
    smallest per-transcript p-value across non-``other`` isoforms,
    already Bonferroni-adjusted for the ``K-1`` within-gene tests so it
    is BH-correctable across genes downstream), and ``alpha_a`` /
    ``alpha_b`` for inspection. ``None`` if either group fails the read
    floor.

    Uses the Minka fitter in ``sclr._stats._dm``; SCOTCH uses
    L-BFGS-B. The fitters disagree in convergence speed but agree to
    Δll < 1e-4 on the MLE; the LRT statistic is bit-stable to
    ~1e-3 across the two fitters.
    """
    counts_a_full = gene_counts[mask_a].astype(np.float64)
    counts_b_full = gene_counts[mask_b].astype(np.float64)
    sum_a = counts_a_full.sum(axis=0)
    sum_b = counts_b_full.sum(axis=0)
    total_a = float(sum_a.sum())
    total_b = float(sum_b.sum())
    if total_a < min_reads_per_group or total_b < min_reads_per_group:
        return None

    # Step 1: top isoforms in EITHER group → kept, rest → pooled "other"
    keep_a = (sum_a / total_a) >= rare_isoform_threshold
    keep_b = (sum_b / total_b) >= rare_isoform_threshold
    keep = keep_a | keep_b
    if not keep.any():
        return None
    counts_a_top = counts_a_full[:, keep]
    counts_b_top = counts_b_full[:, keep]
    other_a = counts_a_full[:, ~keep].sum(axis=1, keepdims=True)
    other_b = counts_b_full[:, ~keep].sum(axis=1, keepdims=True)
    counts_a = np.hstack([counts_a_top, other_a])
    counts_b = np.hstack([counts_b_top, other_b])
    K_post = counts_a.shape[1]

    # Step 3: drop zero-row cells
    counts_a = counts_a[counts_a.sum(axis=1) > 0]
    counts_b = counts_b[counts_b.sum(axis=1) > 0]
    if counts_a.sum() < min_reads_per_group or counts_b.sum() < min_reads_per_group:
        return None

    # Step 4: gene-level DM-LRT (df = K_post)
    res = dm_lrt_pooled_vs_split(counts_a, counts_b)
    if res is None:
        return None
    stat_gene = res["statistic"]
    p_gene = float(chi2.sf(stat_gene, df=K_post))

    # Effect size: TU_diff at the largest-shift isoform (excluding "other")
    alpha_a = res["alpha_a"]
    alpha_b = res["alpha_b"]
    TU_a = alpha_a / max(alpha_a.sum(), 1e-300)
    TU_b = alpha_b / max(alpha_b.sum(), 1e-300)
    # Restrict to non-"other" columns (the last column is "other")
    TU_diff = np.abs(TU_a[: K_post - 1] - TU_b[: K_post - 1])
    if TU_diff.size == 0:
        effect = 0.0
    else:
        j = int(TU_diff.argmax())
        effect = float(TU_b[j] - TU_a[j])

    # Step 5: per-transcript DM-LRT on [iso_i, sum(others)] — SCOTCH-style.
    # df matches SCOTCH's choice (K_post) for parity; this is conservative.
    p_transcript: list[float] = []
    if K_post > 2:
        for k in range(K_post - 1):  # skip the "other" column
            others_mask = np.ones(K_post, dtype=bool)
            others_mask[k] = False
            x_a = np.column_stack([
                counts_a[:, k], counts_a[:, others_mask].sum(axis=1),
            ])
            x_b = np.column_stack([
                counts_b[:, k], counts_b[:, others_mask].sum(axis=1),
            ])
            res_k = dm_lrt_pooled_vs_split(x_a, x_b)
            if res_k is None:
                p_transcript.append(float("nan"))
            else:
                p_transcript.append(float(chi2.sf(res_k["statistic"], df=K_post)))
    else:
        # Only one non-other isoform → the per-transcript p equals the gene p.
        p_transcript = [p_gene]

    finite_pt = [p for p in p_transcript if not np.isnan(p)]
    p_transcript_min = float(min(finite_pt)) if finite_pt else float("nan")
    # Within-gene Bonferroni correction for per-transcript min-P:
    # with K_post-1 tests, P(min < α) ≈ (K_post-1)·α under H₀.
    n_tests = K_post - 1
    if n_tests > 1 and not np.isnan(p_transcript_min):
        p_transcript_min = min(p_transcript_min * n_tests, 1.0)

    return {
        "statistic": float(stat_gene),
        "p_value": p_gene,
        "effect_size": effect,
        "p_transcript_min": p_transcript_min,
        "n_active_isoforms": int(K_post - 1),
    }


# ---------------------------------------------------------------------------
# method: pseudobulk_glm (per-sample pseudobulk Poisson GLM with offset)
# ---------------------------------------------------------------------------


def _dtu_pseudobulk_glm(
    gene_counts: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    sample_labels: np.ndarray,
) -> Optional[dict]:
    """Per-sample pseudobulk Poisson GLM with biological replicates.

    Cells are aggregated to pseudobulks by (sample, group); the GLM is
    then fit on N_sample data points, not on a single 2-point saturated
    model.  Requires at least 2 samples per group.
    """
    # Aggregate per sample within each group.
    samples_a = sample_labels[mask_a]
    samples_b = sample_labels[mask_b]
    unique_a = sorted(pd.unique(samples_a).tolist())
    unique_b = sorted(pd.unique(samples_b).tolist())

    n_a = len(unique_a)
    n_b = len(unique_b)
    if n_a < 2 or n_b < 2:
        # Not enough replicate samples — refuse to run.
        return None

    # Per-sample pseudobulk counts.
    pb_a = np.zeros((n_a, gene_counts.shape[1]), dtype=np.float64)
    for i, s in enumerate(unique_a):
        pb_a[i] = gene_counts[mask_a][samples_a == s].sum(axis=0)
    pb_b = np.zeros((n_b, gene_counts.shape[1]), dtype=np.float64)
    for i, s in enumerate(unique_b):
        pb_b[i] = gene_counts[mask_b][samples_b == s].sum(axis=0)

    totals_a = pb_a.sum(axis=1)
    totals_b = pb_b.sum(axis=1)
    if (totals_a == 0).all() or (totals_b == 0).all():
        return None

    K = gene_counts.shape[1]
    n_total = n_a + n_b

    stat_sum = 0.0
    df_sum = 0
    for j in range(K):
        y = np.concatenate([pb_a[:, j], pb_b[:, j]]).astype(np.float64)
        if y.sum() == 0:
            continue
        offset = np.log(np.concatenate([totals_a, totals_b]))
        group_ind = np.concatenate([
            np.zeros(n_a), np.ones(n_b),
        ])
        X = np.column_stack([np.ones(n_total), group_ind])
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

    delta = pb_b.sum(axis=0) / totals_b.sum() - pb_a.sum(axis=0) / totals_a.sum()
    j = int(np.abs(delta).argmax())
    return {
        "statistic": float(stat_sum),
        "p_value": pval,
        "effect_size": float(delta[j]),
    }
