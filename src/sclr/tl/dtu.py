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

``beta_binomial`` and ``pseudobulk_glm`` sum per-transcript statistics,
and a transcript whose fit does not converge is dropped from both the
statistic and the degrees of freedom. The surviving count is reported
as ``n_transcripts_tested`` so that silent shrinkage is visible.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.special import chdtrc
from scipy.stats import chi2
from statsmodels.api import GLM, families
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._models import bb_lrt_pooled_vs_split
from sclr._stats._models import dm_lrt_pooled_vs_split
from sclr._stats._testing import apply_bh_per_pair
from lrdata import LongData

DTUMethod = Literal[
    "chi2", "beta_binomial", "dirichlet_multinomial", "pseudobulk_glm"
]

_METHODS = ("chi2", "beta_binomial", "dirichlet_multinomial", "pseudobulk_glm")

# Methods whose likelihood is only defined on counts. chi² is deliberately
# relaxed so it stays usable as an exploratory screen on smoothed layers.
_COUNT_METHODS = frozenset(
    {"dirichlet_multinomial", "beta_binomial", "pseudobulk_glm"}
)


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
    allow_fractional_counts: bool = False,
    n_jobs: int = 1,
    key_added: str = "dtu",
    copy: bool = False,
) -> Optional[LongData]:
    """Differential transcript usage between groups.

    Parameters
    ----------
    ldata
        Target container with a ``transcript`` modality; results are
        written to ``mod['gene'].uns``.
    groupby
        Column in ``ldata.mod["gene"].obs`` providing cell group labels.
        Labels are compared as strings, so integer / categorical cluster
        ids work.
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
    n_jobs
        Worker processes for the per-gene likelihood fits
        (``dirichlet_multinomial``, ``beta_binomial``, ``pseudobulk_glm``;
        joblib, contiguous gene chunks). ``1`` (default) runs in-process;
        ``chi2`` is a closed form and never forks. The result is identical
        for any ``n_jobs``.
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
    allow_fractional_counts
        Accept non-integer counts. The count methods
        (``dirichlet_multinomial``, ``beta_binomial``, ``pseudobulk_glm``)
        otherwise require whole counts, which is what catches a layer that
        was normalised or log1p'd by mistake. Set this only when the input
        really is EM output (oarfish / lr_kallisto ``em_counts``), whose
        fractions come from splitting a multi-mapping read: the
        Dirichlet-Multinomial and Beta-Binomial likelihoods are defined on
        non-negative reals, so they evaluate exactly as intended there.
        Ignored by ``method='chi2'``, which never checked.
    key_added
        Key under which results are written: ``ldata.mod["gene"].uns[key_added]``.
    copy
        Standard semantics.

    Results
    -------
    Written as the canonical payload under
    ``ldata.mod["gene"].uns[key_added]`` — ``params``,
    ``source_modality``, ``feature_axis``, ``summary`` and
    ``tables['results']`` (also mirrored at ``[key_added]['results']``).

    ``results`` is indexed by ``(gene_id, group_a, group_b)`` with columns
    ``statistic, p_value, p_adj, effect_size, n_transcripts`` plus, per
    method:

    * ``dirichlet_multinomial`` — ``p_transcript_min`` (smallest
      per-transcript p, Bonferroni-adjusted within the gene) and
      ``n_active_isoforms``;
    * ``beta_binomial`` / ``pseudobulk_glm`` — ``n_transcripts_tested``,
      the number of transcripts that actually contributed to the summed
      statistic.

    ``effect_size`` is the signed Δπ for the transcript with the largest
    absolute change between ``group_a`` and ``group_b`` (positive = the
    transcript's proportion is higher in ``group_b``).
    """
    if copy:
        ldata = ldata.copy()

    if "transcript" not in ldata.mod:
        raise ValueError("tl.dtu requires modality 'transcript'.")
    tx_ad = ldata.mod["transcript"]

    if groupby not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"tl.dtu: groupby={groupby!r} not in gene.obs.columns."
        )
    if method not in _METHODS:
        raise ValueError(
            f"tl.dtu: method={method!r}; expected one of {list(_METHODS)}."
        )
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

    X_dense = resolve_counts_matrix(
        tx_ad, layer,
        caller="tl.dtu",
        require_nonnegative_int=method in _COUNT_METHODS,
        allow_fractional=allow_fractional_counts,
    )

    groups = resolve_group_labels(
        ldata, groupby, caller="tl.dtu", modality="transcript",
    )
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValueError(
            f"tl.dtu: need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference=reference)
    masks = {g: groups == g for g in group_labels}

    sample_labels: Optional[np.ndarray] = None
    if method == "pseudobulk_glm":
        if sample not in gene_modality(ldata).obs.columns:
            raise ValueError(
                f"tl.dtu: sample={sample!r} not in gene.obs.columns."
            )
        sample_labels = resolve_group_labels(
        ldata, sample, caller="tl.dtu", modality="transcript",
    )

    gene_to_idx = resolve_gene_groups(tx_ad)
    col_total = X_dense.sum(axis=0)
    # chi² only ever needs per-group column sums, so pool the whole matrix
    # once instead of re-slicing it for every (gene, pair).
    col_sums = (
        {g: X_dense[m].sum(axis=0) for g, m in masks.items()}
        if method == "chi2" else {}
    )
    dm_kwargs = (
        {"rare_isoform_threshold": rare_isoform_threshold,
         "min_reads_per_group": min_reads_per_group}
        if method == "dirichlet_multinomial" else {}
    )

    gene_items = [
        (gene, idx) for gene, idx in gene_to_idx.items()
        if len(idx) >= min_isoforms_per_gene
        and col_total[idx].sum() >= min_gene_total
    ]

    def _rows_for(items: list[tuple[str, np.ndarray]]) -> list[dict]:
        out: list[dict] = []
        for gene, idx in items:
            gene_counts = None if method == "chi2" else X_dense[:, idx]
            for g_a, g_b in pairs:
                if method == "chi2":
                    row = _chi2_from_totals(col_sums[g_a][idx], col_sums[g_b][idx])
                elif method == "pseudobulk_glm":
                    row = _dtu_pseudobulk_glm(
                        gene_counts, masks[g_a], masks[g_b], sample_labels,
                    )
                elif method == "beta_binomial":
                    row = _dtu_beta_binomial(gene_counts, masks[g_a], masks[g_b])
                else:
                    row = _dtu_dirichlet_multinomial(
                        gene_counts, masks[g_a], masks[g_b], **dm_kwargs,
                    )
                if row is None:
                    continue
                row["gene_id"] = gene
                row["group_a"] = g_a
                row["group_b"] = g_b
                row["n_transcripts"] = int(len(idx))
                out.append(row)
        return out

    if n_jobs > 1 and method != "chi2" and len(gene_items) > 1:
        # Contiguous chunks keep the row order of the serial loop; joblib
        # memmaps the dense count matrix rather than pickling it per task.
        from joblib import Parallel, delayed

        n_chunks = min(n_jobs * 4, len(gene_items))
        bounds = np.linspace(0, len(gene_items), n_chunks + 1).astype(int)
        chunks = [gene_items[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        rows: list[dict] = [
            row
            for part in Parallel(n_jobs=n_jobs)(delayed(_rows_for)(c) for c in chunks)
            for row in part
        ]
    else:
        rows = _rows_for(gene_items)

    out_cols = ["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]
    if method == "dirichlet_multinomial":
        out_cols += ["p_transcript_min", "n_active_isoforms"]
    elif method in ("beta_binomial", "pseudobulk_glm"):
        out_cols += ["n_transcripts_tested"]
    if rows:
        df = (
            pd.DataFrame(rows)
            .pipe(apply_bh_per_pair, p_col="p_value")
            .set_index(["gene_id", "group_a", "group_b"])[out_cols]
        )
    else:
        df = pd.DataFrame(columns=out_cols)
        df.index = pd.MultiIndex.from_tuples(
            [], names=["gene_id", "group_a", "group_b"],
        )

    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "layer": layer,
            "sample": sample,
            "min_gene_total": min_gene_total,
            "min_isoforms_per_gene": min_isoforms_per_gene,
            "rare_isoform_threshold": rare_isoform_threshold,
            "min_reads_per_group": min_reads_per_group,
            "allow_fractional_counts": allow_fractional_counts,
            "n_jobs": n_jobs,
        },
        tables={"results": df},
        source_modality="transcript",
        feature_axis="gene",
        summary={"n_rows": int(len(df)), "n_pairs": len(pairs)},
    )
    return ldata if copy else None




# ---------------------------------------------------------------------------
# method: chi2
# ---------------------------------------------------------------------------


def _chi2_from_totals(
    counts_a: np.ndarray, counts_b: np.ndarray
) -> Optional[dict]:
    """Pearson χ² on the 2 × K table of per-group pooled transcript counts.

    Term-for-term equivalent to :func:`scipy.stats.chi2_contingency`
    (``correction=True``, so Yates' continuity correction applies exactly
    when the table is 2 × 2), minus SciPy's per-call dispatch overhead —
    which dominates the runtime when the table is this small and the call
    count is (n_genes × n_pairs). ``None`` when a row or column is empty,
    i.e. the table carries no usable contrast.
    """
    table = np.vstack([counts_a, counts_b])
    row = table.sum(axis=1)
    col = table.sum(axis=0)
    if (row == 0).any() or (col == 0).any():
        return None
    dof = table.shape[1] - 1
    if dof == 0:
        stat, pval = 0.0, 1.0
    else:
        exp = np.outer(row, col) / row.sum()
        obs = table + np.clip(exp - table, -0.5, 0.5) if dof == 1 else table
        stat = float(((obs - exp) ** 2 / exp).sum())
        # chdtrc is the ufunc chi2.sf delegates to. At one call per
        # (gene, pair) the rv_continuous wrapper costs more than the test.
        pval = float(chdtrc(dof, stat))
    delta = counts_b / row[1] - counts_a / row[0]
    return {
        "statistic": stat,
        "p_value": pval,
        "effect_size": float(delta[int(np.abs(delta).argmax())]),
    }


def _dtu_chi2(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    """Cell-mask front-end for :func:`_chi2_from_totals`.

    Kept for :func:`sclr.tl.apa.apa_test`, which holds a (cells × sites)
    submatrix rather than pre-pooled per-group totals.
    """
    return _chi2_from_totals(
        gene_counts[mask_a].sum(axis=0), gene_counts[mask_b].sum(axis=0),
    )


# ---------------------------------------------------------------------------
# method: beta_binomial (per-transcript one-vs-rest, summed)
# ---------------------------------------------------------------------------


def _dtu_beta_binomial(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> Optional[dict]:
    """Per-transcript BB LRTs summed into one per-gene χ² statistic.

    Delegates the BB fit + LRT contribution to
    :func:`sclr._stats._models.bb_lrt_pooled_vs_split`; the
    statistic is the sum of LRT contributions across transcripts and the
    degrees of freedom equal 2 × the number of contributing transcripts
    (pooled: 2 params μ,ρ; split: 4 params μ_a,μ_b,ρ_a,ρ_b → 2 df each).
    """
    total_per_cell = gene_counts.sum(axis=1)
    if (total_per_cell == 0).all():
        return None
    counts_a, counts_b = gene_counts[mask_a], gene_counts[mask_b]
    total_a, total_b = total_per_cell[mask_a], total_per_cell[mask_b]

    stat_sum = 0.0
    n_tested = 0
    for j in range(gene_counts.shape[1]):
        contrib = bb_lrt_pooled_vs_split(
            counts_a[:, j], total_a, counts_b[:, j], total_b,
        )
        if contrib is None:
            continue
        stat_sum += contrib
        n_tested += 1
    if n_tested == 0 or not np.isfinite(stat_sum):
        return None

    sum_a, sum_b = counts_a.sum(axis=0), counts_b.sum(axis=0)
    delta = sum_b / sum_b.sum() - sum_a / sum_a.sum()
    return {
        "statistic": float(stat_sum),
        "p_value": float(chi2.sf(stat_sum, df=2 * n_tested)),
        "effect_size": float(delta[int(np.abs(delta).argmax())]),
        "n_transcripts_tested": n_tested,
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
    is BH-correctable across genes downstream), and
    ``n_active_isoforms`` (``K_post - 1``). ``None`` if either group
    fails the read floor.

    Uses the Minka fitter in ``sclr._stats._models``; SCOTCH uses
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
    keep = ((sum_a / total_a) >= rare_isoform_threshold) | (
        (sum_b / total_b) >= rare_isoform_threshold
    )
    if not keep.any():
        return None
    counts_a = np.hstack([
        counts_a_full[:, keep], counts_a_full[:, ~keep].sum(axis=1, keepdims=True),
    ])
    counts_b = np.hstack([
        counts_b_full[:, keep], counts_b_full[:, ~keep].sum(axis=1, keepdims=True),
    ])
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

    # Effect size: TU_diff at the largest-shift isoform, excluding the
    # trailing "other" column.
    alpha_a, alpha_b = res["alpha_a"], res["alpha_b"]
    TU_a = alpha_a / max(alpha_a.sum(), 1e-300)
    TU_b = alpha_b / max(alpha_b.sum(), 1e-300)
    TU_diff = np.abs(TU_a[: K_post - 1] - TU_b[: K_post - 1])
    if TU_diff.size == 0:
        effect = 0.0
    else:
        j = int(TU_diff.argmax())
        effect = float(TU_b[j] - TU_a[j])

    # Step 5: per-transcript DM-LRT on the 2-column [iso_i, sum(others)]
    # collapse, so df = 2. SCOTCH reads this collapsed test against the
    # whole matrix's df; that is deliberately not reproduced — see
    # tests/test_dtu_scotch_parity.py.
    p_transcript: list[float] = []
    if K_post > 2:
        for k in range(K_post - 1):  # skip the "other" column
            others = np.ones(K_post, dtype=bool)
            others[k] = False
            res_k = dm_lrt_pooled_vs_split(
                np.column_stack([counts_a[:, k], counts_a[:, others].sum(axis=1)]),
                np.column_stack([counts_b[:, k], counts_b[:, others].sum(axis=1)]),
            )
            p_transcript.append(
                float("nan") if res_k is None else float(res_k["p_value"])
            )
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
    model. Pseudobulks with no reads at this gene are dropped — their
    ``log(total)`` offset is undefined — and at least 2 informative
    samples must remain in each group, otherwise ``None``.
    """
    pb_a, totals_a = _pseudobulk(gene_counts, mask_a, sample_labels)
    pb_b, totals_b = _pseudobulk(gene_counts, mask_b, sample_labels)
    if totals_a.size < 2 or totals_b.size < 2:
        return None

    n_a, n_b = totals_a.size, totals_b.size
    offset = np.log(np.concatenate([totals_a, totals_b]))
    design = np.column_stack([
        np.ones(n_a + n_b), np.concatenate([np.zeros(n_a), np.ones(n_b)]),
    ])
    poisson = families.Poisson()

    stat_sum = 0.0
    n_tested = 0
    for j in range(gene_counts.shape[1]):
        y = np.concatenate([pb_a[:, j], pb_b[:, j]])
        if y.sum() == 0:
            continue
        try:
            res = GLM(y, design, family=poisson, offset=offset).fit()
        except (PerfectSeparationError, ValueError, np.linalg.LinAlgError):
            continue
        se = res.bse[1]
        if se > 0 and np.isfinite(se):
            stat_sum += (res.params[1] / se) ** 2
            n_tested += 1

    if n_tested == 0 or not np.isfinite(stat_sum):
        return None
    delta = pb_b.sum(axis=0) / totals_b.sum() - pb_a.sum(axis=0) / totals_a.sum()
    return {
        "statistic": float(stat_sum),
        "p_value": float(chi2.sf(stat_sum, df=n_tested)),
        "effect_size": float(delta[int(np.abs(delta).argmax())]),
        "n_transcripts_tested": n_tested,
    }


def _pseudobulk(
    gene_counts: np.ndarray, mask: np.ndarray, sample_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum a group's cells into one row per sample, dropping empty samples.

    Returns ``(pseudobulk_counts, per_sample_totals)`` with samples in
    sorted label order.
    """
    counts = gene_counts[mask]
    samples = sample_labels[mask]
    uniq = np.unique(samples)
    pb = np.vstack([counts[samples == s].sum(axis=0) for s in uniq]) \
        if uniq.size else np.zeros((0, gene_counts.shape[1]))
    totals = pb.sum(axis=1)
    informative = totals > 0
    return pb[informative], totals[informative]
