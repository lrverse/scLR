"""Differential transcript usage between cell groups.

Four per-gene tests of whether the within-gene transcript composition
differs between groups: Pearson χ² on pooled counts, summed per-transcript
beta-binomial LRTs, a Dirichlet-multinomial LRT (SCOTCH, Hu et al. 2024),
and a per-sample pseudobulk Poisson GLM.
"""

from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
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
from sclr._stats._models import bb_lrt_pooled_vs_split, dm_lrt_pooled_vs_split
from sclr._stats._testing import apply_bh_per_pair

DTUMethod = Literal[
    "chi2", "beta_binomial", "dirichlet_multinomial", "pseudobulk_glm"
]

_METHODS = ("chi2", "beta_binomial", "dirichlet_multinomial", "pseudobulk_glm")

# Methods whose likelihood is only defined on counts; chi² also accepts
# smoothed layers as an exploratory screen.
_COUNT_METHODS = frozenset(
    {"dirichlet_multinomial", "beta_binomial", "pseudobulk_glm"}
)


def dtu(  # noqa: PLR0913
    ldata: LongData,
    groupby: str,
    *,
    method: DTUMethod = "chi2",
    reference: str | None = None,
    layer: str | None = None,
    sample: str | None = None,
    min_gene_total: int = 20,
    min_isoforms_per_gene: int = 2,
    allow_fractional_counts: bool = False,
    n_jobs: int = 1,
    key_added: str = "dtu",
    copy: bool = False,
) -> LongData | None:
    """Differential transcript usage between groups.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality whose ``var['gene_id']``
        groups transcripts into genes.
    groupby
        Column of ``ldata.mod['gene'].obs`` with the cell group labels.
    method
        ``"chi2"`` — Pearson χ² on the (groups × transcripts) table of
        pooled counts. ``"beta_binomial"`` — per-transcript one-vs-rest
        beta-binomial LRTs summed per gene (χ², 2 df per transcript).
        ``"dirichlet_multinomial"`` — SCOTCH's DM LRT with rare-isoform
        pooling and a per-group read floor of 20. ``"pseudobulk_glm"`` —
        per-transcript Poisson GLM on (sample, group) pseudobulks with
        the gene total as offset; needs ``sample``.
    reference
        Compare every other group against this one; ``None`` tests all
        unordered pairs.
    layer
        Transcript layer holding counts; ``None`` reads ``.X``.
    sample
        Column of ``ldata.mod['gene'].obs`` naming biological replicates,
        required by ``"pseudobulk_glm"``.
    min_gene_total
        Skip genes with fewer summed counts than this.
    min_isoforms_per_gene
        Skip genes with fewer transcripts than this.
    allow_fractional_counts
        Accept non-integer counts (EM output) for the count-likelihood
        methods; ``"chi2"`` never checks.
    n_jobs
        Worker processes for the per-gene likelihood fits.
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH within each pair),
    ``effect_size`` (Δπ of the most-shifted transcript, the first of tied
    ones as two isoforms always are; positive = up in ``group_b``) and
    ``n_transcripts``, plus ``p_transcript_min`` /
    ``n_active_isoforms`` for ``"dirichlet_multinomial"`` and
    ``n_transcripts_tested`` for the summed methods.
    """
    if copy:
        ldata = ldata.copy()
    if method not in _METHODS:
        msg = f"method={method!r}; expected one of {list(_METHODS)}"
        raise ValueError(msg)
    if method == "pseudobulk_glm" and sample is None:
        msg = (
            "method='pseudobulk_glm' needs sample= naming biological "
            "replicates; one pseudobulk per group is a saturated model"
        )
        raise ValueError(msg)

    tx_ad = ldata.require("transcript")
    X_dense = resolve_counts_matrix(
        tx_ad, layer,
        require_nonnegative_int=method in _COUNT_METHODS,
        allow_fractional=allow_fractional_counts,
    )
    groups = resolve_group_labels(ldata, groupby, modality="transcript")
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        msg = f"need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}"
        raise ValueError(msg)
    pairs = resolve_group_pairs(group_labels, reference=reference)
    masks = {g: groups == g for g in group_labels}
    sample_labels = (
        resolve_group_labels(ldata, sample, modality="transcript")
        if method == "pseudobulk_glm" else None
    )

    gene_to_idx = resolve_gene_groups(tx_ad)
    col_total = X_dense.sum(axis=0)
    col_sums = (
        {g: X_dense[m].sum(axis=0) for g, m in masks.items()}
        if method == "chi2" else {}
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
                        gene_counts, masks[g_a], masks[g_b],
                    )
                if row is None:
                    continue
                row.update(gene_id=gene, group_a=g_a, group_b=g_b,
                           n_transcripts=len(idx))
                out.append(row)
        return out

    if n_jobs > 1 and method != "chi2" and len(gene_items) > 1:
        # Contiguous chunks keep the serial row order; joblib memmaps the
        # dense matrix instead of pickling it per task.
        from joblib import Parallel, delayed

        n_chunks = min(n_jobs * 4, len(gene_items))
        bounds = np.linspace(0, len(gene_items), n_chunks + 1).astype(int)
        chunks = [gene_items[a:b] for a, b in itertools.pairwise(bounds) if b > a]
        rows = [
            row
            for part in Parallel(n_jobs=n_jobs)(delayed(_rows_for)(c) for c in chunks)
            for row in part
        ]
    else:
        rows = _rows_for(gene_items)

    index_cols = ["gene_id", "group_a", "group_b"]
    out_cols = ["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]
    if method == "dirichlet_multinomial":
        out_cols += ["p_transcript_min", "n_active_isoforms"]
    elif method in ("beta_binomial", "pseudobulk_glm"):
        out_cols += ["n_transcripts_tested"]
    df = pd.DataFrame(rows, columns=index_cols + out_cols)
    df = apply_bh_per_pair(df, p_col="p_value").set_index(index_cols)[out_cols]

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
            "allow_fractional_counts": allow_fractional_counts,
            "n_jobs": n_jobs,
        },
        tables={"results": df},
    )
    return ldata if copy else None


def _most_shifted(delta: np.ndarray) -> int:
    """Index of the largest |Δπ|; ties within rounding, as two isoforms always are, go to the first."""
    magnitude = np.abs(delta)
    return int(np.flatnonzero(magnitude >= magnitude.max() - 1e-12)[0])


# ---------------------------------------------------------------------------
# method: chi2
# ---------------------------------------------------------------------------


def _chi2_from_totals(
    counts_a: np.ndarray, counts_b: np.ndarray
) -> dict | None:
    """Pearson χ² on the 2 × K table of per-group pooled counts.

    Term-for-term :func:`scipy.stats.chi2_contingency` with
    ``correction=True`` (Yates on 2 × 2), without its per-call dispatch
    overhead. ``None`` when a row or column of the table is empty.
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
        pval = float(chdtrc(dof, stat))
    delta = counts_b / row[1] - counts_a / row[0]
    return {
        "statistic": stat,
        "p_value": pval,
        "effect_size": float(delta[_most_shifted(delta)]),
    }


# ---------------------------------------------------------------------------
# method: beta_binomial (per-transcript one-vs-rest, summed)
# ---------------------------------------------------------------------------


def _dtu_beta_binomial(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray
) -> dict | None:
    """Per-transcript BB LRTs summed into one per-gene χ² statistic.

    Each contributing transcript adds 2 df (pooled μ, ρ vs split
    μ_a, μ_b, ρ_a, ρ_b); transcripts whose fit fails are dropped from
    both the statistic and the df, and ``n_transcripts_tested`` reports
    how many remain.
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
        "effect_size": float(delta[_most_shifted(delta)]),
        "n_transcripts_tested": n_tested,
    }


# ---------------------------------------------------------------------------
# method: dirichlet_multinomial (LR test of shared vs per-group alpha)
# ---------------------------------------------------------------------------


#: SCOTCH ``LRT_test`` constants: isoforms below this share of either
#: group's reads are pooled into ``other``, and each group keeps at least
#: this many reads after pooling.
_RARE_ISOFORM_THRESHOLD = 0.05
_MIN_READS_PER_GROUP = 20


def _dtu_dirichlet_multinomial(
    gene_counts: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray,
) -> dict | None:
    """SCOTCH ``LRT_test`` (Hu et al. 2024, ``WGLab/SCOTCH``).

    Every DM is fitted to its maximum likelihood
    (:func:`sclr._stats._models.fit_dm`), where SCOTCH's ``optim`` call
    can stop short of it. Isoforms below ``_RARE_ISOFORM_THRESHOLD`` of
    either group's reads are pooled into an ``other`` column, each group must keep
    ``_MIN_READS_PER_GROUP`` reads, zero-row cells are dropped, and the
    gene-level DM LRT uses χ² with ``K_post`` df. ``p_transcript_min`` is
    the smallest per-isoform ``[iso_i, rest]`` LRT p-value (2 df,
    Bonferroni over the ``K_post − 1`` isoforms); ``effect_size`` is the
    Δ of fitted usage at the most-shifted isoform.
    """
    counts_a_full = gene_counts[mask_a].astype(np.float64)
    counts_b_full = gene_counts[mask_b].astype(np.float64)
    sum_a = counts_a_full.sum(axis=0)
    sum_b = counts_b_full.sum(axis=0)
    total_a = float(sum_a.sum())
    total_b = float(sum_b.sum())
    if total_a < _MIN_READS_PER_GROUP or total_b < _MIN_READS_PER_GROUP:
        return None

    keep = ((sum_a / total_a) >= _RARE_ISOFORM_THRESHOLD) | (
        (sum_b / total_b) >= _RARE_ISOFORM_THRESHOLD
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

    counts_a = counts_a[counts_a.sum(axis=1) > 0]
    counts_b = counts_b[counts_b.sum(axis=1) > 0]
    if counts_a.sum() < _MIN_READS_PER_GROUP or counts_b.sum() < _MIN_READS_PER_GROUP:
        return None

    res = dm_lrt_pooled_vs_split(counts_a, counts_b)
    if res is None:
        return None
    stat_gene = res["statistic"]
    p_gene = float(chi2.sf(stat_gene, df=K_post))

    delta = (res["pi_b"] - res["pi_a"])[: K_post - 1]
    effect = float(delta[_most_shifted(delta)]) if delta.size else 0.0

    p_transcript: list[float] = []
    if K_post > 2:
        for k in range(K_post - 1):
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
        p_transcript = [p_gene]

    finite_pt = [p for p in p_transcript if not np.isnan(p)]
    p_transcript_min = float(min(finite_pt)) if finite_pt else float("nan")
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
) -> dict | None:
    """Per-transcript Poisson GLM on (sample, group) pseudobulks.

    Pseudobulks with no reads at the gene are dropped (their log-total
    offset is undefined); each group needs at least two left, else
    ``None``. The per-transcript Wald statistics are summed (1 df each).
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
        "effect_size": float(delta[_most_shifted(delta)]),
        "n_transcripts_tested": n_tested,
    }


def _pseudobulk(
    gene_counts: np.ndarray, mask: np.ndarray, sample_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum a group's cells per sample (sorted labels), dropping empty samples."""
    counts = gene_counts[mask]
    samples = sample_labels[mask]
    uniq, codes = np.unique(samples, return_inverse=True)
    pb = np.zeros((uniq.size, gene_counts.shape[1]))
    np.add.at(pb, codes, counts)
    totals = pb.sum(axis=1)
    informative = totals > 0
    return pb[informative], totals[informative]
