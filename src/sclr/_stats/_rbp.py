"""RBP-target correlation primitives shared by the three target modes of
:func:`sclr.tl.rbp_association`.

Two routines:

- :func:`rbp_target_correlation` — for ``target ∈ {module, feature}``.
  Per-(target, RBP) Spearman correlation aggregated across clusters via
  Fisher-Z combination, with a per-cluster ``min_cells_per_group``
  floor.
- :func:`rbp_differential_correlation` — for ``target='differential_feature'``.
  Per-(target, RBP) Spearman in group A and group B independently,
  plus the difference, plus a Mann-Whitney U on RBP expression itself.

Neither function makes any causal claim. Outputs use the words
``association``, ``correlation``, ``delta_*`` — never ``driver`` or
``regulator``.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from sclr._stats._correlation import fisher_z_combine


__all__ = [
    "rbp_target_correlation",
    "rbp_differential_correlation",
]


def rbp_target_correlation(
    *,
    target_matrix: pd.DataFrame,
    expression_matrix: pd.DataFrame,
    cluster_labels: Optional[pd.Series],
    min_cells_per_group: int = 20,
    target_type: str = "module",
    target_modality: str = "gene",
    expression_modality: str = "gene",
) -> pd.DataFrame:
    """Per-(target, RBP) correlation aggregated across clusters.

    Parameters
    ----------
    target_matrix
        ``cells × targets`` (e.g. cells × modules — per-cell mean
        dominant-fraction over module genes; or cells × features —
        per-cell dominant-tx fraction per gene). Index = cell ids.
    expression_matrix
        ``cells × rbps``. Index = cell ids. Cells with zero expression
        for a given RBP are dropped per-correlation (dropout cells
        shouldn't anchor a Spearman).
    cluster_labels
        Per-cell cluster label (or None ⇒ no aggregation, single
        global correlation per (target, RBP)).
    min_cells_per_group
        Per-cluster floor.
    target_type / target_modality / expression_modality
        Metadata columns mirrored into the output for downstream
        introspection.

    Returns
    -------
    pandas.DataFrame
        Long-form with columns ``[target_id, target_type, target_modality,
        rbp, spearman_r, p_value, n_cells, n_groups_used,
        expression_modality]``.
    """
    common = target_matrix.index.intersection(expression_matrix.index)
    if len(common) < min_cells_per_group:
        return pd.DataFrame(columns=[
            "target_id", "target_type", "target_modality", "rbp",
            "spearman_r", "p_value", "n_cells",
            "n_groups_used", "expression_modality",
        ])
    T = target_matrix.loc[common]
    E = expression_matrix.loc[common]
    if cluster_labels is None:
        cl = pd.Series("all", index=common, name="cluster").astype(str)
    else:
        cl = cluster_labels.reindex(common).astype(str)
    clusters = sorted(
        cl.dropna().unique(), key=lambda x: int(x) if str(x).isdigit() else x
    )

    rows = []
    target_ids = list(T.columns)
    rbp_ids = list(E.columns)
    for t_id in target_ids:
        tvec = T[t_id].to_numpy(dtype=np.float64)
        tvalid = ~np.isnan(tvec)
        if int(tvalid.sum()) < min_cells_per_group:
            continue
        for rbp in rbp_ids:
            evec = E[rbp].to_numpy(dtype=np.float64)
            rs_per_cl = []
            ns_per_cl = []
            for c in clusters:
                cl_mask = (cl == str(c)).to_numpy() & tvalid & (evec > 0)
                n_cl = int(cl_mask.sum())
                if n_cl < min_cells_per_group:
                    continue
                r_cl, _ = spearmanr(tvec[cl_mask], evec[cl_mask])
                if not np.isnan(r_cl):
                    rs_per_cl.append(float(r_cl))
                    ns_per_cl.append(n_cl)
            if not rs_per_cl:
                continue
            r_comb, p_comb, n_used = fisher_z_combine(
                rs_per_cl, ns_per_cl, min_n=min_cells_per_group
            )
            if np.isnan(r_comb):
                continue
            rows.append({
                "target_id": t_id,
                "target_type": target_type,
                "target_modality": target_modality,
                "rbp": rbp,
                "spearman_r": r_comb,
                "p_value": p_comb,
                "n_cells": int(sum(ns_per_cl)),
                "n_groups_used": int(n_used),
                "expression_modality": expression_modality,
            })
    return pd.DataFrame(rows)


def rbp_differential_correlation(
    *,
    target_matrix: pd.DataFrame,
    expression_matrix: pd.DataFrame,
    condition_labels: pd.Series,
    group_a: str,
    group_b: str,
    min_cells_per_group: int = 20,
    target_type: str = "differential_feature",
    target_modality: str = "gene",
    expression_modality: str = "gene",
) -> pd.DataFrame:
    """Per-(target, RBP) condition-stratified correlation comparison.

    For each (target, RBP) pair, computes a Spearman correlation
    independently in cells of ``group_a`` and ``group_b``. Reports the
    difference ``r_diff = r_b − r_a`` and Mann-Whitney U on RBP
    expression itself, to flag whether any apparent rewiring is
    confounded by an expression shift.

    Returns
    -------
    pandas.DataFrame
        Long-form with columns ``[target_id, target_type, target_modality,
        rbp, r_a, r_b, r_diff, p_a, p_b, screen_p, n_a, n_b,
        mean_expr_a, mean_expr_b, delta_expr, wilcoxon_pvalue,
        expression_modality]``.
    """
    common = (
        target_matrix.index
        .intersection(expression_matrix.index)
        .intersection(condition_labels.dropna().index)
    )
    if len(common) < 2 * min_cells_per_group:
        return pd.DataFrame()

    cond = condition_labels.loc[common].astype(str)
    T = target_matrix.loc[common]
    E = expression_matrix.loc[common]
    mask_a = (cond == str(group_a)).to_numpy()
    mask_b = (cond == str(group_b)).to_numpy()
    if int(mask_a.sum()) < min_cells_per_group or int(mask_b.sum()) < min_cells_per_group:
        return pd.DataFrame()

    rows = []
    for t_id in T.columns:
        tvec = T[t_id].to_numpy(dtype=np.float64)
        tvalid = ~np.isnan(tvec)
        if int(tvalid.sum()) < 2 * min_cells_per_group:
            continue
        for rbp in E.columns:
            evec = E[rbp].to_numpy(dtype=np.float64)
            m_a = mask_a & tvalid & (evec > 0)
            m_b = mask_b & tvalid & (evec > 0)
            n_a = int(m_a.sum())
            n_b = int(m_b.sum())
            if n_a < min_cells_per_group or n_b < min_cells_per_group:
                continue
            r_a, p_a = spearmanr(tvec[m_a], evec[m_a])
            r_b, p_b = spearmanr(tvec[m_b], evec[m_b])
            if np.isnan(r_a) or np.isnan(r_b):
                continue
            mean_a = float(evec[mask_a].mean())
            mean_b = float(evec[mask_b].mean())
            xa, xb = evec[mask_a], evec[mask_b]
            if (
                len(xa) > 0 and len(xb) > 0
                and not (xa.min() == xa.max() == xb.min() == xb.max())
            ):
                _, w_pv = mannwhitneyu(xa, xb, alternative="two-sided")
            else:
                w_pv = float("nan")
            rows.append({
                "target_id": t_id,
                "target_type": target_type,
                "target_modality": target_modality,
                "rbp": rbp,
                "r_a": float(r_a),
                "r_b": float(r_b),
                "r_diff": float(r_b - r_a),
                "p_a": float(p_a),
                "p_b": float(p_b),
                "screen_p": float(min(p_a, p_b)),
                "n_a": n_a,
                "n_b": n_b,
                "mean_expr_a": mean_a,
                "mean_expr_b": mean_b,
                "delta_expr": float(mean_b - mean_a),
                "wilcoxon_pvalue": float(w_pv),
                "expression_modality": expression_modality,
            })
    return pd.DataFrame(rows)
