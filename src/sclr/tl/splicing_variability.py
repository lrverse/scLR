"""Splicing variability — per-feature overdispersion testing.

For each (feature, group) the function runs a likelihood-ratio test
of the null "isoform composition is a simple Multinomial draw"
against the alternative "Dirichlet-Multinomial with biological
overdispersion".
Per-feature classification then aggregates the per-group calls into a
single label from the canonical four-class set:

==========================  ==========================================
Class                       Meaning
==========================  ==========================================
``overdispersed_global``    Significant DM-LRT in ≥ 50 % of groups *and*
                            mean ρ across converged groups > 0.1.
``overdispersed_contextual``Significant in some groups (0 < % < 50).
``sampling_like``           Not significant in any group.
``untestable``              Every per-group DM fit failed to converge —
                            the test result is unreliable, so the
                            feature is excluded from BH-FDR and gets a
                            NaN p_adj.
==========================  ==========================================

Storage (addon §2.4): the feature axis is gene (the LRT pools
transcripts per gene), so results land on the **gene** modality even
though counts come from transcript. Per-feature summary columns are
mirrored onto ``gene.var`` for convenient downstream filtering.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np
import pandas as pd

from sclr._constants import EVENT, GENE, TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr._resolvers import (
    mirror_feature_summary,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._coverage import gene_passes_coordination_filter
from sclr._stats._dm import dm_lrt_overdispersion
from sclr._stats._fdr import bh_fdr
from sclr.core.longdata import LongData


__all__ = ["splicing_variability"]


_ACCEPTED_CLASSES = (
    "overdispersed_global",
    "overdispersed_contextual",
    "sampling_like",
    "untestable",
)


def _classify_one_feature(
    sub: pd.DataFrame,
    *,
    sig_majority_thresh: float = 0.5,
    rho_mean_thresh: float = 0.1,
) -> dict:
    """Aggregate per-(group) rows for one feature into a 4-class label.

    Parameters
    ----------
    sub
        Rows belonging to one feature; columns include
        ``converged`` (bool), ``significant`` (bool), ``rho`` (float).
    sig_majority_thresh
        Fraction of converged groups that must be significant for the
        ``overdispersed_global`` label (default 0.5).
    rho_mean_thresh
        Mean-ρ-across-converged-groups floor for ``overdispersed_global``.
    """
    n_total = int(len(sub))
    conv = sub[sub["converged"]]
    n_conv = int(len(conv))
    if n_conv == 0:
        return {
            "classification": "untestable",
            "rho_mean": float("nan"),
            "rho_max": float("nan"),
            "n_sig_groups": 0,
            "n_tested_groups": n_total,
            "n_converged_groups": 0,
            "score": 0.0,
        }
    n_sig = int(conv["significant"].sum())
    rho_mean = float(conv["rho"].mean())
    rho_max = float(conv["rho"].max())
    if n_sig >= n_conv * sig_majority_thresh and rho_mean > rho_mean_thresh:
        cls = "overdispersed_global"
    elif n_sig > 0:
        cls = "overdispersed_contextual"
    else:
        cls = "sampling_like"
    return {
        "classification": cls,
        "rho_mean": rho_mean,
        "rho_max": rho_max,
        "n_sig_groups": n_sig,
        "n_tested_groups": n_total,
        "n_converged_groups": n_conv,
        "score": rho_mean * (n_sig / n_conv),
    }


def splicing_variability(
    ldata: LongData,
    groupby: str,
    *,
    on: Literal["transcript"] = "transcript",
    method: Literal["dm_lrt"] = "dm_lrt",
    counts_layer: Optional[str] = None,
    min_total_count: int = 3,
    min_cells_per_group: int = 10,
    fdr_threshold: float = 0.05,
    coordination_filter: bool = True,
    coordination_filter_kwargs: Optional[dict] = None,
    classify: bool = True,
    key_added: str = "splicing_variability",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene over-dispersion testing of isoform composition.

    For each gene × group:
      1. Restrict to cells with per-gene total ≥ ``min_total_count``.
      2. Require ≥ ``min_cells_per_group`` such cells and ≥ 2 active
         isoforms.
      3. Fit DM (Minka) and run the LRT against Multinomial via
         :func:`sclr._stats._dm.dm_lrt_overdispersion`.

    BH-FDR is computed only on converged tests (a converged-mask BH —
    addon §2.3): unconverged rows have systematically biased LR
    statistics and would inflate the FDR denominator.

    Per-gene classification produces one of the four canonical labels
    in :data:`_ACCEPTED_CLASSES`.

    Parameters
    ----------
    ldata
        Container with ``transcript`` modality and ``tx.var['gene_id']``.
    groupby
        Per-cell group column resolved via
        :func:`sclr._resolvers.resolve_obs_groups`.
    on
        Currently only ``"transcript"`` is implemented; reserved for
        ``"event"`` extension (beta-binomial LRT per event).
    method
        Currently only ``"dm_lrt"``.
    counts_layer
        ``None`` (default) reads ``tx.X``; a string reads
        ``tx.layers[counts_layer]``. Validated as count-like.
    min_total_count, min_cells_per_group, fdr_threshold
        Cascade thresholds documented above.
    coordination_filter
        If True (default), restrict tested features to those passing
        the same coverage cascade used by
        :func:`tl.coordinated_splicing` candidate selection. This keeps
        the downstream coordination ranking honest (a gene with too few
        cells produces an unreliable ρ that downstream coordination
        ranking would otherwise pick up).
    coordination_filter_kwargs
        Optional overrides for the cascade thresholds; see
        :func:`sclr._stats._coverage.gene_passes_coordination_filter`.
    classify
        If True (default), aggregate per-group rows into per-feature
        labels using the 4-class scheme.
    key_added
        Result key under ``ldata.gene.uns``.
    copy
        Standard scLR semantics.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None``.
    """
    if copy:
        ldata = ldata.copy()
    if on != "transcript":
        raise NotImplementedError(
            f"splicing_variability: on={on!r} not implemented yet. "
            "Use on='transcript' for the DM-LRT path."
        )
    if method != "dm_lrt":
        raise NotImplementedError(
            f"splicing_variability: method={method!r} not implemented yet."
        )

    tx_ad = resolve_modality(ldata, TRANSCRIPT)
    gene_ad = resolve_modality(ldata, GENE)
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "tl.splicing_variability requires tx.var['gene_id']."
        )

    counts = resolve_counts_matrix(
        tx_ad, counts_layer, caller="tl.splicing_variability",
        require_nonnegative_int=True,
    )
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_obs_groups(ldata, groupby, modality=TRANSCRIPT).astype(str).to_numpy()

    groups = sorted(set(labels.tolist()) - {"nan", "<NA>"})
    if len(groups) < 1:
        raise ValidationError(
            f"tl.splicing_variability: no non-NaN labels in column {groupby!r}."
        )

    if coordination_filter:
        kwargs = dict(coordination_filter_kwargs or {})
        kept, _ = gene_passes_coordination_filter(
            tx_ad,
            counts_layer=counts_layer,
            gene_groups=gene_groups,
            **kwargs,
        )
        tested_genes = kept
    else:
        tested_genes = list(gene_groups.keys())

    per_rows: list[dict] = []
    for gene_id in tested_genes:
        idx = gene_groups[gene_id]
        gene_counts_all = counts[:, idx]
        totals = gene_counts_all.sum(axis=1)
        for g in groups:
            mask = (labels == g) & (totals >= min_total_count)
            n_cells = int(mask.sum())
            if n_cells < min_cells_per_group:
                continue
            res = dm_lrt_overdispersion(
                gene_counts_all[mask], min_cells=min_cells_per_group
            )
            if res is None:
                continue
            per_rows.append({
                "feature_id": gene_id,
                "group": g,
                "rho": res["rho"],
                "statistic": res["statistic"],
                "p_value": res["p_value"],
                "n_cells": res["n_cells"],
                "n_active_transcripts": res["n_active_transcripts"],
                "converged": res["converged"],
            })

    if per_rows:
        per_df = pd.DataFrame(per_rows)
        # BH-FDR restricted to converged tests only.
        per_df["p_adj"] = bh_fdr(
            per_df["p_value"].to_numpy(),
            mask=per_df["converged"].to_numpy(dtype=bool),
        )
        per_df["significant"] = (
            per_df["converged"] & (per_df["p_adj"] < fdr_threshold)
        ).fillna(False)
        per_df = per_df[[
            "feature_id", "group", "rho", "statistic", "p_value",
            "p_adj", "n_cells", "n_active_transcripts", "converged",
            "significant",
        ]]
    else:
        per_df = pd.DataFrame(columns=[
            "feature_id", "group", "rho", "statistic", "p_value",
            "p_adj", "n_cells", "n_active_transcripts", "converged",
            "significant",
        ])

    tables: dict[str, pd.DataFrame] = {"per_feature_group": per_df}

    if classify:
        class_rows: list[dict] = []
        # Classify every gene that was tested (even those with 0 valid
        # tests, which become "untestable") so the feature_classification
        # table reflects the user's universe of interest.
        tested_set = set(tested_genes)
        seen_features = set(per_df["feature_id"].tolist()) if len(per_df) else set()
        for gene_id in tested_set:
            sub = per_df[per_df["feature_id"] == gene_id] if gene_id in seen_features else per_df.iloc[0:0]
            row = _classify_one_feature(sub)
            row["feature_id"] = gene_id
            class_rows.append(row)
        class_df = pd.DataFrame(class_rows).set_index("feature_id")
        class_df = class_df[[
            "classification", "rho_mean", "rho_max",
            "n_sig_groups", "n_tested_groups", "n_converged_groups", "score",
        ]]
        class_df["classification"] = pd.Categorical(
            class_df["classification"], categories=list(_ACCEPTED_CLASSES),
        )
        tables["feature_classification"] = class_df

        # Mirror selected per-feature summaries to gene.var
        mirror_feature_summary(
            ldata,
            target_modality=GENE,
            summary=class_df[[
                "classification", "rho_mean", "rho_max", "n_sig_groups",
            ]],
            columns=["classification", "rho_mean", "rho_max", "n_sig_groups"],
            prefix="variability",
        )

    summary = {
        "n_features_tested": int(len(tested_genes)),
        "n_feature_group_tests": int(len(per_df)),
        "n_significant_feature_group_tests": int(per_df["significant"].sum()) if len(per_df) else 0,
        "fdr_threshold": float(fdr_threshold),
    }
    if classify:
        for cls in _ACCEPTED_CLASSES:
            summary[f"n_features_{cls}"] = int((class_df["classification"] == cls).sum())

    write_uns_payload(
        gene_ad,
        key_added,
        params={
            "groupby": groupby,
            "on": on,
            "method": method,
            "counts_layer": counts_layer,
            "min_total_count": min_total_count,
            "min_cells_per_group": min_cells_per_group,
            "fdr_threshold": fdr_threshold,
            "coordination_filter": coordination_filter,
            "classify": classify,
        },
        tables=tables,
        source_modality="transcript",
        feature_axis="gene",
        summary=summary,
    )
    return ldata if copy else None
