"""Splicing variability — per-feature overdispersion testing.

For each (feature, group) the function runs a likelihood-ratio test
of the null "isoform composition is a simple Multinomial draw"
against the alternative "Dirichlet-Multinomial with biological
overdispersion".
Per-feature classification then aggregates the per-group calls into a
single label. The four classes below are **scLR's own vocabulary**, not
a published scheme — MARVEL's modality labels and SCOTCH's DTU output
answer different questions, so there is no upstream set to match:

==========================  ==========================================
Class                       Meaning
==========================  ==========================================
``overdispersed_global``    Significant DM-LRT in ≥ 50 % of groups *and*
                            mean ρ across converged groups > 0.1.
``overdispersed_contextual``Significant in some groups (0 < % < 50).
``sampling_like``           Not significant in any group.
``untestable``              No converged per-group fit: either every DM
                            fit failed to converge, or no group cleared
                            the coverage floor at all. Such rows are
                            excluded from BH-FDR and get a NaN p_adj.
==========================  ==========================================

Storage: the feature axis is gene (the LRT pools transcripts per
gene), so results land on the **gene** modality even though counts come
from transcript. Per-feature summary columns are mirrored onto
``gene.var`` for convenient downstream filtering.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd

from sclr._resolvers import (
    mirror_feature_summary,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._usage import gene_passes_coordination_filter
from sclr._stats._models import dm_lrt_overdispersion
from sclr._stats._testing import bh_fdr
from lrdata import LongData


__all__ = ["splicing_variability"]


_ACCEPTED_CLASSES = (
    "overdispersed_global",
    "overdispersed_contextual",
    "sampling_like",
    "untestable",
)

# Column order *and* dtype of the per_feature_group table, so the
# no-result case is schema-identical to a populated one.
_PER_FEATURE_GROUP_DTYPES = {
    "feature_id": object,
    "group": object,
    "rho": np.float64,
    "statistic": np.float64,
    "p_value": np.float64,
    "p_adj": np.float64,
    "n_cells": np.int64,
    "n_active_transcripts": np.int64,
    "converged": bool,
    "significant": bool,
}

# ``overdispersed_global`` thresholds, per the module docstring.
_SIG_MAJORITY_THRESH = 0.5
_RHO_MEAN_THRESH = 0.1


def _classify_features(
    per_df: pd.DataFrame, tested_features: list[str]
) -> pd.DataFrame:
    """Aggregate the per-(feature, group) rows into one 4-class label each.

    Every id in ``tested_features`` gets a row, in that order — features
    whose every group failed to converge (or produced no test at all)
    land in ``untestable`` rather than vanishing. ``rho_mean`` /
    ``rho_max`` / ``score`` are computed over the **converged** groups
    only.
    """
    idx = pd.Index(tested_features, name="feature_id")
    n_tested = (
        per_df.groupby("feature_id", sort=False).size()
        .reindex(idx, fill_value=0).to_numpy()
    )
    conv = per_df[per_df["converged"].to_numpy(dtype=bool)]
    grouped = conv.groupby("feature_id", sort=False)
    n_conv = grouped.size().reindex(idx, fill_value=0).to_numpy()
    n_sig = (
        grouped["significant"].sum().reindex(idx, fill_value=0)
        .to_numpy(dtype=np.int64)
    )
    rho_mean = grouped["rho"].mean().reindex(idx).to_numpy(dtype=np.float64)
    rho_max = grouped["rho"].max().reindex(idx).to_numpy(dtype=np.float64)

    testable = n_conv > 0
    sig_frac = np.divide(
        n_sig, n_conv, out=np.zeros(len(idx), dtype=np.float64), where=testable,
    )
    classification = np.where(
        ~testable,
        "untestable",
        np.where(
            (n_sig >= n_conv * _SIG_MAJORITY_THRESH) & (rho_mean > _RHO_MEAN_THRESH),
            "overdispersed_global",
            np.where(n_sig > 0, "overdispersed_contextual", "sampling_like"),
        ),
    )
    return pd.DataFrame(
        {
            "classification": pd.Categorical(
                classification, categories=list(_ACCEPTED_CLASSES),
            ),
            "rho_mean": np.where(testable, rho_mean, np.nan),
            "rho_max": np.where(testable, rho_max, np.nan),
            "n_sig_groups": np.where(testable, n_sig, 0).astype(np.int64),
            "n_tested_groups": n_tested.astype(np.int64),
            "n_converged_groups": n_conv.astype(np.int64),
            "score": np.where(testable, rho_mean * sig_frac, 0.0),
        },
        index=idx,
    )


def splicing_variability(
    ldata: LongData,
    groupby: str,
    *,
    on: Literal["transcript"] = "transcript",
    method: Literal["dm_lrt"] = "dm_lrt",
    counts_layer: Optional[str] = None,
    allow_fractional_counts: bool = False,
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
         :func:`sclr._stats._models.dm_lrt_overdispersion`.

    BH-FDR is computed only on converged tests (a converged-mask BH):
    unconverged rows have systematically biased LR statistics and would
    inflate the FDR denominator.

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
    allow_fractional_counts
        Accept non-integer counts. Off by default, so a layer that was
        normalised by mistake is caught rather than tested. Turn it on
        for EM output (oarfish / lr_kallisto ``em_counts``): the DM
        likelihood is defined on non-negative reals, so the LRT
        evaluates fractional counts exactly as intended.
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
        :func:`sclr._stats._usage.gene_passes_coordination_filter`.
    classify
        If True (default), aggregate per-group rows into per-feature
        labels using the 4-class scheme.
    key_added
        Result key under ``ldata.mod["gene"].uns``.
    copy
        Standard scLR semantics.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None``.

    Notes
    -----
    The payload is written to ``ldata.mod["gene"].uns[key_added]`` with
    two tables:

    - ``tables["per_feature_group"]`` — one row per tested (gene, group):
      ``feature_id, group, rho, statistic, p_value, p_adj, n_cells,
      n_active_transcripts, converged, significant``. ``p_adj`` is NaN
      for unconverged rows (they are excluded from the BH denominator).
    - ``tables["feature_classification"]`` — indexed by ``feature_id``,
      one row per gene in the tested universe **in tested order**:
      ``classification, rho_mean, rho_max, n_sig_groups,
      n_tested_groups, n_converged_groups, score``.

    When ``classify=True`` the first four classification columns are
    also mirrored onto ``gene.var`` as ``variability_classification``,
    ``variability_rho_mean``, ``variability_rho_max`` and
    ``variability_n_sig_groups``.

    ``summary`` reports the tested counts plus
    ``n_group_tests_skipped_low_cells`` and
    ``n_group_tests_skipped_degenerate`` — the (gene, group) cells that
    produced no test at all, so a gap in ``per_feature_group`` is never
    mistaken for a negative result.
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

    tx_ad = resolve_modality(ldata, "transcript")
    gene_ad = resolve_modality(ldata, "gene")
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.splicing_variability requires tx.var['gene_id']."
        )

    counts = resolve_counts_matrix(
        tx_ad, counts_layer, caller="tl.splicing_variability",
        require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts,
    )
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_obs_groups(ldata, groupby, modality="transcript").astype(str).to_numpy()

    groups = sorted(set(labels.tolist()) - {"nan", "<NA>"})
    if len(groups) < 1:
        raise ValueError(
            f"tl.splicing_variability: no non-NaN labels in column {groupby!r}."
        )

    if coordination_filter:
        tested_genes, _ = gene_passes_coordination_filter(
            tx_ad,
            counts_layer=counts_layer,
            gene_groups=gene_groups,
            **(coordination_filter_kwargs or {}),
        )
    else:
        tested_genes = list(gene_groups.keys())

    # Hoisted out of the per-gene loop: the label comparison is over all
    # cells and does not depend on the gene.
    group_masks = {g: labels == g for g in groups}

    per_rows: list[dict] = []
    n_skipped_low_cells = 0
    n_skipped_degenerate = 0
    for gene_id in tested_genes:
        gene_counts_all = counts[:, gene_groups[gene_id]]
        covered = gene_counts_all.sum(axis=1) >= min_total_count
        for g in groups:
            mask = group_masks[g] & covered
            if int(mask.sum()) < min_cells_per_group:
                n_skipped_low_cells += 1
                continue
            res = dm_lrt_overdispersion(
                gene_counts_all[mask], min_cells=min_cells_per_group
            )
            if res is None:
                # Fewer than 2 isoforms carry any count in this group.
                n_skipped_degenerate += 1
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
        per_df = per_df[list(_PER_FEATURE_GROUP_DTYPES)]
    else:
        per_df = pd.DataFrame({
            col: pd.Series(dtype=dt)
            for col, dt in _PER_FEATURE_GROUP_DTYPES.items()
        })

    tables: dict[str, pd.DataFrame] = {"per_feature_group": per_df}

    if classify:
        # Every tested gene gets a row — genes with no valid test become
        # "untestable" rather than silently missing from the universe.
        class_df = _classify_features(per_df, tested_genes)
        tables["feature_classification"] = class_df

        mirror_feature_summary(
            ldata,
            target_modality="gene",
            summary=class_df[[
                "classification", "rho_mean", "rho_max", "n_sig_groups",
            ]],
            columns=["classification", "rho_mean", "rho_max", "n_sig_groups"],
            prefix="variability",
        )

    summary = {
        "n_features_tested": int(len(tested_genes)),
        "n_feature_group_tests": int(len(per_df)),
        "n_significant_feature_group_tests": int(per_df["significant"].sum()),
        "n_group_tests_skipped_low_cells": n_skipped_low_cells,
        "n_group_tests_skipped_degenerate": n_skipped_degenerate,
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
            "allow_fractional_counts": allow_fractional_counts,
        },
        tables=tables,
        source_modality="transcript",
        feature_axis="gene",
        summary=summary,
    )
    return ldata if copy else None
