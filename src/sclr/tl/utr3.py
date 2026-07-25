"""Differential 3' UTR length analysis.

Tests whether the per-cell, per-gene 3' UTR length differs between two
groups of cells. Uses the nonparametric Mann–Whitney *U* test (scipy,
no new dependencies).
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from lrdata import LongData

from sclr._resolvers import (
    resolve_modality,
    resolve_obs_groups,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair


__all__ = ["differential_utr3_length"]


_ID_COLUMNS = ["gene_id", "group_a", "group_b"]
_VALUE_COLUMNS = [
    "median_utr3_a", "median_utr3_b", "delta_utr3",
    "n_cells_a", "n_cells_b", "statistic", "p_value", "p_adj", "significant",
]


def differential_utr3_length(
    ldata: LongData,
    groupby: str,
    *,
    layer: str = "utr3_length",
    contrasts: Literal["pairwise", "one_vs_rest"] = "pairwise",
    reference: Optional[str] = None,
    min_cells_per_group: int = 5,
    min_delta: float = 0.0,
    key_added: str = "differential_utr3",
    copy: bool = False,
) -> Optional[LongData]:
    """Differential 3' UTR length between groups of cells.

    For each gene, tests whether the distribution of the per-cell 3' UTR
    length proxy (see :func:`sclr.pp.utr3_lengths`) differs between two
    groups via the Mann–Whitney *U* test. The effect size is the raw
    difference in medians (group A − group B) in nucleotides; a positive
    ``delta_utr3`` means group A uses a more distal polyA (longer 3' UTR).

    Parameters
    ----------
    ldata
        :class:`LongData` after :func:`sclr.pp.utr3_length_matrix`.
    groupby
        Cell-group column, resolved by
        :func:`sclr._resolvers.resolve_obs_groups` (``ldata.obs`` →
        ``mod["gene"].obs``).
    layer
        Layer in ``mod["gene"].layers`` holding the UTR3 matrix.
        Default ``"utr3_length"`` (written by
        :func:`sclr.pp.utr3_length_matrix`).
    contrasts
        ``"pairwise"`` (default) — all unordered pairs.
        ``"one_vs_rest"`` — compare ``reference`` against each other.
    reference
        Required when ``contrasts="one_vs_rest"``.
    min_cells_per_group
        Minimum number of cells with a finite UTR3 value in each group
        for the gene to be tested.
    min_delta
        Minimum absolute median UTR3 difference (nt) to consider
        biologically meaningful. Genes below this threshold are kept
        but ``significant`` is set to ``False`` regardless of *p*-value.
    key_added
        ``uns`` key in ``mod["gene"].uns`` where results land.
    copy
        When ``True``, return a copy of ``ldata``.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.

    Results
    -------
    ``ldata.mod["gene"].uns[key_added]`` is the canonical payload; its
    ``tables["results"]`` is indexed by ``(gene_id, group_a, group_b)``
    with columns ``median_utr3_a``, ``median_utr3_b``, ``delta_utr3``
    (= ``median_utr3_a − median_utr3_b``; positive ⇒ group A has the
    longer 3' UTR), ``n_cells_a``, ``n_cells_b``, ``statistic``,
    ``p_value``, ``p_adj`` (BH within each pair) and ``significant``
    (``p_adj < 0.05`` **and** ``|delta_utr3| >= min_delta``).

    A (gene, pair) is **omitted** from the table — not written as NaN —
    when either group has fewer than ``min_cells_per_group`` finite
    values, or when every observation on both sides is tied to a single
    value (Mann–Whitney has no discriminating information there). The
    two counts are reported in ``summary`` as
    ``n_skipped_min_cells`` / ``n_skipped_no_variance``, so an absent
    gene is never mistaken for a tested-and-null gene.

    Raises
    ------
    ValueError
        If the UTR3 layer is missing, ``groupby`` is not found, or
        ``min_cells_per_group`` < 1.
    """
    if copy:
        ldata = ldata.copy()

    if min_cells_per_group < 1:
        raise ValueError(
            f"tl.differential_utr3_length: min_cells_per_group must be "
            f">= 1; got {min_cells_per_group}."
        )
    if min_delta < 0:
        raise ValueError(
            f"tl.differential_utr3_length: min_delta must be >= 0; "
            f"got {min_delta}."
        )

    gene_ad = resolve_modality(ldata, "gene")

    if layer not in gene_ad.layers:
        raise ValueError(
            f"tl.differential_utr3_length: layer {layer!r} not in "
            f"gene.layers. Run sclr.pp.utr3_length_matrix() first."
        )
    utr3_mat = gene_ad.layers[layer]
    gene_ids = gene_ad.var_names.astype(str)

    # Stringify so integer / categorical-int groupby columns compare
    # correctly against the string group labels from resolve_group_pairs.
    labels = resolve_obs_groups(ldata, groupby, modality="gene").astype(str)
    pairs = resolve_group_pairs(labels, reference=reference, contrasts=contrasts)

    n_skipped_min_cells = 0
    n_skipped_no_variance = 0
    rows = []
    for group_a, group_b in pairs:
        mask_a = (labels == group_a).values
        mask_b = (labels == group_b).values
        for i, gene_id in enumerate(gene_ids):
            col = utr3_mat[:, i]
            vals_a = col[mask_a]
            vals_b = col[mask_b]
            vals_a = vals_a[np.isfinite(vals_a)]
            vals_b = vals_b[np.isfinite(vals_b)]
            if len(vals_a) < min_cells_per_group or len(vals_b) < min_cells_per_group:
                n_skipped_min_cells += 1
                continue
            # Mann-Whitney carries no information when every observation is
            # tied to a single value; skip only that degenerate case, don't
            # mask other errors.
            if np.ptp(np.concatenate([vals_a, vals_b])) == 0:
                n_skipped_no_variance += 1
                continue
            u_stat, p_value = mannwhitneyu(
                vals_a, vals_b, alternative="two-sided",
            )
            med_a = float(np.median(vals_a))
            med_b = float(np.median(vals_b))
            rows.append({
                "gene_id": gene_id,
                "group_a": group_a,
                "group_b": group_b,
                "median_utr3_a": med_a,
                "median_utr3_b": med_b,
                "delta_utr3": med_a - med_b,
                "n_cells_a": len(vals_a),
                "n_cells_b": len(vals_b),
                "statistic": float(u_stat),
                "p_value": float(p_value),
            })

    results = pd.DataFrame(
        rows,
        columns=_ID_COLUMNS
        + [c for c in _VALUE_COLUMNS if c not in ("p_adj", "significant")],
    )
    results = apply_bh_per_pair(results, p_col="p_value")
    results["significant"] = (
        (results["p_adj"] < 0.05) & (results["delta_utr3"].abs() >= min_delta)
    )
    results = results[_ID_COLUMNS + _VALUE_COLUMNS].set_index(_ID_COLUMNS)

    write_uns_payload(
        gene_ad, key_added,
        params={
            "groupby": groupby,
            "layer": layer,
            "contrasts": contrasts,
            "reference": reference,
            "min_cells_per_group": min_cells_per_group,
            "min_delta": min_delta,
        },
        tables={"results": results},
        source_modality="gene",
        feature_axis="gene",
        summary={
            "n_genes_tested": int(
                results.index.get_level_values("gene_id").nunique()
            ),
            "n_comparisons": int(len(results)),
            "n_significant": int(results["significant"].sum()),
            "n_skipped_min_cells": int(n_skipped_min_cells),
            "n_skipped_no_variance": int(n_skipped_no_variance),
            "method": "Mann-Whitney U",
        },
    )

    return ldata if copy else None
