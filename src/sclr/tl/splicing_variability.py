"""Per-gene over-dispersion of isoform composition.

For every (gene, group) a likelihood-ratio test compares a Multinomial
composition against a Dirichlet-Multinomial one; the per-group calls
are then aggregated into one of four classes per gene.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._association import label_order
from sclr._stats._models import dm_lrt_overdispersion
from sclr._stats._testing import bh_fdr
from sclr._stats._usage import gene_passes_coordination_filter

__all__ = ["splicing_variability"]

CLASSES = ("overdispersed_global", "overdispersed_contextual", "sampling_like", "untestable")
_PER_COLS = [
    "feature_id", "group", "rho", "statistic", "p_value", "p_adj",
    "n_cells", "n_active_transcripts", "converged", "significant",
]
_PER_DTYPES = {
    "rho": float, "statistic": float, "p_value": float, "n_cells": int,
    "n_active_transcripts": int, "converged": bool,
}


def splicing_variability(
    ldata: LongData,
    groupby: str,
    *,
    counts_layer: str | None = None,
    allow_fractional_counts: bool = False,
    min_total_count: int = 3,
    min_cells_per_group: int = 10,
    fdr_threshold: float = 0.05,
    coordination_filter: bool = True,
    key_added: str = "splicing_variability",
    copy: bool = False,
) -> LongData | None:
    """Dirichlet-Multinomial over-dispersion test of isoform composition per gene and group.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality carrying ``var['gene_id']``.
    groupby
        Per-cell group column.
    counts_layer
        Transcript count layer; ``None`` reads ``.X``.
    allow_fractional_counts
        Accept fractional EM counts (oarfish / lr_kallisto); the DM
        likelihood is defined on non-negative reals.
    min_total_count, min_cells_per_group
        Cells with a gene total below the first are left out; a group
        needs the second many remaining cells to be tested.
    fdr_threshold
        BH threshold of ``significant``, with BH run over converged tests only.
    coordination_filter
        Test only genes passing the coverage gate of
        :func:`sclr._stats._usage.gene_passes_coordination_filter`.
    key_added, copy
        ``uns`` key of the result; return a modified copy.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes
    ``mod['gene'].uns[key_added]`` with ``per_feature_group``
    (``feature_id``, ``group``, ``rho``, ``statistic``, ``p_value``,
    ``p_adj``, ``n_cells``, ``n_active_transcripts``, ``converged``,
    ``significant``) and ``feature_classification`` indexed by
    ``feature_id`` with ``classification`` by the breadth of significant
    over-dispersion across the converged groups (``overdispersed_global``:
    two or more, and at least half of them; ``overdispersed_contextual``:
    fewer; ``sampling_like``: none; ``untestable``: no converged group), ``rho_mean``, ``rho_max``, ``n_sig_groups``,
    ``n_converged_groups`` and ``score`` (``rho_mean`` × the significant
    fraction).
    """
    if copy:
        ldata = ldata.copy()
    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    counts = resolve_counts_matrix(tx_ad, counts_layer, allow_fractional=allow_fractional_counts)
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_obs_groups(ldata, groupby, modality="transcript")
    groups = label_order(labels)
    if not groups:
        msg = f"no non-NaN labels in column {groupby!r}."
        raise ValueError(msg)
    label_str = labels.astype(str).to_numpy()
    tested = (
        gene_passes_coordination_filter(tx_ad, counts_layer=counts_layer, gene_groups=gene_groups)[0]
        if coordination_filter else list(gene_groups)
    )
    rows = []
    for gene_id in tested:
        gene_counts = counts[:, gene_groups[gene_id]]
        covered = gene_counts.sum(axis=1) >= min_total_count
        for g in groups:
            mask = (label_str == g) & covered
            if int(mask.sum()) < min_cells_per_group:
                continue
            res = dm_lrt_overdispersion(gene_counts[mask], min_cells=min_cells_per_group)
            if res is not None:
                rows.append((
                    gene_id, g, res["rho"], res["statistic"], res["p_value"],
                    res["n_cells"], res["n_active_transcripts"], res["converged"],
                ))
    per = pd.DataFrame(
        rows, columns=[c for c in _PER_COLS if c not in ("p_adj", "significant")],
    ).astype(_PER_DTYPES)
    per["p_adj"] = bh_fdr(per["p_value"].to_numpy(), mask=per["converged"].to_numpy())
    per["significant"] = per["converged"] & (per["p_adj"] < fdr_threshold)
    per = per[_PER_COLS]
    classification = _classify(per, tested)
    write_uns_payload(
        gene_ad, key_added,
        params={
            "groupby": groupby, "counts_layer": counts_layer,
            "allow_fractional_counts": allow_fractional_counts,
            "min_total_count": min_total_count, "min_cells_per_group": min_cells_per_group,
            "fdr_threshold": fdr_threshold, "coordination_filter": coordination_filter,
        },
        tables={"per_feature_group": per, "feature_classification": classification},
        summary={
            "n_features_tested": len(tested),
            "n_feature_group_tests": len(per),
            "n_significant_feature_group_tests": int(per["significant"].sum()),
        },
    )
    return ldata if copy else None


def _classify(per: pd.DataFrame, tested: list[str]) -> pd.DataFrame:
    """One class per tested gene from its converged per-group rows."""
    idx = pd.Index(tested, name="feature_id")
    conv = per[per["converged"]].groupby("feature_id", sort=False)
    n_conv = conv.size().reindex(idx, fill_value=0).to_numpy()
    n_sig = conv["significant"].sum().reindex(idx, fill_value=0).to_numpy(dtype=np.int64)
    rho_mean = conv["rho"].mean().reindex(idx).to_numpy(dtype=np.float64)
    rho_max = conv["rho"].max().reindex(idx).to_numpy(dtype=np.float64)
    testable = n_conv > 0
    sig_frac = np.divide(n_sig, n_conv, out=np.zeros(len(idx)), where=testable)
    classification = np.select(
        [~testable, (n_sig >= 2) & (n_sig >= n_conv * 0.5), n_sig > 0],
        ["untestable", "overdispersed_global", "overdispersed_contextual"],
        default="sampling_like",
    )
    return pd.DataFrame({
        "classification": pd.Categorical(classification, categories=list(CLASSES)),
        "rho_mean": rho_mean,
        "rho_max": rho_max,
        "n_sig_groups": n_sig,
        "n_converged_groups": n_conv.astype(np.int64),
        "score": np.where(testable, rho_mean * sig_frac, 0.0),
    }, index=idx)
