"""Differential isoform-composition variability between two conditions.

For each gene we fit a Dirichlet-Multinomial independently in cells
of ``group_a`` and ``group_b``, compute ``delta_rho = rho_b − rho_a``,
then build a null distribution by label-permutation (shuffle
``condition`` labels, re-fit, recompute ``delta_rho``). The two-sided
permutation p-value is BH-FDR adjusted.

This is **distinct** from :func:`tl.dtu(method='dirichlet_multinomial')`:

- ``tl.dtu`` tests whether the *mean composition* differs (one set of α
  for the pool vs separate α per group);
- ``tl.differential_variability`` tests whether the *cell-to-cell
  dispersion* differs (one ρ per group, plus their difference).

Both share the Minka DM fitter from :mod:`sclr._stats._dm`.

Storage: feature axis is gene → results land in
``ldata.mod["gene"].uns[key_added]``. Selected summaries are mirrored onto
``gene.var`` for fast filtering.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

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
from sclr._stats._coverage import gene_passes_coordination_filter
from sclr._stats._dm import rho_only
from sclr._stats._fdr import bh_fdr
from lrdata import LongData


__all__ = ["differential_variability"]


def differential_variability(
    ldata: LongData,
    condition: str,
    group_a: str,
    group_b: str,
    *,
    on: Literal["transcript"] = "transcript",
    method: Literal["delta_rho_perm"] = "delta_rho_perm",
    counts_layer: Optional[str] = None,
    min_total_count: int = 3,
    min_cells_per_group: int = 30,
    n_perms: int = 200,
    fdr_threshold: float = 0.05,
    coordination_filter: bool = True,
    coordination_filter_kwargs: Optional[dict] = None,
    random_state: Union[int, np.random.Generator] = 0,
    key_added: str = "differential_variability",
    copy: bool = False,
) -> Optional[LongData]:
    """Compare per-gene Dirichlet-Multinomial ρ between two conditions.

    Parameters
    ----------
    condition
        ``ldata`` column (resolved via
        :func:`sclr._resolvers.resolve_obs_groups`) carrying the
        condition label for every cell.
    group_a, group_b
        Two specific values from the ``condition`` column to compare.
    on
        Currently only ``"transcript"`` is implemented.
    method
        Currently only ``"delta_rho_perm"``.
    counts_layer, min_total_count, min_cells_per_group
        Per-gene filtering thresholds.
    n_perms
        Number of label permutations for the null. Bumping helps
        small-p resolution but costs linearly in the per-gene DM fit
        count.
    fdr_threshold
        BH-FDR threshold for significance.
    coordination_filter
        If True (default), restrict tested genes via the same coverage
        cascade used by :func:`tl.coordinated_splicing`.
    random_state
        Seed (int) or pre-built generator. Same seed gives identical
        null draws across re-runs.
    key_added
        Result key under ``ldata.mod["gene"].uns``.
    copy
        Standard scLR semantics.
    """
    if copy:
        ldata = ldata.copy()
    if on != "transcript":
        raise NotImplementedError(
            f"differential_variability: on={on!r} not implemented."
        )
    if method != "delta_rho_perm":
        raise NotImplementedError(
            f"differential_variability: method={method!r} not implemented."
        )

    tx_ad = resolve_modality(ldata, "transcript")
    gene_ad = resolve_modality(ldata, "gene")
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.differential_variability requires tx.var['gene_id']."
        )

    counts = resolve_counts_matrix(
        tx_ad, counts_layer, caller="tl.differential_variability",
        require_nonnegative_int=True,
    )
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_obs_groups(ldata, condition, modality="transcript").astype(str).to_numpy()
    mask_a = labels == str(group_a)
    mask_b = labels == str(group_b)
    if not mask_a.any() or not mask_b.any():
        raise ValueError(
            f"tl.differential_variability: condition column {condition!r} "
            f"contains no cells in group_a={group_a!r} ({int(mask_a.sum())}) "
            f"or group_b={group_b!r} ({int(mask_b.sum())})."
        )

    if coordination_filter:
        kept, _ = gene_passes_coordination_filter(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
            **(coordination_filter_kwargs or {}),
        )
        tested_genes = kept
    else:
        tested_genes = list(gene_groups.keys())

    rng = (
        np.random.default_rng(random_state)
        if not isinstance(random_state, np.random.Generator)
        else random_state
    )

    rows: list[dict] = []
    for gene_id in tested_genes:
        idx = gene_groups[gene_id]
        c_all = counts[:, idx]
        totals = c_all.sum(axis=1)
        valid_a = mask_a & (totals >= min_total_count)
        valid_b = mask_b & (totals >= min_total_count)
        ca = c_all[valid_a]
        cb = c_all[valid_b]
        if ca.shape[0] < min_cells_per_group or cb.shape[0] < min_cells_per_group:
            continue
        # max_iter must match the null replicates below (200) so the
        # observed and permuted ρ estimators are identically converged.
        ra = rho_only(ca, min_cells=min_cells_per_group, max_iter=200)
        rb = rho_only(cb, min_cells=min_cells_per_group, max_iter=200)
        if ra is None or rb is None:
            continue
        delta_obs = rb - ra

        combined = np.vstack([ca, cb])
        n_a = ca.shape[0]
        null_deltas: list[float] = []
        for _ in range(n_perms):
            perm_idx = rng.permutation(len(combined))
            pa = combined[perm_idx[:n_a]]
            pb = combined[perm_idx[n_a:]]
            ra_p = rho_only(pa, min_cells=min_cells_per_group, max_iter=200)
            rb_p = rho_only(pb, min_cells=min_cells_per_group, max_iter=200)
            if ra_p is not None and rb_p is not None:
                null_deltas.append(rb_p - ra_p)
        if len(null_deltas) < 10:
            continue
        null_arr = np.asarray(null_deltas)
        pval = float(
            (np.sum(np.abs(null_arr) >= abs(delta_obs)) + 1.0)
            / (len(null_arr) + 1.0)
        )
        rows.append({
            "feature_id": gene_id,
            "rho_a": ra,
            "rho_b": rb,
            "delta_rho": delta_obs,
            "n_cells_a": int(ca.shape[0]),
            "n_cells_b": int(cb.shape[0]),
            "p_value": pval,
            "n_null_valid": int(len(null_arr)),
        })

    if rows:
        per = pd.DataFrame(rows).set_index("feature_id")
        per["p_adj"] = bh_fdr(per["p_value"].to_numpy())
        per["significant"] = (per["p_adj"] < fdr_threshold).fillna(False)
        per["direction"] = np.where(
            ~per["significant"], "ns",
            np.where(
                per["delta_rho"] > 0,
                f"{group_b}>{group_a}",
                f"{group_a}>{group_b}",
            ),
        )
        per = per[[
            "rho_a", "rho_b", "delta_rho", "n_cells_a", "n_cells_b",
            "p_value", "p_adj", "n_null_valid", "significant", "direction",
        ]]
    else:
        per = pd.DataFrame(columns=[
            "rho_a", "rho_b", "delta_rho", "n_cells_a", "n_cells_b",
            "p_value", "p_adj", "n_null_valid", "significant", "direction",
        ], index=pd.Index([], name="feature_id"))

    summary = {
        "n_features_tested": int(len(tested_genes)),
        "n_features_with_test": int(len(per)),
        "n_features_significant": int(per["significant"].sum()) if len(per) else 0,
        "group_a": str(group_a),
        "group_b": str(group_b),
        "condition": str(condition),
    }

    write_uns_payload(
        gene_ad,
        key_added,
        params={
            "condition": condition,
            "group_a": group_a, "group_b": group_b,
            "on": on, "method": method,
            "counts_layer": counts_layer,
            "min_total_count": min_total_count,
            "min_cells_per_group": min_cells_per_group,
            "n_perms": n_perms,
            "fdr_threshold": fdr_threshold,
            "coordination_filter": coordination_filter,
            "random_state": int(random_state) if isinstance(random_state, int) else None,
        },
        tables={"per_feature": per},
        source_modality="transcript",
        feature_axis="gene",
        summary=summary,
    )

    if len(per) > 0:
        mirror_feature_summary(
            ldata,
            target_modality="gene",
            summary=per[["delta_rho", "p_adj", "direction"]],
            columns=["delta_rho", "p_adj", "direction"],
            prefix="diffvar",
        )

    return ldata if copy else None
