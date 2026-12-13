"""Differential 3' UTR length between cell groups (Mann-Whitney U)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import mannwhitneyu

from sclr._resolvers import (
    dense_matrix,
    require_layer,
    resolve_group_pairs,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair

__all__ = ["differential_utr3_length"]


_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "median_utr3_a", "median_utr3_b", "delta_utr3",
    "n_cells_a", "n_cells_b", "statistic", "p_value", "p_adj", "significant",
]


def differential_utr3_length(
    ldata: LongData,
    groupby: str,
    *,
    layer: str = "utr3_length",
    reference: str | None = None,
    min_cells_per_group: int = 5,
    min_delta: float = 0.0,
    key_added: str = "differential_utr3",
    copy: bool = False,
) -> LongData | None:
    """Differential 3' UTR length between groups of cells.

    Parameters
    ----------
    ldata
        Container after :func:`sclr.pp.utr3_length_matrix`.
    groupby
        Cell-group column (``ldata.obs`` or ``mod['gene'].obs``).
    layer
        ``mod['gene']`` layer holding the per-cell 3' UTR length proxy.
    reference
        Compare every other group against this one; ``None`` tests all
        unordered pairs.
    min_cells_per_group
        Cells with a finite value needed on each side.
    min_delta
        ``significant`` also requires ``|delta_utr3| ≥ min_delta`` (nt).
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``median_utr3_a``, ``median_utr3_b``, ``delta_utr3`` (a − b;
    positive = longer 3' UTR in ``group_a``), ``n_cells_a``,
    ``n_cells_b``, ``statistic``, ``p_value``, ``p_adj`` (BH within each
    pair) and ``significant`` (``p_adj < 0.05`` and the ``min_delta``
    floor). Genes below the cell floor or with no variance are absent.
    """
    if copy:
        ldata = ldata.copy()
    gene_ad = ldata.require("gene")
    utr3_mat = dense_matrix(require_layer(gene_ad, layer, modality="gene", producer="sclr.pp.utr3_length_matrix"))
    gene_ids = gene_ad.var_names.astype(str)
    labels = resolve_obs_groups(ldata, groupby, modality="gene").astype(str)
    pairs = resolve_group_pairs(labels, reference=reference)

    rows = []
    for group_a, group_b in pairs:
        mask_a = (labels == group_a).to_numpy()
        mask_b = (labels == group_b).to_numpy()
        for i, gene_id in enumerate(gene_ids):
            vals_a = utr3_mat[mask_a, i]
            vals_b = utr3_mat[mask_b, i]
            vals_a = vals_a[np.isfinite(vals_a)]
            vals_b = vals_b[np.isfinite(vals_b)]
            if len(vals_a) < min_cells_per_group or len(vals_b) < min_cells_per_group:
                continue
            if np.ptp(np.concatenate([vals_a, vals_b])) == 0:
                continue
            u_stat, p_value = mannwhitneyu(vals_a, vals_b, alternative="two-sided")
            med_a, med_b = float(np.median(vals_a)), float(np.median(vals_b))
            rows.append({
                "gene_id": gene_id, "group_a": group_a, "group_b": group_b,
                "median_utr3_a": med_a, "median_utr3_b": med_b,
                "delta_utr3": med_a - med_b,
                "n_cells_a": len(vals_a), "n_cells_b": len(vals_b),
                "statistic": float(u_stat), "p_value": float(p_value),
            })

    results = pd.DataFrame(rows, columns=_INDEX_COLS + _RESULT_COLS)
    results = apply_bh_per_pair(results, p_col="p_value")
    results["significant"] = (
        (results["p_adj"] < 0.05) & (results["delta_utr3"].abs() >= min_delta)
    )
    results = results.set_index(_INDEX_COLS)[_RESULT_COLS]

    write_uns_payload(
        gene_ad, key_added,
        params={
            "groupby": groupby,
            "layer": layer,
            "reference": reference,
            "min_cells_per_group": min_cells_per_group,
            "min_delta": min_delta,
        },
        tables={"results": results},
    )
    return ldata if copy else None
