"""Difference in isoform-composition dispersion between two conditions.

Per gene, a Dirichlet-Multinomial ρ is fitted in each condition and the
difference is calibrated against a label-permutation null. This tests
the cell-to-cell *dispersion*; :func:`tl.dtu` tests the mean composition.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    write_uns_payload,
)
from sclr._stats._models import rho_only
from sclr._stats._testing import bh_fdr, label_permutation_delta
from sclr._stats._usage import gene_passes_coordination_filter

__all__ = ["differential_variability"]

_COLS = [
    "rho_a", "rho_b", "delta_rho", "n_cells_a", "n_cells_b", "p_value",
    "p_adj", "n_null_valid", "significant", "direction",
]


def differential_variability(  # noqa: PLR0913
    ldata: LongData,
    condition: str,
    group_a: str,
    group_b: str,
    *,
    counts_layer: str | None = None,
    allow_fractional_counts: bool = False,
    min_total_count: int = 3,
    min_cells_per_group: int = 30,
    n_perms: int = 200,
    fdr_threshold: float = 0.05,
    coordination_filter: bool = True,
    random_state: int | np.random.Generator = 0,
    key_added: str = "differential_variability",
    copy: bool = False,
) -> LongData | None:
    """Compare per-gene Dirichlet-Multinomial ρ between two conditions.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality carrying ``var['gene_id']``.
    condition, group_a, group_b
        Condition column and the two values to compare.
    counts_layer
        Transcript count layer; ``None`` reads ``.X``.
    allow_fractional_counts
        Accept fractional EM counts (oarfish / lr_kallisto).
    min_total_count, min_cells_per_group
        Cells with a gene total below the first are left out; each
        condition needs the second many remaining cells.
    n_perms
        Label permutations for the null; a gene with fewer than 10
        usable draws is not reported.
    fdr_threshold
        BH threshold of ``significant``.
    coordination_filter
        Test only genes passing the coverage gate of
        :func:`sclr._stats._usage.gene_passes_coordination_filter`.
    random_state
        Seed or :class:`numpy.random.Generator`.
    key_added, copy
        ``uns`` key of the result; return a modified copy.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes
    ``mod['gene'].uns[key_added]`` with table ``per_feature`` indexed by
    ``feature_id``: ``rho_a``, ``rho_b``, ``delta_rho`` (``rho_b −
    rho_a``), ``n_cells_a``, ``n_cells_b``, ``p_value``, ``p_adj``,
    ``n_null_valid``, ``significant`` and ``direction`` (``"ns"``,
    ``"<group_b>><group_a>"`` or ``"<group_a>><group_b>"``).
    """
    if copy:
        ldata = ldata.copy()
    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    counts = resolve_counts_matrix(tx_ad, counts_layer, allow_fractional=allow_fractional_counts)
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_group_labels(ldata, condition, modality="transcript")
    mask_a, mask_b = labels == str(group_a), labels == str(group_b)
    if not mask_a.any() or not mask_b.any():
        msg = (
            f"condition={condition!r} has {int(mask_a.sum())} cell(s) in group_a={group_a!r} "
            f"and {int(mask_b.sum())} in group_b={group_b!r}."
        )
        raise ValueError(msg)
    tested = (
        gene_passes_coordination_filter(tx_ad, counts_layer=counts_layer, gene_groups=gene_groups)[0]
        if coordination_filter else list(gene_groups)
    )
    rng = (
        random_state if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    rho = partial(rho_only, min_cells=min_cells_per_group, max_iter=200)
    rows = []
    for gene_id in tested:
        gene_counts = counts[:, gene_groups[gene_id]]
        covered = gene_counts.sum(axis=1) >= min_total_count
        ca, cb = gene_counts[mask_a & covered], gene_counts[mask_b & covered]
        if len(ca) < min_cells_per_group or len(cb) < min_cells_per_group:
            continue
        ra, rb = rho(ca), rho(cb)
        if ra is None or rb is None:
            continue
        null = label_permutation_delta(ca, cb, rho, n_perms=n_perms, rng=rng)
        if len(null) < 10:
            continue
        p = (np.sum(np.abs(null) >= abs(rb - ra)) + 1.0) / (len(null) + 1.0)
        rows.append((gene_id, ra, rb, rb - ra, len(ca), len(cb), p, len(null)))
    per = pd.DataFrame(
        rows, columns=["feature_id", *_COLS[:6], "n_null_valid"],
    ).set_index("feature_id").astype({"n_cells_a": int, "n_cells_b": int, "n_null_valid": int})
    per["p_adj"] = bh_fdr(per["p_value"].to_numpy(dtype=float))
    per["significant"] = per["p_adj"] < fdr_threshold
    per["direction"] = np.where(
        ~per["significant"], "ns",
        np.where(per["delta_rho"] > 0, f"{group_b}>{group_a}", f"{group_a}>{group_b}"),
    )
    write_uns_payload(
        gene_ad, key_added,
        params={
            "condition": condition, "group_a": group_a, "group_b": group_b,
            "counts_layer": counts_layer, "allow_fractional_counts": allow_fractional_counts,
            "min_total_count": min_total_count, "min_cells_per_group": min_cells_per_group,
            "n_perms": n_perms, "fdr_threshold": fdr_threshold,
            "coordination_filter": coordination_filter,
            "random_state": random_state if isinstance(random_state, int) else None,
        },
        tables={"per_feature": per[_COLS]},
        summary={
            "n_features_tested": len(tested),
            "n_features_significant": int(per["significant"].sum()),
            "group_a": str(group_a), "group_b": str(group_b),
        },
    )
    return ldata if copy else None
