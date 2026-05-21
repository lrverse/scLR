"""Per-gene coverage gate for coordination / variability analyses.

Cascade filter that removes genes which cannot produce a meaningful
overdispersion / coordination signal, applied internally by
:func:`sclr.tl.splicing_variability` and
:func:`sclr.tl.coordinated_splicing` during candidate selection.

Not part of the public ``pp`` API: the gate is method-specific (these
defaults are coordination defaults, not general filtering defaults),
and exposing it as a separate preprocessing step would force users
to choose thresholds twice.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData


__all__ = ["gene_passes_coordination_filter"]


def gene_passes_coordination_filter(
    tx_ad: AnnData,
    *,
    counts_layer: Optional[str],
    gene_groups: dict[str, np.ndarray],
    min_isoforms: int = 2,
    min_cells_expressed: int = 50,
    min_cells_multi_isoform: int = 20,
    min_cells_per_isoform: int = 10,
    min_isoforms_with_enough_cells: int = 2,
) -> tuple[list[str], pd.DataFrame]:
    """Cascade filter genes for coordination analysis.

    Per-gene gates (a gene passes iff all are met):

    - ``min_isoforms``: number of annotated isoforms.
    - ``min_isoforms_with_enough_cells``: at least this many isoforms
      individually detected in ≥ ``min_cells_per_isoform`` cells.
    - ``min_cells_expressed``: the gene total ≥ 1 in this many cells.
    - ``min_cells_multi_isoform``: at least 2 isoforms simultaneously
      detected in this many cells.

    Returns
    -------
    filtered_genes : list[str]
        Gene ids that pass every gate, in input order.
    stats : pandas.DataFrame
        Per-gene cascade metrics indexed by gene_id (one row per
        candidate gene with ≥ ``min_isoforms`` isoforms). Useful for
        downstream diagnostics; emitted in
        ``tx.uns['isoform_state']['tables']['coverage']``.
    """
    if counts_layer is None:
        X = tx_ad.X
    else:
        X = tx_ad.layers[counts_layer]
    if sp.issparse(X):
        X_csc = sp.csc_matrix(X)
    else:
        X_csc = sp.csc_matrix(np.asarray(X))
    cells_per_isoform = np.asarray((X_csc > 0).astype(np.int32).sum(axis=0)).ravel()

    rows: list[dict] = []
    keep: list[str] = []
    for gene_id, idx in gene_groups.items():
        idx = np.asarray(idx)
        if len(idx) < min_isoforms:
            continue
        cpi = cells_per_isoform[idx]
        n_qual = int(np.sum(cpi >= min_cells_per_isoform))
        if n_qual < min_isoforms_with_enough_cells:
            continue
        sub = X_csc[:, idx]
        total_per_cell = np.asarray(sub.sum(axis=1)).ravel()
        n_expr = int(np.sum(total_per_cell >= 1))
        if n_expr < min_cells_expressed:
            continue
        sub_bin = (sub > 0).astype(np.int32)
        isoforms_per_cell = np.asarray(sub_bin.sum(axis=1)).ravel()
        n_multi = int(np.sum(isoforms_per_cell >= 2))
        if n_multi < min_cells_multi_isoform:
            continue
        keep.append(gene_id)
        rows.append({
            "gene_id": gene_id,
            "n_isoforms": int(len(idx)),
            "n_cells_expressed": n_expr,
            "n_cells_multi_isoform": n_multi,
            "n_qualifying_isoforms": n_qual,
        })
    stats = (
        pd.DataFrame(rows).set_index("gene_id")
        if rows
        else pd.DataFrame(
            columns=[
                "n_isoforms", "n_cells_expressed",
                "n_cells_multi_isoform", "n_qualifying_isoforms",
            ]
        )
    )
    return keep, stats
