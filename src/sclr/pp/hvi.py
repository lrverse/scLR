"""Highly variable isoforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import dense_matrix, gene_modality, resolve_gene_groups
from sclr._stats._usage import nan_undetected_composition


def highly_variable_isoforms(
    ldata: LongData,
    *,
    modality: str = "transcript",
    layer: str = "proportion",
    n_top: int = 2000,
    min_mean_gene_count: int = 5,
    copy: bool = False,
) -> LongData | None:
    """Rank transcripts by the variance of their within-gene proportion across cells.

    Cells in which a transcript's gene is undetected are excluded from
    its variance; a transcript observed in no cell ranks last.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to score; its ``var["gene_id"]`` groups features by gene.
    layer
        Composition layer written by :func:`normalize_proportion`.
    n_top
        Number of transcripts flagged ``highly_variable``.
    min_mean_gene_count
        Only transcripts whose gene has at least this mean count per cell
        in ``mod["gene"]`` are eligible; ``0`` disables the filter.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); writes ``var["hvi_rank"]`` (0 = most variable,
    -1 = not selected) and ``var["highly_variable"]``.
    """
    if copy:
        ldata = ldata.copy()
    ad = ldata.require(modality)
    if layer not in ad.layers:
        msg = f"layer {layer!r} not found on mod[{modality!r}]; run pp.normalize_proportion first"
        raise ValueError(msg)
    arr = nan_undetected_composition(
        dense_matrix(ad.layers[layer]),
        resolve_gene_groups(ad),
    )
    observed = ~np.isnan(arr).all(axis=0)
    scores = np.full(ad.n_vars, -np.inf)
    scores[observed] = np.nanvar(arr[:, observed], axis=0)

    eligible = np.ones(ad.n_vars, dtype=bool)
    if min_mean_gene_count > 0:
        gene = gene_modality(ldata)
        gene_mean = pd.Series(np.asarray(gene.X.mean(axis=0)).ravel(), index=gene.var_names)
        eligible = (
            gene_mean.reindex(ad.var["gene_id"].astype(str)).fillna(0.0).to_numpy()
            >= min_mean_gene_count
        )

    rank = np.full(ad.n_vars, -1, dtype=np.int64)
    idx = np.flatnonzero(eligible)
    top = idx[np.argsort(-scores[idx], kind="stable")][:n_top]
    rank[top] = np.arange(top.size)
    ad.var["hvi_rank"] = rank
    ad.var["highly_variable"] = rank >= 0
    return ldata if copy else None
