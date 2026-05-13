"""Highly variable isoforms — long-read analog of ``sc.pp.highly_variable_genes``.

Ranks transcripts by per-gene compositional variance (i.e. how much the
proportion of that transcript varies across cells, normalized within
its gene's transcript set). Eligible transcripts come from genes whose
total expression exceeds ``min_mean_gene_count`` per cell on average.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData


def highly_variable_isoforms(
    data: Union[AnnData, LongData],
    *,
    modality: str = TRANSCRIPT,
    layer: str = "proportion",
    n_top: int = 2000,
    min_mean_gene_count: int = 5,
    method: Literal["compositional_variance", "dispersion"] = "compositional_variance",
    copy: bool = False,
) -> Union[AnnData, LongData, None]:
    """Identify highly variable transcripts (HVI).

    Writes ``mod[modality].var['highly_variable']`` (bool) and
    ``var['hvi_rank']`` (int, ``-1`` for not-selected).

    Parameters
    ----------
    layer
        Layer to score on. Default ``"proportion"`` — assumes
        :func:`pp.normalize_proportion` has been run.
    n_top
        Keep this many top-ranked transcripts as ``highly_variable=True``.
    min_mean_gene_count
        Eligibility filter: a transcript is considered only if its gene's
        mean total count per cell (in the gene modality, if available) is
        ``>= min_mean_gene_count``. Set to ``0`` to disable.
    method
        - ``"compositional_variance"`` (default): rank by per-transcript
          variance of the ``proportion`` layer values across cells.
        - ``"dispersion"``: rank by variance / mean of raw counts on the
          transcript modality.

    Raises
    ------
    ValidationError
        Layer missing; or ``method`` unknown.
    """
    if copy:
        data = data.copy() if isinstance(data, AnnData) else data.copy()

    if isinstance(data, AnnData):
        adata = data
        gene_modality_for_filter = None
    elif isinstance(data, LongData):
        data.require(modality, _caller="pp.highly_variable_isoforms")
        adata = data.mod[modality]
        gene_modality_for_filter = data.gene if min_mean_gene_count > 0 else None
    else:
        raise TypeError(
            f"highly_variable_isoforms: expected AnnData or LongData, got "
            f"{type(data).__name__}."
        )

    if method == "compositional_variance":
        if layer not in adata.layers:
            raise ValidationError(
                f"highly_variable_isoforms: layer {layer!r} missing on "
                f"transcript modality. Run pp.normalize_proportion(...) first."
            )
        L = adata.layers[layer]
        arr = L.toarray() if sp.issparse(L) else np.asarray(L)
        scores = np.nanvar(arr, axis=0)
    elif method == "dispersion":
        X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
        means = X.mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            scores = np.where(means > 0, X.var(axis=0) / means, 0.0)
    else:
        raise ValidationError(
            f"highly_variable_isoforms: method={method!r} unknown."
        )

    # eligibility by gene-level mean count
    eligible = np.ones(adata.n_vars, dtype=bool)
    if min_mean_gene_count > 0 and gene_modality_for_filter is not None:
        # Resolve gene_id mapping: prefer tx.var['gene_id'], else fall back
        # to catalog.transcripts['gene_id'] (same priority used by
        # pp.aggregate_tx_to_gene / pp.normalize_proportion).
        if "gene_id" in adata.var.columns:
            tx_gene_map = adata.var["gene_id"].astype(str)
        else:
            # data is a LongData and we got here via that branch — we have
            # `data` bound to it from the outer scope
            from sclr.pp.aggregate import _resolve_tx_gene_mapping

            tx_gene_map = _resolve_tx_gene_mapping(data)
        gene = gene_modality_for_filter
        gene_means = (
            np.asarray(gene.X.sum(axis=0)).ravel() / max(gene.n_obs, 1)
            if sp.issparse(gene.X)
            else np.asarray(gene.X).sum(axis=0) / max(gene.n_obs, 1)
        )
        gene_mean_lookup = dict(zip(gene.var_names, gene_means))
        eligible = tx_gene_map.map(
            lambda g: gene_mean_lookup.get(g, 0.0) >= min_mean_gene_count
        ).to_numpy()

    # rank
    rank = np.full(adata.n_vars, -1, dtype=np.int64)
    eligible_idx = np.where(eligible)[0]
    if len(eligible_idx) > 0:
        order = np.argsort(scores[eligible_idx])[::-1]
        top_n = min(n_top, len(eligible_idx))
        ranked = eligible_idx[order]
        for r, idx in enumerate(ranked[:top_n]):
            rank[idx] = r

    adata.var["hvi_rank"] = rank
    adata.var["highly_variable"] = rank >= 0

    if copy:
        return data
    return None
