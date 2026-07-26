"""Highly variable isoforms — long-read analog of ``sc.pp.highly_variable_genes``.

Ranks transcripts by per-gene compositional variance (i.e. how much the
proportion of that transcript varies across cells, normalized within
its gene's transcript set). Eligible transcripts come from genes whose
total expression exceeds ``min_mean_gene_count`` per cell on average.
"""

from __future__ import annotations

from typing import Literal, Union

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData
from sclr._resolvers import gene_modality, resolve_gene_groups
from sclr._stats._usage import nan_undetected_composition


def highly_variable_isoforms(
    data: Union[AnnData, LongData],
    *,
    modality: str = "transcript",
    layer: str = "proportion",
    n_top: int = 2000,
    min_mean_gene_count: int = 5,
    method: Literal["compositional_variance", "dispersion"] = "compositional_variance",
    copy: bool = False,
) -> Union[AnnData, LongData, None]:
    """Identify highly variable transcripts (HVI).

    Writes two columns onto the scored modality's ``var`` — for
    :class:`~sclr.LongData` that is ``mod[modality].var``, for a bare
    :class:`~anndata.AnnData` its own ``.var``:

    ``var['hvi_rank']`` (int64)
        ``0`` for the most variable transcript, ascending; ``-1`` for
        every transcript that is not selected (ineligible, or below the
        ``n_top`` cut).
    ``var['highly_variable']`` (bool)
        ``hvi_rank >= 0``. At most ``n_top`` entries are True — fewer
        when the eligibility filter leaves fewer candidates.

    Nothing is written to ``uns``; this is a ``pp`` annotation step, not
    a ``tl`` result payload.

    Ranking is **fully deterministic**: scores are sorted with a stable
    descending sort, so ties break by ascending ``var`` position and the
    same input always yields the same selection. No randomness is
    involved and no seed is needed.

    Parameters
    ----------
    data
        :class:`~sclr.LongData` — scored on ``mod[modality]`` — or a
        bare :class:`~anndata.AnnData`, scored directly. Anything else
        raises :class:`TypeError`.
    modality
        Modality to score. Ignored for :class:`~anndata.AnnData` input.
    layer
        Layer to score on. Default ``"proportion"`` — assumes
        :func:`pp.normalize_proportion` has been run. Used by
        ``method="compositional_variance"`` only; ``"dispersion"``
        always reads ``.X``.
    n_top
        Keep this many top-ranked transcripts as ``highly_variable=True``.
    min_mean_gene_count
        Eligibility filter: a transcript is considered only if its gene's
        mean total count per cell (in the gene modality, if available) is
        ``>= min_mean_gene_count``. Set to ``0`` to disable. Requires
        LongData input with a ``gene`` modality; ignored for AnnData.
    method
        - ``"compositional_variance"`` (default): rank by per-transcript
          variance of the ``proportion`` layer values across cells.
        - ``"dispersion"``: rank by variance / mean of raw counts on the
          transcript modality.
    copy
        ``False`` (default) annotates in place and returns ``None``;
        ``True`` deep-copies first and returns the annotated copy,
        leaving the input untouched.

    NaN semantics
    -------------
    ``compositional_variance`` expects a **per-gene composition** layer
    (what :func:`sclr.pp.normalize_proportion` writes). That layer stores
    ``0.0``, not NaN, where a cell never detected the gene, so the zeros
    are decoded back to NaN — via
    :func:`sclr._stats._usage.nan_undetected_composition` — before
    anything is scored. Without that step a transcript's variance would
    be driven by how often its gene is undetected instead of by how
    variable its usage is among the cells that saw it.

    Variance is then taken with :func:`numpy.nanvar`, i.e.
    **pairwise-complete per feature**:
    each transcript is scored on however many cells actually observed
    it, with no shared-cell requirement across transcripts and no
    penalty for being observed in few cells. A transcript observed in
    **zero** cells has no variance to speak of; it is scored ``-inf`` and
    ranks last, so it can only be selected when ``n_top`` exceeds the
    number of features with any observation at all. (Scoring it ``NaN``
    and sorting naively would rank it *first*, since NaN sorts to the
    end of an ascending sort and the order is then reversed.)

    Raises
    ------
    ValueError
        ``modality`` absent; ``layer`` missing; ``method`` unknown; or
        the gene_id mapping does not cover the scored modality.
    TypeError
        Input is neither :class:`~anndata.AnnData` nor
        :class:`~sclr.LongData`.
    """
    if copy:
        data = data.copy()

    if isinstance(data, AnnData):
        adata = data
        gene_modality_for_filter = None
    elif isinstance(data, LongData):
        if modality not in data.mod:
            raise ValueError(
                f"pp.highly_variable_isoforms: requires modality {modality!r} "
                f"(have: {sorted(data.mod)})."
            )
        adata = data.mod[modality]
        gene_modality_for_filter = gene_modality(data) if min_mean_gene_count > 0 else None
    else:
        raise TypeError(
            f"pp.highly_variable_isoforms: expected AnnData or LongData, got "
            f"{type(data).__name__}."
        )

    if method == "compositional_variance":
        if layer not in adata.layers:
            raise ValueError(
                f"pp.highly_variable_isoforms: layer {layer!r} not found "
                f"(have: {sorted(adata.layers)}). Run "
                "pp.normalize_proportion(...) first."
            )
        L = adata.layers[layer]
        # The layer stores 0.0 where a cell never detected the gene. Left
        # as-is those zeros enter the variance as real observations, so a
        # transcript's score would track how often its gene is undetected
        # rather than how variable its usage is.
        arr = nan_undetected_composition(
            L.toarray() if sp.issparse(L) else np.asarray(L),
            resolve_gene_groups(adata),
            caller=f"pp.highly_variable_isoforms(layer={layer!r})",
        )
        unobserved = np.isnan(arr).all(axis=0)
        if unobserved.any():
            scores = np.full(adata.n_vars, -np.inf, dtype=np.float64)
            scores[~unobserved] = np.nanvar(arr[:, ~unobserved], axis=0)
        else:
            scores = np.nanvar(arr, axis=0)
    elif method == "dispersion":
        X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
        means = X.mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            scores = np.where(means > 0, X.var(axis=0) / means, 0.0)
    else:
        raise ValueError(
            f"pp.highly_variable_isoforms: method={method!r} unknown."
        )

    eligible = np.ones(adata.n_vars, dtype=bool)
    if min_mean_gene_count > 0 and gene_modality_for_filter is not None:
        # Resolve gene_id mapping with the same priority as
        # pp.aggregate_tx_to_gene / pp.normalize_proportion:
        # prefer tx.var['gene_id'], else fall back to catalog.
        if "gene_id" in adata.var.columns:
            tx_gene_map = adata.var["gene_id"].astype(str)
        else:
            from sclr._resolvers import resolve_tx_gene_mapping

            tx_gene_map = resolve_tx_gene_mapping(
                data, caller="pp.highly_variable_isoforms"
            )
            if not tx_gene_map.index.equals(adata.var_names):
                raise ValueError(
                    "pp.highly_variable_isoforms: the catalog gene_id fallback "
                    "is indexed by mod['transcript'].var_names and does not "
                    f"describe modality {modality!r}; the eligibility filter "
                    "would be misaligned. Add a 'gene_id' column to "
                    f"mod[{modality!r}].var, or pass min_mean_gene_count=0."
                )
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

    rank = np.full(adata.n_vars, -1, dtype=np.int64)
    eligible_idx = np.where(eligible)[0]
    if len(eligible_idx) > 0:
        order = np.argsort(-scores[eligible_idx], kind="stable")
        top = eligible_idx[order][:n_top]
        rank[top] = np.arange(top.size)

    adata.var["hvi_rank"] = rank
    adata.var["highly_variable"] = rank >= 0

    if copy:
        return data
    return None
