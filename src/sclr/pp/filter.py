"""Cell- and feature-level filtering."""

from __future__ import annotations

import numpy as np
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.pp.qc import _axis_nnz, _axis_sum


def filter_cells(
    ldata: LongData,
    *,
    min_genes: int | None = None,
    min_counts: int | None = None,
    max_pct_mito: float | None = None,
    copy: bool = False,
) -> LongData | None:
    """Drop cells failing any active threshold from every modality.

    Thresholds are evaluated on ``mod["gene"]`` (inclusive bounds) and the
    resulting mask is applied to all modalities; the catalog is untouched.

    Parameters
    ----------
    ldata
        Target container.
    min_genes
        Minimum number of genes with count > 0.
    min_counts
        Minimum total gene counts.
    max_pct_mito
        Maximum ``gene.obs["pct_mito"]`` (needs :func:`compute_qc`); NaN fails.
    copy
        Return a filtered copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    if copy:
        ldata = ldata.copy()
    gene = gene_modality(ldata)
    keep = np.ones(gene.n_obs, dtype=bool)
    if min_genes is not None:
        keep &= _axis_nnz(gene.X, 1) >= min_genes
    if min_counts is not None:
        keep &= _axis_sum(gene.X, 1) >= min_counts
    if max_pct_mito is not None:
        if "pct_mito" not in gene.obs.columns:
            msg = "max_pct_mito= needs gene.obs['pct_mito']; run pp.compute_qc first"
            raise ValueError(msg)
        keep &= gene.obs["pct_mito"].to_numpy() <= max_pct_mito
    if keep.all():
        return ldata if copy else None
    if not keep.any():
        msg = (
            f"the thresholds removed all {gene.n_obs} cells (min_genes={min_genes!r}, "
            f"min_counts={min_counts!r}, max_pct_mito={max_pct_mito!r})"
        )
        raise ValueError(msg)
    # The mask is positional, so every modality must hold the same cells in
    # the same order before anything is dropped.
    for name, ad in ldata.mod.items():
        if not ad.obs_names.equals(gene.obs_names):
            msg = f"modality {name!r} is not cell-aligned with 'gene'; run ldata.align_to('gene') first"
            raise ValueError(msg)
    for ad in ldata.mod.values():
        ad._inplace_subset_obs(keep)
    ldata.update()
    return ldata if copy else None


def _filter_features(ldata, modality, *, min_cells, min_counts, copy):
    if copy:
        ldata = ldata.copy()
    ad = ldata.require(modality)
    keep = (_axis_nnz(ad.X, 0) >= min_cells) & (_axis_sum(ad.X, 0) >= min_counts)
    if not keep.any():
        msg = f"the thresholds removed all {ad.n_vars} features of mod[{modality!r}]"
        raise ValueError(msg)
    if not keep.all():
        ad._inplace_subset_var(keep)
        ldata.update()
    return ldata if copy else None


def filter_genes(
    ldata: LongData, *, min_cells: int = 3, min_counts: int = 5, copy: bool = False,
) -> LongData | None:
    """Drop genes below ``min_cells`` detected cells or ``min_counts`` total counts.

    Only ``mod["gene"]`` is filtered; the catalog is untouched.

    Parameters
    ----------
    ldata
        Target container.
    min_cells, min_counts
        Inclusive lower bounds.
    copy
        Return a filtered copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    return _filter_features(ldata, "gene", min_cells=min_cells, min_counts=min_counts, copy=copy)


def filter_transcripts(
    ldata: LongData, *, min_cells: int = 3, min_counts: int = 5, copy: bool = False,
) -> LongData | None:
    """Drop transcripts below the detection thresholds (``mod["transcript"]`` only).

    ``mod["gene"]`` is not re-derived; call :func:`aggregate_tx_to_gene` for
    that. See :func:`filter_genes` for the parameters.
    """
    return _filter_features(ldata, "transcript", min_cells=min_cells, min_counts=min_counts, copy=copy)


def filter_junctions(
    ldata: LongData, *, min_cells: int = 3, min_counts: int = 5, copy: bool = False,
) -> LongData | None:
    """Drop junctions below the detection thresholds (``mod["junction"]`` only).

    ``catalog.events`` keeps referencing dropped junctions, so
    :func:`compute_psi` averages each event side over the junctions that
    remain. See :func:`filter_genes` for the parameters.
    """
    return _filter_features(ldata, "junction", min_cells=min_cells, min_counts=min_counts, copy=copy)
