"""Cell- and feature-level filtering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import gene_modality, require_layer
from sclr.pp._mudata_utils import safe_update
from sclr.pp.qc import _axis_nnz, _axis_sum


def _check_nonneg_threshold(name: str, val) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float, np.integer, np.floating))
        or not np.isfinite(val)
        or float(val) < 0.0
    ):
        msg = f"{name} must be a finite number >= 0, got {val!r}"
        raise ValueError(msg)
    return float(val)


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
    if min_genes is not None:
        _check_nonneg_threshold("min_genes", min_genes)
    if min_counts is not None:
        _check_nonneg_threshold("min_counts", min_counts)
    if max_pct_mito is not None:
        _check_nonneg_threshold("max_pct_mito", max_pct_mito)

    gene = gene_modality(ldata)
    require_layer(gene, None, modality="gene")
    # The mask is positional, so every modality must hold the same cells in the same order.
    for name, ad in ldata.mod.items():
        if not ad.obs_names.equals(gene.obs_names):
            msg = f"modality {name!r} is not cell-aligned with 'gene'; run ldata.align_to('gene') first"
            raise ValueError(msg)

    keep = np.ones(gene.n_obs, dtype=bool)
    if min_genes is not None:
        keep &= _axis_nnz(gene.X, 1) >= min_genes
    if min_counts is not None:
        keep &= _axis_sum(gene.X, 1) >= min_counts
    if max_pct_mito is not None:
        if "pct_mito" not in gene.obs.columns:
            msg = "max_pct_mito= needs gene.obs['pct_mito']; run pp.compute_qc first"
            raise ValueError(msg)
        pct = pd.to_numeric(gene.obs["pct_mito"], errors="raise").to_numpy(dtype=np.float64, na_value=np.nan)
        keep &= np.isfinite(pct) & (pct <= float(max_pct_mito))

    if keep.all():
        return ldata.copy() if copy else None
    if not keep.any():
        msg = (
            f"the thresholds removed all {gene.n_obs} cells (min_genes={min_genes!r}, "
            f"min_counts={min_counts!r}, max_pct_mito={max_pct_mito!r})"
        )
        raise ValueError(msg)

    kept_names = gene.obs_names[keep]
    obs_idx = ldata.obs_names.get_indexer(kept_names)
    if copy:
        ldata = ldata.copy()
    for ad in ldata.mod.values():
        ad._inplace_subset_obs(keep)
    safe_update(ldata, obs_idx=obs_idx if (obs_idx >= 0).all() else None, preserve_obs=True, preserve_var=False)
    return ldata if copy else None


def _filter_features(ldata, modality, *, min_cells, min_counts, copy):
    _check_nonneg_threshold("min_cells", min_cells)
    _check_nonneg_threshold("min_counts", min_counts)
    ad = ldata.require(modality)
    require_layer(ad, None, modality=modality)
    keep = (_axis_nnz(ad.X, 0) >= min_cells) & (_axis_sum(ad.X, 0) >= min_counts)
    if not keep.any():
        msg = f"the thresholds removed all {ad.n_vars} features of mod[{modality!r}]"
        raise ValueError(msg)
    if keep.all():
        return ldata.copy() if copy else None

    var_idx = None
    preserve_var = False
    mod_keys = set(ldata.mod.keys())
    has_user_var_maps = any(k not in mod_keys for k in ldata.varm) or bool(ldata.varp)
    if has_user_var_maps and modality in ldata.varmap:
        vmap = np.asarray(ldata.varmap[modality])
        keep_global = np.ones(ldata.n_vars, dtype=bool)
        in_mod = vmap > 0
        keep_global[in_mod] = keep[vmap[in_mod] - 1]
        var_idx = np.flatnonzero(keep_global)
        preserve_var = True

    if copy:
        ldata = ldata.copy()
    ldata.mod[modality]._inplace_subset_var(keep)
    safe_update(ldata, obs_idx=None, preserve_obs=True, var_idx=var_idx, preserve_var=preserve_var)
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
