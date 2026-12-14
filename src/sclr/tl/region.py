"""Cell-type (× region) isoform aggregation via :func:`scanpy.get.aggregate`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import require_layer

__all__ = ["celltype_isoform_matrix"]


def celltype_isoform_matrix(
    ldata: LongData,
    *,
    modality: str = "transcript",
    celltype_key: str = "cell_type",
    region_key: str | None = None,
    agg: str = "sum",
    layer: str | None = None,
    key_added: str = "celltype_isoform_matrix",
    write: bool = True,
) -> pd.DataFrame:
    """Aggregate a modality per cell type (× region).

    Parameters
    ----------
    ldata
        Container with ``mod[modality]`` and the grouping columns on
        ``ldata.mod['gene'].obs``.
    modality
        Modality to aggregate.
    celltype_key, region_key
        Grouping columns; ``region_key=None`` groups by cell type only.
        Cells with missing (NaN) grouping labels are excluded.
    agg
        Aggregation forwarded to :func:`scanpy.get.aggregate`
        (``"sum"``, ``"mean"``, ``"count_nonzero"``, ``"var"``).
    layer
        Layer to aggregate; ``None`` reads ``.X``.
    key_added
        ``ldata.uns`` key used when ``write`` is True.
    write
        Also store the table at ``ldata.uns[key_added]``.

    Returns
    -------
    DataFrame of groups × ``var_names`` (float64), indexed by cell type or
    a ``(celltype, region)`` MultiIndex.
    """
    import scanpy as sc

    if region_key is not None and region_key == celltype_key:
        msg = f"region_key and celltype_key must be distinct; both are {celltype_key!r}."
        raise ValueError(msg)

    ad = ldata.require(modality)
    gene_obs = ldata.require("gene").obs
    by = [celltype_key] if region_key is None else [celltype_key, region_key]
    for key in by:
        if key not in gene_obs.columns:
            raise KeyError(key)

    if not ad.obs_names.equals(gene_obs.index):
        missing = ~ad.obs_names.isin(gene_obs.index)
        if missing.any():
            msg = (
                f"{int(missing.sum())} cell(s) in mod[{modality!r}] are absent from "
                "mod['gene'].obs."
            )
            raise ValueError(msg)
        aligned_obs = gene_obs.loc[ad.obs_names, by]
    else:
        aligned_obs = gene_obs[by]

    matrix = require_layer(ad, layer, modality=modality)
    if hasattr(matrix, "to_memory"):
        matrix = matrix.to_memory()

    # Drop NA rows explicitly (scanpy 1.11's sparse_indicator crashes on -1 codes)
    # while preserving Categorical category ordering.
    valid = aligned_obs.notna().all(axis=1).to_numpy()
    if not valid.any():
        empty_idx = (
            pd.Index([], name=celltype_key)
            if region_key is None
            else pd.MultiIndex.from_arrays([[], []], names=by)
        )
        result = pd.DataFrame(index=empty_idx, columns=ad.var_names, dtype="float64")
        if write:
            ldata.uns[key_added] = result
        return result

    sub_obs = aligned_obs.iloc[np.flatnonzero(valid)]
    groups_cols = {}
    for key in by:
        s = sub_obs[key]
        if isinstance(s.dtype, pd.CategoricalDtype):
            groups_cols[key] = s.cat.remove_unused_categories()
        else:
            groups_cols[key] = pd.Categorical(s)
    groups = pd.DataFrame(groups_cols, index=ad.obs_names[valid])
    sub_matrix = matrix[valid]

    out = sc.get.aggregate(
        AnnData(X=sub_matrix, obs=groups, var=pd.DataFrame(index=ad.var_names)), by=by, func=agg,
    )
    index = (
        pd.Index(out.obs[celltype_key], name=celltype_key)
        if region_key is None
        else pd.MultiIndex.from_frame(out.obs[by])
    )
    mat_out = out.layers[agg]
    arr = mat_out.toarray() if sp.issparse(mat_out) else np.asarray(mat_out)
    result = pd.DataFrame(
        np.asarray(arr, dtype=np.float64), index=index, columns=ad.var_names, copy=False,
    )
    if write:
        ldata.uns[key_added] = result
    return result
