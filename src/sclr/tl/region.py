"""Cell-type × isoform pseudobulk via :func:`scanpy.get.aggregate`."""

from __future__ import annotations

import pandas as pd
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

    ad = ldata.require(modality)
    gene_obs = ldata.require("gene").obs
    by = [celltype_key] if region_key is None else [celltype_key, region_key]
    groups = pd.DataFrame(
        {key: gene_obs[key].astype(str).to_numpy() for key in by}, index=ad.obs_names,
    )
    matrix = require_layer(ad, layer, modality=modality)
    out = sc.get.aggregate(
        AnnData(X=matrix, obs=groups, var=pd.DataFrame(index=ad.var_names)), by=by, func=agg,
    )
    index = (
        pd.Index(out.obs[celltype_key], name=celltype_key)
        if region_key is None
        else pd.MultiIndex.from_frame(out.obs[by])
    )
    result = pd.DataFrame(
        out.layers[agg], index=index, columns=ad.var_names, dtype="float64",
    )
    if write:
        ldata.uns[key_added] = result
    return result
