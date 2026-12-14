"""Per-cluster marker discovery via :func:`scanpy.tl.rank_genes_groups`."""

from __future__ import annotations

import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import require_layer
from sclr.pp._mudata_utils import safe_copy

__all__ = ["markers"]

# scanpy.tl.rank_genes_groups wilcoxon chunk limit (_CONST_MAX_SIZE = 10_000_000).
_WILCOXON_CHUNK_CELLS = 10_000_000


def markers(
    ldata: LongData,
    groupby: str,
    *,
    modality: str = "transcript",
    method: str = "wilcoxon",
    n_top: int = 50,
    key_added: str = "markers",
    use_raw: bool = False,
    layer: str | None = None,
    copy: bool = False,
) -> LongData | None:
    """Rank marker features per group on one modality.

    Parameters
    ----------
    ldata
        Container; the ranking runs on ``ldata.mod[modality]`` without
        mutating its ``obs`` or ``var`` tables.
    groupby
        Column of ``ldata.mod['gene'].obs`` (Categorical level order is
        preserved; missing / NaN labels raise).
    modality
        Modality to rank features on.
    method
        Forwarded to :func:`scanpy.tl.rank_genes_groups`.
    n_top
        Markers kept per group (scanpy's ``n_genes``, ``>= 1``).
    key_added
        Key under ``ldata.mod[modality].uns``.
    use_raw, layer
        Forwarded to scanpy. Note that ``rank_genes_groups`` assumes
        log1p-transformed expression when computing ``logfoldchanges``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod[modality].uns[key_added]`` holds
    scanpy's ``rank_genes_groups`` record arrays (``names``, ``scores``,
    ``pvals``, ``pvals_adj``, ``logfoldchanges``).
    """
    import scanpy as sc

    if n_top < 1:
        msg = f"n_top must be >= 1; got {n_top!r}"
        raise ValueError(msg)

    ad = ldata.require(modality)
    gene_obs = ldata.require("gene").obs
    if groupby not in gene_obs.columns:
        raise KeyError(groupby)

    if not ad.obs_names.equals(gene_obs.index):
        missing = ~ad.obs_names.isin(gene_obs.index)
        if missing.any():
            msg = (
                f"{int(missing.sum())} cell(s) in mod[{modality!r}] are absent from "
                "mod['gene'].obs."
            )
            raise ValueError(msg)
        grp_series = gene_obs[groupby].reindex(ad.obs_names)
    else:
        grp_series = gene_obs[groupby]

    if grp_series.isna().any():
        msg = f"obs[{groupby!r}] contains {int(grp_series.isna().sum())} missing (NaN) label(s)."
        raise ValueError(msg)

    if use_raw:
        if ad.raw is None:
            msg = f"mod[{modality!r}].raw is None; cannot run markers with use_raw=True."
            raise ValueError(msg)
        work_X = ad.raw.X
        work_var = pd.DataFrame(index=ad.raw.var_names)
    else:
        work_X = require_layer(ad, layer, modality=modality)
        work_var = pd.DataFrame(index=ad.var_names)

    if hasattr(work_X, "to_memory"):
        work_X = work_X.to_memory()
    # Avoid O(n_chunks * nnz) CSR column slicing inside scanpy's wilcoxon ranker.
    if (
        method == "wilcoxon"
        and sp.isspmatrix_csr(work_X)
        and work_X.shape[0] > 0
        and work_X.shape[1] > max(_WILCOXON_CHUNK_CELLS // work_X.shape[0], 1)
    ):
        work_X = work_X.tocsc()

    tmp_obs = pd.DataFrame({groupby: grp_series}, index=ad.obs_names)
    tmp_uns = {"log1p": ad.uns["log1p"]} if "log1p" in ad.uns else {}
    tmp = AnnData(X=work_X, obs=tmp_obs, var=work_var, uns=tmp_uns)
    sc.tl.rank_genes_groups(
        tmp, groupby=groupby, method=method, n_genes=n_top,
        key_added=key_added, use_raw=False, layer=None,
    )

    if copy:
        ldata = safe_copy(ldata)
        ad = ldata.require(modality)
    ad.uns[key_added] = tmp.uns[key_added]
    return ldata if copy else None
