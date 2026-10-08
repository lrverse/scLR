"""Per-cluster marker discovery via :func:`scanpy.tl.rank_genes_groups`."""

from __future__ import annotations

from lrdata import LongData

__all__ = ["markers"]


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
        Container; the ranking runs on ``ldata.mod[modality]``.
    groupby
        Column of ``ldata.mod['gene'].obs``; copied onto the target
        modality's ``obs`` (Categorical level order preserved).
    modality
        Modality to rank features on.
    method
        Forwarded to :func:`scanpy.tl.rank_genes_groups`.
    n_top
        Markers kept per group (scanpy's ``n_genes``).
    key_added
        Key under ``ldata.mod[modality].uns``.
    use_raw, layer
        Forwarded to scanpy.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod[modality].uns[key_added]`` holds
    scanpy's ``rank_genes_groups`` record arrays (``names``, ``scores``,
    ``pvals``, ``pvals_adj``, ``logfoldchanges``).
    """
    import scanpy as sc

    if copy:
        ldata = ldata.copy()
    ad = ldata.require(modality)
    # Assigning the Series aligns on obs_names and keeps a Categorical's
    # level order, which scanpy uses for the group order of the result.
    ad.obs[groupby] = ldata.require("gene").obs[groupby]
    sc.tl.rank_genes_groups(
        ad, groupby=groupby, method=method, n_genes=n_top,
        key_added=key_added, use_raw=use_raw, layer=layer,
    )
    return ldata if copy else None
