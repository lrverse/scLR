"""UMAP of one modality via :func:`scanpy.pl.umap`."""

from __future__ import annotations

from typing import Any

import scanpy as sc
from lrdata import LongData

from sclr.pl._palettes import SCLR_28


def umap(
    ldata: LongData,
    *,
    color: Any = None,
    modality: str = "gene",
    **kwargs: Any,
) -> Any:
    """UMAP of ``mod[modality]`` (``obsm['X_umap']`` from ``sc.tl.umap``).

    Parameters
    ----------
    ldata
        Container whose ``mod[modality].obsm['X_umap']`` exists.
    color
        ``obs`` column or feature name, forwarded to :func:`scanpy.pl.umap`.
    modality
        Modality holding the embedding.
    kwargs
        Forwarded to :func:`scanpy.pl.umap`.

    Returns
    -------
    Whatever :func:`scanpy.pl.umap` returns.
    """
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("legend_loc", "right margin")
    kwargs.setdefault("palette", list(SCLR_28))
    return sc.pl.umap(ldata.require(modality), color=color, **kwargs)
