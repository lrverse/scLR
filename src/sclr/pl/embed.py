"""Embedding plot wrappers (UMAP, PCA, etc.).

Thin scanpy delegates. scanpy is a hard dependency of scLR (we're
explicitly scanpy-compatible), so no lazy-import dance.
"""

from __future__ import annotations

from typing import Any

import scanpy as sc

from lrdata import LongData
from sclr.pl._palettes import OMICVERSE_28


def umap(
    ldata: LongData,
    *,
    color: Any = None,
    modality: str = "gene",
    **kwargs: Any,
) -> Any:
    """Plot a UMAP for one modality. Thin wrapper over :func:`scanpy.pl.umap`.

    Parameters
    ----------
    ldata
        :class:`LongData` whose ``mod[modality].obsm["X_umap"]`` exists
        (run ``sc.tl.umap`` first).
    color
        Forwarded to :func:`scanpy.pl.umap`. Usually an obs column name
        (e.g. ``"leiden"``) or a gene symbol.
    modality
        Which modality's AnnData to read the UMAP coords from.
        Default ``"gene"``.
    **kwargs
        Forwarded to :func:`scanpy.pl.umap`.

    Raises
    ------
    ValueError
        ``modality`` not in ``ldata.mod``.
    """
    if modality not in ldata.mod:

        raise ValueError("pl.umap" + f" requires modality {modality!r}.")
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("legend_loc", "right margin")
    kwargs.setdefault("palette", list(OMICVERSE_28))
    return sc.pl.umap(ldata.mod[modality], color=color, **kwargs)
