"""Spatial-coordinate utilities for :class:`~sclr.LongData`."""

from __future__ import annotations

from lrdata import LongData


def mirror_obsm(ldata: LongData, key: str = "spatial") -> None:
    """Replicate ``ldata.mod["gene"].obsm[key]`` onto every other modality, in place.

    Spatial coordinates are attached to a single modality (``gene``) by the
    reader, but per-modality spatial plots read each modality's own
    ``obsm``. This propagates the coords so plots / analyses on the
    ``transcript`` / ``junction`` / … modalities can position cells too.

    Silently no-ops when ``gene`` is absent or ``key`` is not on
    ``gene.obsm`` — chained pipelines call this after a coordinate-attach
    step but should not fail when coords are not present yet.
    """
    if "gene" not in ldata.mod:
        return
    gene = ldata.mod["gene"]
    if key not in gene.obsm:
        return
    coords = gene.obsm[key]
    for name, adata in ldata.mod.items():
        if name == "gene":
            continue
        adata.obsm[key] = coords.copy() if hasattr(coords, "copy") else coords
