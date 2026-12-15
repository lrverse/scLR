"""Cross-modality cell-order repair."""

from __future__ import annotations

from lrdata import LongData


def sync(ldata: LongData) -> None:
    """Reorder every modality (and global ``obs``/``obsm``/``obsp``) to ``mod["gene"]``'s cell order, in place.

    Thin alias for ``ldata.align_to("gene")``. Raises ``ValueError`` when a
    modality holds cells absent from ``gene``.
    """
    ldata.align_to("gene")
