"""Catalog-aware bridge to the container-agnostic :mod:`ggtracks` mapper.

``ggtracks.GenomicMapper`` is intentionally decoupled from any data
container: it builds from plain ``(start, end)`` intervals. scLR knows how
to turn a gene into those intervals via a
:class:`~lrdata.TranscriptCatalog`, so that catalog-coupled step lives here
rather than in ``ggtracks``.

This is the single place scLR translates a catalog gene into a display
coordinate system; every plotting module calls :func:`mapper_from_gene`.
"""

from __future__ import annotations

from typing import Literal

from ggtracks import GenomicMapper

__all__ = ["mapper_from_gene"]


def mapper_from_gene(
    catalog,
    gene_id: str,
    *,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    intron_min: int = 20,
    exon_scale: float | Literal["none"] = 1.0,
    collapse_introns: bool = True,
    pad: int = 0,
) -> GenomicMapper:
    """Build a :class:`~ggtracks.GenomicMapper` from a gene's exon union.

    Parameters
    ----------
    catalog
        A :class:`~lrdata.TranscriptCatalog`.
    gene_id
        Index value into ``catalog.genes``.
    pad
        Extend the display region by this many bp on each side (widens the
        flanking exons before intron compression).

    Raises
    ------
    KeyError
        ``gene_id`` not in catalog.
    ValueError
        ``gene_id`` has no transcripts or no exons.
    """
    if gene_id not in catalog.genes.index:
        raise KeyError(f"mapper_from_gene: gene_id={gene_id!r} not in catalog.")
    tx_for_gene = catalog.transcripts[catalog.transcripts["gene_id"] == gene_id]
    if tx_for_gene.empty:
        raise ValueError(
            f"mapper_from_gene: gene_id={gene_id!r} has no transcripts in catalog."
        )
    tx_ids = set(tx_for_gene.index)
    exons_subset = catalog.exons[catalog.exons["tx_id"].isin(tx_ids)]
    if exons_subset.empty:
        raise ValueError(
            f"mapper_from_gene: gene_id={gene_id!r} has no exons in catalog.exons."
        )
    # catalog end is inclusive; ggtracks intervals are half-open.
    starts = exons_subset["start"].astype(int).to_numpy()
    ends = exons_subset["end"].astype(int).to_numpy() + 1
    intervals = list(zip(starts.tolist(), ends.tolist()))
    if pad > 0:
        # Widen only the extreme flanks; from_intervals re-merges, so this is
        # equivalent to merging first and padding the outermost span.
        imin = min(range(len(intervals)), key=lambda i: intervals[i][0])
        imax = max(range(len(intervals)), key=lambda i: intervals[i][1])
        s0, e0 = intervals[imin]
        intervals[imin] = (max(0, s0 - pad), e0)
        s1, e1 = intervals[imax]
        intervals[imax] = (s1, e1 + pad)
    return GenomicMapper.from_intervals(
        intervals,
        intron_mode=intron_mode,
        intron_scale=intron_scale,
        target_gap_width=target_gap_width,
        intron_min=intron_min,
        exon_scale=exon_scale,
        collapse_introns=collapse_introns,
    )
