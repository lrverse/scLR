"""Catalog → ggtracks adapters for one gene.

They build the :class:`~ggtracks.GenomicMapper` and tidy feature frames.

The catalog is 1-based inclusive; ggtracks is 1-based half-open, so every
frame built here carries ``xstart = start`` and ``xend = end + 1``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import pandas as pd
from ggtracks import GenomicMapper, to_intron

__all__ = ["gene_features", "mapper_from_gene"]

_UTR_FEATURE = {"5p": "five_prime_utr", "3p": "three_prime_utr"}


def mapper_from_gene(
    catalog,
    gene_id: str,
    *,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    pad: int = 0,
) -> GenomicMapper:
    """Build a :class:`~ggtracks.GenomicMapper` from a gene's exon union.

    Parameters
    ----------
    catalog
        A :class:`~lrdata.TranscriptCatalog`.
    gene_id
        Index value into ``catalog.genes``.
    intron_mode, intron_scale, target_gap_width
        Intron compression: ``"scale"`` multiplies each intron by
        ``intron_scale``; ``"clamp"`` caps each at ``target_gap_width`` bp.
    pad
        Widen the drawn span by this many bp on each side.

    Returns
    -------
    GenomicMapper
        Shared by every track drawn for the gene.
    """
    exons = catalog.exons_of(catalog.transcripts_of_gene(gene_id))
    if exons.empty:
        msg = f"gene {gene_id!r} has no exons in the catalog."
        raise ValueError(msg)
    starts = exons["start"].astype(int).to_numpy()
    ends = exons["end"].astype(int).to_numpy() + 1
    intervals = list(zip(starts.tolist(), ends.tolist(), strict=False))
    if pad > 0:
        lo, hi = int(starts.min()), int(ends.max())
        intervals += [(max(0, lo - pad), lo), (hi, hi + pad)]
    return GenomicMapper.from_intervals(
        intervals, intron_mode=intron_mode, intron_scale=intron_scale,
        target_gap_width=target_gap_width,
    )


def gene_features(catalog, tx_ids: Iterable[str]) -> pd.DataFrame:
    """Tidy feature frame of ``tx_ids`` in ggtracks coordinates.

    Parameters
    ----------
    catalog
        A :class:`~lrdata.TranscriptCatalog`.
    tx_ids
        Transcripts to include.

    Returns
    -------
    pandas.DataFrame
        Columns ``tx_id``, ``feature`` (``exon``, ``CDS``,
        ``five_prime_utr``, ``three_prime_utr``, ``intron``), ``strand``,
        ``xstart``, ``xend``. UTRs are derived as ``exon ∖ CDS`` for coding
        transcripts; introns are the gaps between a transcript's exons.
    """
    tx_ids = list(tx_ids)
    exons = catalog.exons_of(tx_ids)
    parts = [exons.assign(feature="exon")]
    if catalog.cds is not None:
        cds = catalog.cds[catalog.cds["tx_id"].isin(tx_ids)]
        parts.append(cds.assign(feature="CDS"))
        coding_txs = pd.unique(cds["tx_id"])
        if len(coding_txs):
            utr = catalog.utrs_of(coding_txs)
            if not utr.empty:
                parts.append(utr.assign(feature=utr["side"].map(_UTR_FEATURE)))
    df = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame({
        "tx_id": df["tx_id"].astype(str),
        "feature": df["feature"],
        "xstart": df["start"].astype(int),
        "xend": df["end"].astype(int) + 1,
    })
    strand = (
        exons.groupby(exons["tx_id"].astype(str))["strand"].first()
        if "strand" in exons.columns else pd.Series(dtype=object)
    )
    out["strand"] = out["tx_id"].map(strand).fillna("+").astype(str)
    introns = to_intron(out[out["feature"] == "exon"], group_var="tx_id")
    return pd.concat([out, introns.assign(feature="intron")], ignore_index=True)
