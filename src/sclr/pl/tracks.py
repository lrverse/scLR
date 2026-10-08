"""Transcript-structure tracks for one gene, on the ggtracks grammar."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import ggplot2_py as gg
import pandas as pd
from ggtracks import (
    FEATURE_COLOURS,
    PUB_BASE_SIZE,
    GenomicMapper,
    finalize_gg,
    geom_intron,
    geom_range,
    natural_height,
    rank_transcripts,
    scale_x_genomic,
    theme_tracks,
)
from lrdata import LongData

from sclr.pl._coords import gene_features, mapper_from_gene
from sclr.pl._utils import resolve_transcripts_for_gene

_FEATURE_FILL = {
    "CDS": FEATURE_COLOURS["cds"],
    "UTR": FEATURE_COLOURS["exon"],
    "exon": FEATURE_COLOURS["signal"],
}


def _transcript_model_layers(feat: pd.DataFrame) -> list:
    """Build the ggplot layers of a transcript model from a ``gene_features`` frame.

    The frame is a :func:`~sclr.pl._coords.gene_features` result that also
    carries ``y`` (and any facet column). The layers are
    UTR half-boxes, CDS / non-coding exon boxes, strand-arrow introns and
    the fill scale.
    """
    coding = set(feat.loc[feat["feature"] == "CDS", "tx_id"])
    kind = feat["feature"].replace({"five_prime_utr": "UTR", "three_prime_utr": "UTR"})
    f = feat.assign(feature=kind)
    f = f[~(f["feature"].eq("exon") & f["tx_id"].isin(coding))]
    aes = gg.aes(xstart="xstart", xend="xend", y="y", fill="feature")
    layers = []
    utr, full, intr = (f[f["feature"] == "UTR"], f[f["feature"].isin(["CDS", "exon"])],
                       f[f["feature"] == "intron"])
    if len(utr):
        layers.append(geom_range(aes, data=utr, height=0.25, colour="white", linewidth=0.3))
    if len(full):
        layers.append(geom_range(aes, data=full, height=0.5, colour="white", linewidth=0.3))
    if len(intr):
        layers.append(geom_intron(
            gg.aes(xstart="xstart", xend="xend", y="y", strand="strand"),
            data=intr, inherit_aes=False, colour=FEATURE_COLOURS["intron"],
        ))
    present = set(f["feature"])
    layers.append(gg.scale_fill_manual(
        values={k: v for k, v in _FEATURE_FILL.items() if k in present}, name="feature",
    ))
    return layers


def tracks(
    ldata: LongData,
    gene: str,
    *,
    transcripts: Sequence[str] | None = None,
    mapper: GenomicMapper | None = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    productivity_col: str | None = "productivity",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Draw transcript exon / CDS / UTR tracks for one gene, longest isoform on top.

    Parameters
    ----------
    ldata
        Container with a catalog.
    gene
        Gene id in ``ldata.catalog.genes``.
    transcripts
        Subset of transcript ids; ``None`` draws all of the gene's.
    mapper
        :class:`~ggtracks.GenomicMapper` to share an x axis with other
        tracks; ``None`` builds one from the gene with the three controls
        below (see :func:`sclr.pl.mapper_from_gene`).
    intron_mode, intron_scale, target_gap_width
        Intron compression for the default mapper.
    productivity_col
        ``catalog.transcripts`` column appended to each row label as
        ``[PRO]`` etc.; ``None`` or an absent column adds nothing.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
        The composable gene-model figure.
    """
    if ldata.catalog is None:
        msg = "ldata.catalog is required to draw transcript structure."
        raise ValueError(msg)
    cat = ldata.catalog
    tx_ids = resolve_transcripts_for_gene(ldata, gene, transcripts)
    if mapper is None:
        mapper = mapper_from_gene(
            cat, gene, intron_mode=intron_mode, intron_scale=intron_scale,
            target_gap_width=target_gap_width,
        )
    feat = gene_features(cat, tx_ids)
    order = rank_transcripts(feat, by="length")
    labels = pd.Series(order, index=order, dtype=object)
    if productivity_col and productivity_col in cat.transcripts.columns:
        prod = cat.transcripts[productivity_col].reindex(order).dropna().astype(str)
        labels[prod.index] = labels[prod.index] + " [" + prod + "]"
    feat["y"] = pd.Categorical(
        feat["tx_id"].map(labels), categories=labels[::-1].tolist(), ordered=True,
    )
    p = gg.ggplot()
    for layer in _transcript_model_layers(feat):
        p = p + layer
    p = (
        p
        + scale_x_genomic(mapper)
        + gg.labs(title=gene, x="Genomic position", y="")
        + theme_tracks(base_size)
    )
    return finalize_gg(p, save=save, height=natural_height(p) + 0.24 * len(order))
