"""Transcript structure ("gene model") tracks — built on the Biobabel grammar.

One row per transcript: the classic gene model — UTRs as half-height
boxes, CDS as full-height boxes (or whole exons full-height for
non-coding transcripts), introns as connecting lines with strand
arrows. Transcripts are ranked by exonic length (longest on top).

Coordinates are authored in **true genomic space**; intron compression
is supplied by :func:`ggtracks.scale_x_genomic` over a
:class:`ggtracks.GenomicMapper` built from the gene's exon union in the
``lrdata`` catalog (via :func:`~sclr.pl._coords.mapper_from_gene`), so the
x axis shows genomic tick labels while long introns are compressed —
without it, real genes >50 kb leave exons as sub-pixel slivers.

This is a Biobabel (ggplot2-python) figure: it returns a composable
``ggplot`` rather than a matplotlib ``Axes``. The per-transcript
abundance **side bar** (former ``side_bar=`` argument) now lives in
:func:`sclr.pl.browser` as an aligned facet column — pass tracks to the
browser to compose it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

import ggplot2_py as gg

from ggtracks import GenomicMapper
from sclr.pl._coords import mapper_from_gene
from lrdata import LongData
from sclr.pl._utils import require_catalog, resolve_transcripts_for_gene
from ggtracks import (
    geom_range,
    geom_intron,
    to_intron,
    scale_x_genomic,
)
from ggtracks import finalize_gg, natural_height
from ggtracks import theme_tracks, PUB_BASE_SIZE


def _exon_length(cat, tx_id: str) -> int:
    ex = cat.get_exons(tx_id)
    if ex.empty:
        return 0
    return int((ex["end"].astype(int) - ex["start"].astype(int) + 1).sum())


def _n_reads_per_tx(
    ldata: LongData,
    *,
    tx_ids: Sequence[str],
    layer: Optional[str],
) -> pd.Series:
    """Sum per-transcript reads across all cells (``layer=None`` uses ``X``)."""
    if "transcript" not in ldata.mod:
        raise ValueError("pl.tracks: ldata has no transcript modality.")
    tx_ad = ldata.mod["transcript"]
    if layer is None:
        X = tx_ad.X
    else:
        if layer not in tx_ad.layers:
            raise ValueError(
                f"pl.tracks: layer {layer!r} not found in "
                f"mod['transcript'].layers (have: {list(tx_ad.layers)!r})."
            )
        X = tx_ad.layers[layer]
    if sp.issparse(X):
        totals = np.asarray(X.sum(axis=0)).ravel()
    else:
        totals = np.asarray(X).sum(axis=0)
    return pd.Series(totals, index=tx_ad.var_names, dtype=float).reindex(list(tx_ids))


def tracks(
    ldata: LongData,
    gene: str,
    *,
    transcripts: Optional[Sequence[str]] = None,
    show_cds: bool = True,
    show_utr: bool = True,
    mapper: Optional[GenomicMapper] = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    collapse_introns: bool = True,
    rank_by: Literal["exon_length", "name", "none"] = "exon_length",
    productivity_col: Optional[str] = "productivity",
    productivity_label_suffix: bool = True,
    exon_color: str = "#4F7DB3",
    cds_color: str = "#E1812B",
    utr_color: str = "#B7C9E2",
    intron_style: Literal["line", "chevron"] = "line",
    box_linewidth: float = 0.1,
    box_color: str = "grey30",
    intron_color: str = "grey30",
    show_n_reads: bool = False,
    n_reads_layer: Optional[str] = None,
    n_reads_fmt: str = "{:,d}",
    side_bar: Optional[str] = None,
    base_size: float = PUB_BASE_SIZE,
    save: Union[str, Path, None] = None,
):
    """Draw transcript exon/CDS/UTR tracks for a single gene.

    Parameters
    ----------
    ldata
        Container with a catalog; exon / CDS / UTR geometry is read
        from it, not from any matrix.
    gene
        Gene ID (must be in ``ldata.catalog.genes.index``).
    transcripts
        Subset of transcript IDs. ``None`` draws all transcripts of
        ``gene``.
    show_cds, show_utr
        Overlay CDS / UTR. UTRs are derived as ``exon ∖ cds`` when the
        catalog has no explicit ``utr`` table (see
        :meth:`TranscriptCatalog.get_utr`).
    mapper
        :class:`GenomicMapper` for intron-compressed display. When
        ``None`` (default) one is built from the gene's exon union via
        ``mapper_from_gene`` using *intron_mode* / *intron_scale*
        / *target_gap_width* / *collapse_introns*. Pass an explicit
        mapper to share the x-axis with other tracks.
    intron_mode
        ``"scale"`` (multiplicative ``intron_scale``) or ``"clamp"``
        (absolute ``target_gap_width``, ggtranscript ``shorten_gaps``-style).
    intron_scale, target_gap_width, collapse_introns
        The compression amounts ``intron_mode`` selects between, and
        whether introns are collapsed at all. Ignored when an explicit
        ``mapper`` is passed.
    rank_by
        Row order: ``"exon_length"`` (longest isoform on top, default),
        ``"name"`` (alphabetical), or ``"none"`` (input order).
    productivity_col, productivity_label_suffix
        Annotate each row label with a productivity tag (PRO/PTC/NST/NGO)
        from this ``catalog.transcripts`` column.
    exon_color, cds_color, utr_color
        Fill colours for the three feature classes.
    intron_style
        ``"line"`` (strand-arrow) or ``"chevron"`` (IGV peak).
    box_linewidth, box_color, intron_color
        Outline width and colour of the feature boxes, and the colour
        of the intron line.
    show_n_reads
        Write each transcript's total read count at the right edge.
    n_reads_layer
        Transcript-modality layer those counts come from. ``None``
        reads ``.X``.
    n_reads_fmt
        Format string applied to each count.
    base_size
        ggtracks base font size.
    side_bar
        Deprecated here — raises, pointing to :func:`sclr.pl.browser`.
    save
        Write the figure to this path; sizing matches what the
        notebook renders. There is no ``show=``: the ``ggplot`` is
        always returned and renders itself once as the cell result.

    Returns
    -------
    ggplot2_py.ggplot
        The composable gene-model figure.
    """
    if side_bar is not None:
        raise NotImplementedError(
            "pl.tracks: the abundance side bar moved to pl.browser, which "
            "aligns it as a facet column next to the gene model. Call "
            "pl.browser(..., side_bar=...) instead."
        )

    require_catalog(ldata, "tracks")
    cat = ldata.catalog
    tx_ids = list(resolve_transcripts_for_gene(ldata, gene, transcripts))

    if mapper is None:
        mapper = mapper_from_gene(
            cat, gene,
            intron_mode=intron_mode,
            intron_scale=intron_scale,
            target_gap_width=target_gap_width,
            collapse_introns=collapse_introns,
        )

    # ---- row order ----------------------------------------------------
    if rank_by == "exon_length":
        tx_ids = sorted(tx_ids, key=lambda t: _exon_length(cat, t), reverse=True)
    elif rank_by == "name":
        tx_ids = sorted(tx_ids)

    prod_lookup: dict[str, str] = {}
    if productivity_col and productivity_col in cat.transcripts.columns:
        prod_lookup = {
            t: str(cat.transcripts.loc[t, productivity_col])
            for t in tx_ids if t in cat.transcripts.index
        }

    def _ylabel(tx: str) -> str:
        prod = prod_lookup.get(tx, "")
        if productivity_label_suffix and prod and prod != "nan":
            return f"{tx} [{prod}]"
        return tx

    # y is a factor; first category renders at the bottom, so reverse the
    # ranked order to put the top-ranked (longest) transcript on top.
    ylabels = [_ylabel(t) for t in tx_ids]
    y_levels = list(reversed(ylabels))

    # ---- tidy feature / intron tables (genomic coords) ----------------
    full_rows: list[dict] = []   # CDS (coding) or whole exons (non-coding)
    utr_rows: list[dict] = []
    intron_frames: list[pd.DataFrame] = []

    for tx in tx_ids:
        ex = cat.get_exons(tx)
        if ex.empty:
            continue
        ylab = _ylabel(tx)
        strand = str(ex["strand"].iloc[0]) if "strand" in ex.columns else "+"

        cds = cat.get_cds(tx) if show_cds else pd.DataFrame()
        coding = cds is not None and not cds.empty

        if coding:
            for _, c in cds.iterrows():
                full_rows.append({"xstart": int(c["start"]), "xend": int(c["end"]) + 1,
                                  "y": ylab, "feature": "CDS"})
            if show_utr:
                for _, u in cat.get_utr(tx).iterrows():
                    utr_rows.append({"xstart": int(u["start"]), "xend": int(u["end"]) + 1,
                                     "y": ylab, "feature": "UTR"})
        else:
            for _, e in ex.iterrows():
                full_rows.append({"xstart": int(e["start"]), "xend": int(e["end"]) + 1,
                                  "y": ylab, "feature": "exon"})

        # introns from the exon boxes (connect adjacent exons)
        ex_boxes = pd.DataFrame({
            "xstart": ex["start"].astype(int).to_numpy(),
            "xend": ex["end"].astype(int).to_numpy() + 1,
        })
        intr = to_intron(ex_boxes)
        if not intr.empty:
            intr = intr.assign(y=ylab, strand=strand)
            intron_frames.append(intr)

    full_df = pd.DataFrame(full_rows)
    utr_df = pd.DataFrame(utr_rows)
    intron_df = (
        pd.concat(intron_frames, ignore_index=True) if intron_frames else pd.DataFrame()
    )

    # categorical y with explicit order
    for d in (full_df, utr_df, intron_df):
        if not d.empty:
            d["y"] = pd.Categorical(d["y"], categories=y_levels, ordered=True)

    # ---- assemble plot ------------------------------------------------
    fill_values = {"CDS": cds_color, "UTR": utr_color, "exon": exon_color}
    present_features = []
    if not full_df.empty:
        present_features += list(pd.unique(full_df["feature"]))
    if not utr_df.empty:
        present_features += list(pd.unique(utr_df["feature"]))
    fill_values = {k: v for k, v in fill_values.items() if k in set(present_features)}

    p = gg.ggplot()
    if not utr_df.empty:
        p = p + geom_range(
            gg.aes(xstart="xstart", xend="xend", y="y", fill="feature"),
            data=utr_df, height=0.25, colour=box_color, linewidth=box_linewidth,
        )
    if not full_df.empty:
        p = p + geom_range(
            gg.aes(xstart="xstart", xend="xend", y="y", fill="feature"),
            data=full_df, height=0.5, colour=box_color, linewidth=box_linewidth,
        )
    if not intron_df.empty:
        p = p + geom_intron(
            gg.aes(xstart="xstart", xend="xend", y="y", strand="strand"),
            data=intron_df, inherit_aes=False, style=intron_style, colour=intron_color,
        )

    p = (
        p
        + scale_x_genomic(mapper)
        + gg.scale_fill_manual(values=fill_values, name="feature")
        + gg.labs(title=gene, x="Genomic position", y="")
        + theme_tracks(base_size)
    )

    if show_n_reads:
        n_reads = _n_reads_per_tx(ldata, tx_ids=tx_ids, layer=n_reads_layer)
        right = float(mapper.genomic_extent[1])
        lab_rows = [
            {"x": right, "y": _ylabel(t), "label": n_reads_fmt.format(int(n_reads.get(t, 0)))}
            for t in tx_ids
        ]
        lab_df = pd.DataFrame(lab_rows)
        lab_df["y"] = pd.Categorical(lab_df["y"], categories=y_levels, ordered=True)
        p = p + gg.geom_text(
            gg.aes(x="x", y="y", label="label"),
            data=lab_df, inherit_aes=False, hjust=0.0, size=2.6,
        )

    return finalize_gg(p, save=save, height=natural_height(p) + 0.24 * len(tx_ids))
