"""Protein-domain bars in AA coordinates.

Draws one horizontal track per transcript with the protein-domain
annotations as colored bars. Uses the catalog's CDS table to derive
the CDS length per transcript, and the caller-supplied ``domains``
DataFrame to position domains within the AA range
``[1, cds_length / 3]``.

This module deliberately does NOT fetch from Ensembl / InterPro on its
own — pulling from a network during plotting violates the "no hidden
I/O" principle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

import ggplot2_py as gg

from lrdata import LongData
from sclr.pl._utils import require_catalog
from ggtracks import geom_range, track_palettes, theme_tracks, PUB_BASE_SIZE
from ggtracks import finalize_gg, natural_height


def protein_domains(
    ldata: LongData,
    transcripts: Sequence[str],
    domains: pd.DataFrame,
    *,
    domain_col: str = "name",
    start_aa_col: str = "start_aa",
    end_aa_col: str = "end_aa",
    tx_id_col: str = "tx_id",
    max_domains: int = 12,
    show_aa_ticks: bool = True,
    palette: str = "ggtracks",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Protein-domain track in amino-acid coordinates (Biobabel grammar).

    One row per transcript: a thin backbone (``geom_segment`` from AA 1 to
    the CDS length) overlaid with domain boxes (:func:`geom_range`) spanning
    ``start_aa``→``end_aa``, filled by domain. Demonstrates that
    ``GeomRange`` is coordinate-generic — here the x axis is amino-acid
    position, not genomic. Returns a composable ``ggplot``.

    Parameters
    ----------
    ldata
        Container with a catalog carrying a ``cds`` table — backbone
        lengths come from it, so a catalog without CDS raises.
    transcripts
        Transcripts to draw, one row each, in this order. Must be
        non-empty.
    domains
        Domain annotation table. scLR does not predict domains; supply
        them from InterPro, Pfam or similar.
    domain_col, start_aa_col, end_aa_col, tx_id_col
        Column names in ``domains`` for the domain label, its
        amino-acid start and end, and the transcript it belongs to —
        renameable so an upstream table can be passed unmodified.
    max_domains
        Keep at most this many distinct domain types; the rest are
        dropped so the fill palette stays readable.
    show_aa_ticks
        Draw the amino-acid position axis.
    palette
        ggtracks palette for the domain fills.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path; sizing matches what the
        notebook renders. There is no ``show=``: the ``ggplot`` is
        always returned and renders itself once as the cell result.

    Returns
    -------
    GGPlot
    """
    require_catalog(ldata, "protein_domains")
    cat = ldata.catalog
    if not transcripts:
        raise ValueError("pl.protein_domains: `transcripts` is empty.")
    if cat.cds is None or cat.cds.empty:
        raise ValueError(
            "pl.protein_domains: catalog has no CDS table — cannot determine "
            "AA spans. Pass a GTF with CDS features to TranscriptCatalog.from_gtf."
        )
    for col in (tx_id_col, domain_col, start_aa_col, end_aa_col):
        if col not in domains.columns:
            raise ValueError(
                f"pl.protein_domains: domains is missing column {col!r}; "
                f"saw {list(domains.columns)!r}."
            )

    aa_lengths = _cds_aa_lengths(cat, transcripts)
    domain_names = list(domains[domain_col].astype(str).unique())
    if len(domain_names) > max_domains:
        kept = set(domain_names[:max_domains])
        levels = list(domain_names[:max_domains]) + ["_other"]
    else:
        kept = set(domain_names)
        levels = domain_names

    y_levels = list(reversed([str(t) for t in transcripts]))  # first tx on top
    backbone, dom = [], []
    for tx in transcripts:
        aa_len = aa_lengths.get(tx)
        if aa_len is None:
            raise ValueError(
                f"pl.protein_domains: transcript {tx!r} has no CDS rows in catalog.cds."
            )
        backbone.append({"x": 1, "xend": int(aa_len), "y": str(tx)})
        rows = domains[domains[tx_id_col].astype(str) == str(tx)]
        for _, r in rows.iterrows():
            s, e = int(r[start_aa_col]), int(r[end_aa_col])
            if s <= 0 or e <= 0 or e < s:
                continue
            s = max(1, min(s, aa_len))
            e = max(1, min(e, aa_len))
            name = str(r[domain_col])
            dom.append({"xstart": s, "xend": e + 1, "y": str(tx),
                        "domain": name if name in kept else "_other"})
    bb, dd = pd.DataFrame(backbone), pd.DataFrame(dom)
    for d in (bb, dd):
        if not d.empty:
            d["y"] = pd.Categorical(d["y"], categories=y_levels, ordered=True)

    # GeomRange uses xstart/xend; extend the (plain, AA) x scale instance to
    # recognise xstart so the range trains/positions correctly.
    sx = gg.scale_x_continuous(name="Amino acid position")
    if "xstart" not in sx.aesthetics:
        sx.aesthetics = list(sx.aesthetics) + ["xstart"]
    fill_vals = dict(zip(levels, track_palettes(palette, n=len(levels))))

    p = gg.ggplot()
    if not bb.empty:
        p = p + gg.geom_segment(gg.aes(x="x", xend="xend", y="y", yend="y"),
                                data=bb, colour="lightgray", linewidth=0.6)
    if not dd.empty:
        p = p + geom_range(gg.aes(xstart="xstart", xend="xend", y="y", fill="domain"),
                           data=dd, height=0.6)
    p = (
        p
        + sx
        + gg.scale_fill_manual(values=fill_vals, name=domain_col)
        + gg.labs(title="Protein domains", x="Amino acid position", y="")
        + theme_tracks(base_size)
    )
    if not show_aa_ticks:
        p = p + gg.theme(axis_text_x=gg.element_blank(), axis_ticks_x=gg.element_blank())
    return finalize_gg(p, save=save, height=natural_height(p) + 0.26 * len(transcripts))


def _cds_aa_lengths(catalog, transcripts: Sequence[str]) -> dict[str, int]:
    """Sum CDS nucleotide spans per tx → divide by 3 → AA length."""
    out: dict[str, int] = {}
    by_tx = {
        str(k): v for k, v in catalog.cds.groupby("tx_id", sort=False)
    }
    for tx in transcripts:
        df = by_tx.get(tx)
        if df is None:
            continue
        # GTF CDS coords are 1-based inclusive on both ends.
        nt = int((df["end"] - df["start"] + 1).sum())
        out[tx] = max(nt // 3, 1)
    return out
