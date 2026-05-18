"""Protein-domain bars in AA coordinates.

DESIGN §9.2. Draws one horizontal track per transcript with the
protein-domain annotations as colored bars. Uses the catalog's CDS
table to derive the CDS length per transcript, and the caller-supplied
``custom_domains`` DataFrame to position domains within the AA range
``[1, cds_length / 3]``.

This module deliberately does NOT fetch from Ensembl / InterPro on
its own — pulling from a network during plotting violates Principle 1
("no hidden I/O"). A future ``ext.protein_domains`` wrapper can wrap
the network calls and feed this plot the resulting DataFrame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import _finalize_ax, require_catalog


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
    palette: PaletteSpec = "omicverse28",
    ax: Optional[Axes] = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Axes:
    """Render per-transcript protein-domain bars in AA coordinates.

    Parameters
    ----------
    ldata
        :class:`LongData` with a catalog (CDS table required — without
        a CDS we don't know each transcript's AA span).
    transcripts
        Transcripts to draw, top to bottom. Each must be in
        ``catalog.transcripts.index`` and have CDS rows in
        ``catalog.cds``.
    domains
        DataFrame with one row per (transcript, domain). Must carry
        the columns named by ``tx_id_col`` / ``domain_col`` /
        ``start_aa_col`` / ``end_aa_col``. AA coordinates are 1-based.
    domain_col, start_aa_col, end_aa_col, tx_id_col
        Column names; defaults match the convention used by
        ext.protein_domains (when it lands) and InterPro CSVs.
    max_domains
        Cap on distinct domain NAMES — the rest are pooled into an
        "other" bucket to keep the legend readable. Default 12.
    show_aa_ticks
        Add x-axis ticks at every 100 AA. False = no ticks (e.g. when
        stacked under another panel).
    palette
        Palette / matplotlib colormap name for per-domain colors.
    ax
        Existing axes. When None, creates ``(8, 0.5 * n + 0.4)``.
    show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValidationError
        Missing column on ``domains``; transcript without CDS rows;
        empty ``transcripts`` list.
    """
    require_catalog(ldata, "pl.protein_domains")
    cat = ldata.catalog
    if not transcripts:
        raise ValidationError("pl.protein_domains: `transcripts` is empty.")
    if cat.cds is None or cat.cds.empty:
        raise ValidationError(
            "pl.protein_domains: catalog has no CDS table — cannot "
            "determine AA spans. Pass a GTF with CDS features to "
            "TranscriptCatalog.from_gtf."
        )
    for col in (tx_id_col, domain_col, start_aa_col, end_aa_col):
        if col not in domains.columns:
            raise ValidationError(
                f"pl.protein_domains: domains is missing column {col!r}; "
                f"saw {list(domains.columns)!r}."
            )

    aa_lengths = _cds_aa_lengths(cat, transcripts)

    # Determine the global AA axis (longest CDS).
    global_aa = int(max(aa_lengths.values())) if aa_lengths else 1

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.5 * len(transcripts) + 0.4))

    domain_names = list(domains[domain_col].astype(str).unique())
    if len(domain_names) > max_domains:
        kept = set(domain_names[:max_domains])
        domain_names_palette = list(kept) + ["_other"]
    else:
        kept = set(domain_names)
        domain_names_palette = domain_names

    color_lookup = resolve_palette(domain_names_palette, palette)

    for y, tx_id in enumerate(transcripts):
        aa_len = aa_lengths.get(tx_id)
        if aa_len is None:
            raise ValidationError(
                f"pl.protein_domains: transcript {tx_id!r} has no CDS "
                f"rows in catalog.cds."
            )
        # Backbone line.
        ax.plot([1, aa_len], [y, y], color="lightgray", linewidth=0.6, zorder=1)
        rows = domains[domains[tx_id_col].astype(str) == tx_id]
        for _, r in rows.iterrows():
            s = int(r[start_aa_col])
            e = int(r[end_aa_col])
            if s <= 0 or e <= 0 or e < s:
                continue
            s = max(1, min(s, aa_len))
            e = max(1, min(e, aa_len))
            name = str(r[domain_col])
            color_key = name if name in kept else "_other"
            ax.add_patch(Rectangle(
                (s, y - 0.30), e - s, 0.60,
                facecolor=color_lookup[color_key],
                edgecolor="black", linewidth=0.4, zorder=2,
            ))

    ax.set_yticks(range(len(transcripts)))
    ax.set_yticklabels(list(transcripts), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(1, global_aa)
    ax.set_xlabel("Amino acid position")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not show_aa_ticks:
        ax.set_xticks([])
    # Legend (deduplicated, capped).
    if color_lookup:
        handles = [
            plt.Line2D([], [], marker="s", linestyle="",
                       markerfacecolor=color_lookup[n], markeredgecolor="black",
                       markersize=8, label=n)
            for n in domain_names_palette
        ]
        ax.legend(handles=handles, fontsize=7, loc="upper right",
                  bbox_to_anchor=(1.18, 1.0), frameon=False)
    return _finalize_ax(ax, show=show, save=save)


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
