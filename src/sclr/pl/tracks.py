"""Transcript structure ("gene model") tracks.

One horizontal track per transcript: exons as filled rectangles, the
gene body as a thin connecting line. Optional CDS / UTR overlays use
darker / lighter rectangles when those tables are present on the
catalog.

When ``mapper=`` is supplied (a :class:`~sclr.core.coords.GenomicMapper`),
all x-coordinates are mapped through it, giving intron-compressed
display by default — without that, real genes >50 kb are unplottable
(exons collapse to sub-pixel slivers). Pass ``mapper=None`` to retain
raw genomic coordinates (older behavior, useful for very small genes).

Productivity styling
--------------------
When ``productivity_col`` is present on ``catalog.transcripts``, the
y-axis label of each track is annotated with its label (PRO/PTC/NST/NGO),
and PTC tracks get a hatched exon fill to make NMD targets visually
obvious. This is faithful to FLAIR's ``plot_isoform_usage.py``
convention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from sclr.core.coords import GenomicMapper
from sclr.core.longdata import LongData
from sclr.pl._utils import (
    _finalize_ax,
    require_catalog,
    resolve_transcripts_for_gene,
)


# Per-productivity style: (face hatch, alpha multiplier). Hatch makes
# PTC visually distinct from PRO; NGO is unfilled outline (no CDS to
# emphasize); NST keeps the default fill but with reduced alpha.
_PRODUCTIVITY_STYLES: dict[str, dict] = {
    "PRO": {"hatch": None, "fill": True, "alpha": 1.0},
    "PTC": {"hatch": "////", "fill": True, "alpha": 0.95},
    "NST": {"hatch": "..", "fill": True, "alpha": 0.7},
    "NGO": {"hatch": None, "fill": False, "alpha": 0.9},
}


def tracks(
    ldata: LongData,
    gene: str,
    *,
    transcripts: Optional[Sequence[str]] = None,
    show_cds: bool = True,
    show_utr: bool = True,
    mapper: Optional[GenomicMapper] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    productivity_col: Optional[str] = "productivity",
    productivity_label_suffix: bool = True,
    exon_color: str = "steelblue",
    cds_color: str = "darkorange",
    utr_color: str = "lightsteelblue",
    intron_color: str = "gray",
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Draw transcript exon/CDS/UTR tracks for a single gene.

    Parameters
    ----------
    gene
        Gene ID (must be in ``ldata.catalog.genes.index``).
    transcripts
        Subset of transcript IDs to draw. ``None`` (default) draws all
        transcripts of ``gene``, alphabetically.
    show_cds, show_utr
        Overlay CDS / UTR if the catalog has those tables. Silently
        skipped when absent.
    mapper
        :class:`~sclr.core.coords.GenomicMapper` for intron-compressed
        display. When ``None`` (default), a mapper is built from the
        gene's exons via ``catalog.coords.from_gene(gene)`` using
        ``intron_scale`` / ``collapse_introns``. Pass an explicit
        mapper to share the x-axis with other plots (e.g. coverage
        stacks).
    intron_scale, collapse_introns
        Forwarded to :meth:`GenomicMapper.from_gene` when ``mapper``
        is not supplied. ``collapse_introns=False`` disables
        compression entirely.
    productivity_col
        Column on ``catalog.transcripts`` whose values style each
        transcript (PRO / PTC / NST / NGO). Pass ``None`` to disable.
    productivity_label_suffix
        When True, append the productivity label to the y-axis tick
        label (e.g. ``"ENST00000XXXXX [PTC]"``).
    exon_color, cds_color, utr_color, intron_color
        Matplotlib colors. Defaults are tuned for the typical gene-body
        visual idiom (mid-blue exon block, orange CDS overlay,
        thin gray intron line, faint UTR).
    ax
        Existing axes to draw on. If ``None``, a new figure/axes is
        created sized to ``(8, 0.4 * n_transcripts + 0.6)`` inches.
    show, save
        Standard finalize hooks. ``show=False`` returns the axes
        without calling :func:`matplotlib.pyplot.show`.

    Returns
    -------
    matplotlib.axes.Axes
        The axes the transcripts were drawn onto.

    Raises
    ------
    CatalogError
        ``ldata`` has no catalog.
    ValidationError
        ``gene`` not in catalog; or ``transcripts`` is an empty list.
    """
    require_catalog(ldata, "tracks")
    cat = ldata.catalog
    tx_ids = resolve_transcripts_for_gene(ldata, gene, transcripts)

    if mapper is None:
        mapper = cat.coords.from_gene(
            gene, intron_scale=intron_scale, collapse_introns=collapse_introns,
        )

    productivity_lookup: dict[str, str] = {}
    if productivity_col and productivity_col in cat.transcripts.columns:
        productivity_lookup = {
            tid: str(val)
            for tid, val in cat.transcripts[productivity_col].items()
        }

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.4 * len(tx_ids) + 0.6))

    for i, tx_id in enumerate(tx_ids):
        exons = cat.get_exons(tx_id)
        if len(exons) == 0:
            continue

        # Map exon coordinates through the mapper.
        ex_starts = exons["start"].astype(int).to_numpy()
        ex_ends = exons["end"].astype(int).to_numpy()
        d_starts = mapper.to_display_array(ex_starts.astype(np.float64))
        d_ends = mapper.to_display_array(ex_ends.astype(np.float64) + 1)
        # gene body line spans the displayed range.
        ax.plot([d_starts.min(), d_ends.max()], [i, i],
                color=intron_color, linewidth=0.6, zorder=1)

        prod = productivity_lookup.get(tx_id, "")
        style = _PRODUCTIVITY_STYLES.get(prod, _PRODUCTIVITY_STYLES["PRO"])

        for ds, de in zip(d_starts, d_ends):
            ax.add_patch(Rectangle(
                (ds, i - 0.30),
                de - ds, 0.60,
                facecolor=exon_color if style["fill"] else "none",
                edgecolor="black",
                hatch=style["hatch"],
                alpha=style["alpha"],
                linewidth=0.4,
                zorder=2,
            ))

        # UTR overlay
        if show_utr and cat.utr is not None:
            for _, u in cat.get_utr(tx_id).iterrows():
                us = mapper.to_display(int(u["start"]))
                ue = mapper.to_display(int(u["end"]) + 1)
                ax.add_patch(Rectangle(
                    (us, i - 0.30), ue - us, 0.60,
                    facecolor=utr_color, edgecolor="none", zorder=3,
                ))

        # CDS overlay
        if show_cds and cat.cds is not None:
            for _, c in cat.get_cds(tx_id).iterrows():
                cs = mapper.to_display(int(c["start"]))
                ce = mapper.to_display(int(c["end"]) + 1)
                ax.add_patch(Rectangle(
                    (cs, i - 0.40), ce - cs, 0.80,
                    facecolor=cds_color, edgecolor="black",
                    linewidth=0.3, alpha=0.85, zorder=4,
                ))

    yticklabels = []
    for tid in tx_ids:
        prod = productivity_lookup.get(tid, "")
        if productivity_label_suffix and prod:
            yticklabels.append(f"{tid} [{prod}]")
        else:
            yticklabels.append(tid)
    ax.set_yticks(range(len(tx_ids)))
    ax.set_yticklabels(yticklabels, fontsize=8)
    ax.set_xlabel("Genomic position (intron-compressed)" if mapper.intron_scale < 1.0 else "Genomic position")
    ax.set_title(gene)
    ax.invert_yaxis()
    # Genomic tick labels at evenly spaced display positions.
    disp, gen = mapper.tick_positions(n=5)
    ax.set_xticks(disp)
    ax.set_xticklabels([f"{int(g):,}" for g in gen], fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(mapper.display_extent)

    return _finalize_ax(ax, show=show, save=save)
