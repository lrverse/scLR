"""Transcript structure ("gene model") tracks.

One horizontal track per transcript: exons as filled rectangles, the
gene body as a thin connecting line. Optional CDS / UTR overlays use
darker / lighter rectangles when those tables are present on the
catalog.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from sclr.core.longdata import LongData
from sclr.pl._utils import (
    _finalize_ax,
    require_catalog,
    resolve_transcripts_for_gene,
)


def tracks(
    ldata: LongData,
    gene: str,
    *,
    transcripts: Optional[Sequence[str]] = None,
    show_cds: bool = True,
    show_utr: bool = True,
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

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.4 * len(tx_ids) + 0.6))

    for i, tx_id in enumerate(tx_ids):
        exons = cat.get_exons(tx_id)
        if len(exons) == 0:
            continue

        # gene body line spanning min..max
        x_min = int(exons["start"].min())
        x_max = int(exons["end"].max())
        ax.plot([x_min, x_max], [i, i], color=intron_color, linewidth=0.6, zorder=1)

        # exon blocks
        for _, ex in exons.iterrows():
            ax.add_patch(Rectangle(
                (ex["start"], i - 0.30),
                ex["end"] - ex["start"], 0.60,
                facecolor=exon_color, edgecolor="black", linewidth=0.4,
                zorder=2,
            ))

        # UTR overlay (drawn before CDS so CDS sits on top)
        if show_utr and cat.utr is not None:
            for _, u in cat.get_utr(tx_id).iterrows():
                ax.add_patch(Rectangle(
                    (u["start"], i - 0.30),
                    u["end"] - u["start"], 0.60,
                    facecolor=utr_color, edgecolor="none", zorder=3,
                ))

        # CDS overlay
        if show_cds and cat.cds is not None:
            for _, c in cat.get_cds(tx_id).iterrows():
                ax.add_patch(Rectangle(
                    (c["start"], i - 0.40),
                    c["end"] - c["start"], 0.80,
                    facecolor=cds_color, edgecolor="black", linewidth=0.3,
                    alpha=0.85, zorder=4,
                ))

    ax.set_yticks(range(len(tx_ids)))
    ax.set_yticklabels(tx_ids, fontsize=8)
    ax.set_xlabel("Genomic position")
    ax.set_title(gene)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.autoscale_view()

    return _finalize_ax(ax, show=show, save=save)
