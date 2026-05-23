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

Side bar (per-transcript per-group abundance)
---------------------------------------------
Pass ``side_bar="proportion" | "counts" | "logcounts"`` together with
``side_bar_groupby=<obs column>`` to add a mini-heatmap to the right
of the tracks panel: rows align with transcripts, columns are groups,
colour encodes the chosen abundance metric. Useful for MARVEL-style
isoform-usage display side-by-side with the gene model.

N reads annotation
------------------
Pass ``show_n_reads=True`` to write the total read count of each
transcript (sum over all cells) at the right edge of its row — the
"depth" annotation IGV shows next to each isoform.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from sclr._exceptions import ValidationError
from sclr.core.coords import GenomicMapper
from sclr.core.longdata import LongData
from sclr.pl._browser_helpers import (
    compute_n_reads_per_tx,
    compute_side_bar_matrix,
    draw_n_reads_annotation,
    draw_side_bar,
)
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    require_catalog,
    resolve_transcripts_for_gene,
)


# Hatch makes PTC visually distinct from PRO; NGO is unfilled outline
# (no CDS to emphasize); NST keeps the default fill but with reduced alpha.
_PRODUCTIVITY_STYLES: dict[str, dict] = {
    "PRO": {"hatch": None, "fill": True, "alpha": 1.0},
    "PTC": {"hatch": "////", "fill": True, "alpha": 0.95},
    "NST": {"hatch": "..", "fill": True, "alpha": 0.7},
    "NGO": {"hatch": None, "fill": False, "alpha": 0.9},
}


SideBarKind = Literal["proportion", "counts", "logcounts"]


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
    side_bar: Optional[SideBarKind] = None,
    side_bar_groupby: Optional[str] = None,
    side_bar_layer: Optional[str] = None,
    side_bar_cmap: str = "viridis",
    side_bar_width: float = 0.22,
    side_bar_annotate: bool = False,
    show_n_reads: bool = False,
    n_reads_layer: Optional[str] = None,
    n_reads_fmt: str = "{:,d}",
    n_reads_pad: float = 0.06,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> "Axes | dict[str, Axes]":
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
        is not supplied.
    productivity_col
        Column on ``catalog.transcripts`` whose values style each
        transcript (PRO / PTC / NST / NGO). Pass ``None`` to disable.
    productivity_label_suffix
        When True, append the productivity label to the y-axis tick
        label (e.g. ``"ENST00000XXXXX [PTC]"``).
    exon_color, cds_color, utr_color, intron_color
        Matplotlib colors.
    side_bar
        Add a per-transcript per-group mini-heatmap to the right of the
        tracks panel. ``"proportion"`` shows per-cluster mean within-gene
        proportion of each transcript; ``"counts"`` shows total raw read
        counts per (group, transcript); ``"logcounts"`` is ``log1p`` of
        counts. ``None`` (default) skips the side bar (current behavior).
    side_bar_groupby
        ``ldata.gene.obs`` column to group cells by; required when
        ``side_bar`` is set. Raises if the column is missing.
    side_bar_layer
        Transcript modality layer to source from when computing the side
        bar. ``None`` (default) uses ``.X``.
    side_bar_cmap
        Matplotlib colormap for the side bar.
    side_bar_width
        Width of the side-bar axes as a fraction of the total figure
        width. Default ``0.22``.
    side_bar_annotate
        When True, write the numeric value in each cell of the side bar.
    show_n_reads
        When True, write the total read count of each transcript (across
        all cells) at the right edge of its row, IGV "depth" style.
    n_reads_layer
        Layer to sum for ``show_n_reads`` (``None`` uses ``.X``).
    n_reads_fmt
        Python format string for the n_reads label. Default ``"{:,d}"``.
    n_reads_pad
        Extra horizontal axes-fraction reserved on the right of the tracks
        panel for the n_reads label. Only applied when ``ax`` is not
        provided (we control the figure layout).
    ax
        Existing axes to draw on. If ``None``, a new figure/axes is
        created. **Cannot be combined with ``side_bar``** — when both are
        set, the function raises ``ValidationError``, because adding a
        side-bar axes to a caller-managed layout would require nested
        gridspec and silently surprise the caller.
    show, save
        Standard finalize hooks. ``show=False`` returns the axes /
        figure without calling :func:`matplotlib.pyplot.show`.

    Returns
    -------
    matplotlib.axes.Axes or dict[str, matplotlib.axes.Axes]
        - When ``side_bar is None``: a single :class:`Axes` (the tracks
          panel) — the historic return signature.
        - When ``side_bar`` is set: a dict ``{"tracks": Axes,
          "side_bar": Axes}`` — caller can manipulate either independently.

    Raises
    ------
    CatalogError
        ``ldata`` has no catalog.
    ValidationError
        ``gene`` not in catalog; ``transcripts`` is an empty list;
        ``side_bar`` set without ``side_bar_groupby``; ``ax`` and
        ``side_bar`` both set; unknown ``side_bar`` value.
    """
    if side_bar is not None and ax is not None:
        raise ValidationError(
            "pl.tracks: cannot combine `ax=` with `side_bar=` — the side "
            "bar needs its own axes column. Drop `ax=` and let pl.tracks "
            "manage the layout, or compose the side bar yourself outside."
        )
    if side_bar is not None and side_bar not in {"proportion", "counts", "logcounts"}:
        raise ValidationError(
            f"pl.tracks: side_bar={side_bar!r}; expected one of "
            "'proportion', 'counts', 'logcounts'."
        )
    if side_bar is not None and side_bar_groupby is None:
        raise ValidationError(
            "pl.tracks: side_bar=... requires side_bar_groupby=<obs column>."
        )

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

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    fig = None
    ax_side: Optional[Axes] = None
    n_tx = len(tx_ids)
    tracks_height = 0.4 * n_tx + 0.6
    if ax is None:
        if side_bar is not None:
            fig_width = 8 / max(1 - side_bar_width, 0.1)
            fig = plt.figure(figsize=(fig_width, tracks_height))
            gs = GridSpec(
                1, 2, figure=fig,
                width_ratios=[1.0, side_bar_width / max(1 - side_bar_width, 0.1)],
                wspace=0.05,
            )
            ax = fig.add_subplot(gs[0, 0])
            ax_side = fig.add_subplot(gs[0, 1], sharey=ax)
        else:
            extra_right = n_reads_pad if show_n_reads else 0.0
            fig, ax = plt.subplots(
                figsize=(8 + 8 * extra_right, tracks_height),
            )

    # ------------------------------------------------------------------
    # Tracks rendering (unchanged)
    # ------------------------------------------------------------------
    for i, tx_id in enumerate(tx_ids):
        exons = cat.get_exons(tx_id)
        if len(exons) == 0:
            continue

        ex_starts = exons["start"].astype(int).to_numpy()
        ex_ends = exons["end"].astype(int).to_numpy()
        d_starts = mapper.to_display_array(ex_starts.astype(np.float64))
        d_ends = mapper.to_display_array(ex_ends.astype(np.float64) + 1)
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

        if show_utr and cat.utr is not None:
            for _, u in cat.get_utr(tx_id).iterrows():
                us = mapper.to_display(int(u["start"]))
                ue = mapper.to_display(int(u["end"]) + 1)
                ax.add_patch(Rectangle(
                    (us, i - 0.30), ue - us, 0.60,
                    facecolor=utr_color, edgecolor="none", zorder=3,
                ))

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
    ax.set_xlabel(
        "Genomic position (intron-compressed)"
        if mapper.intron_scale < 1.0 else "Genomic position"
    )
    ax.set_title(gene)
    ax.invert_yaxis()
    disp, gen = mapper.tick_positions(n=5)
    ax.set_xticks(disp)
    ax.set_xticklabels([f"{int(g):,}" for g in gen], fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(mapper.display_extent)

    # ------------------------------------------------------------------
    # Side bar
    # ------------------------------------------------------------------
    if side_bar is not None:
        matrix = compute_side_bar_matrix(
            ldata, tx_ids=tx_ids, kind=side_bar,
            groupby=side_bar_groupby, layer=side_bar_layer,
        )
        draw_side_bar(
            ax_side, matrix=matrix, tx_ids=tx_ids,
            kind=side_bar, cmap=side_bar_cmap,
            annotate=side_bar_annotate,
        )
        # Ensure y-tick alignment with tracks (sharey already done; just
        # invert).
        ax_side.invert_yaxis()
        ax_side.set_title(f"by {side_bar_groupby}", fontsize=8)

    # ------------------------------------------------------------------
    # N reads annotation
    # ------------------------------------------------------------------
    if show_n_reads:
        n_reads = compute_n_reads_per_tx(
            ldata, tx_ids=tx_ids, layer=n_reads_layer,
        )
        draw_n_reads_annotation(
            ax, n_reads=n_reads, tx_ids=tx_ids, fmt=n_reads_fmt,
        )

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------
    if side_bar is not None:
        # When we made our own gridspec, return a dict so callers can
        # access both axes independently.
        result = {"tracks": ax, "side_bar": ax_side}
        if save is not None:
            fig.savefig(str(save), bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        return result

    return _finalize_ax(ax, show=show, save=save)
