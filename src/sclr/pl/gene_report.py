"""Composite "tell me everything about this gene" figure.

DESIGN §9.8. Assembles a 4-panel figure stacked top→bottom on a
shared GenomicMapper:

  1. ``tracks``    — transcript ideograms (with productivity styling).
  2. ``coverage``  — per-cluster BAM density (skipped when no BAM).
  3. ``heatmap``   — per-cluster × top-isoform usage. Currently
     delegated to ``pl.composed_heatmap``.
  4. ``umap``      — global cell embedding colored by groupby.

The user picks which panels via ``panels=``. Returns a single Figure.

The point is convenience: one call to land a publication-style figure.
Each subcomponent remains addressable on its own — this composite
just orchestrates layout and the shared mapper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_fig,
    clean_axis,
    ordered_categories,
    require_catalog,
    resolve_transcripts_for_gene,
    truncate_labels,
)


_DEFAULT_PANELS: tuple[str, ...] = ("tracks", "coverage", "heatmap", "umap")


def gene_report(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    bam_paths: Optional[dict[str, str | Path] | str | Path] = None,
    panels: Sequence[str] = _DEFAULT_PANELS,
    transcripts: Optional[Sequence[str]] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    pad: int = 50,
    figsize: Optional[tuple[float, float]] = None,
    embedding_key: str = "X_umap",
    heatmap_cmap: str = "viridis",
    palette: PaletteSpec = "omicverse28",
    show: bool = True,
    save: str | Path | None = None,
) -> Figure:
    """4-panel composite for a single gene.

    Parameters
    ----------
    ldata
        :class:`LongData` with a catalog (and a transcript modality
        when ``"heatmap"`` is in ``panels``; embedding when ``"umap"``
        is in ``panels``).
    gene
        Gene ID.
    groupby
        Column in ``ldata.gene.obs`` providing cluster labels — used
        by coverage / heatmap / umap panels.
    bam_paths
        Optional BAM input. Required when ``"coverage"`` is in
        ``panels``. Accepts a single path (partitioned by ``groupby``)
        or a ``{label -> path}`` dict.
    panels
        Subset of ``{"tracks", "coverage", "heatmap", "umap"}``, in
        display order top→bottom. Default = all four.
    transcripts
        Forwarded to :func:`pl.tracks`; ``None`` (default) draws all
        transcripts of ``gene``.
    intron_scale, collapse_introns, pad
        Shared GenomicMapper options. All x-axis panels (tracks,
        coverage) use the same mapper, ensuring x-positions align
        visually.
    figsize
        Override default figure size.
    embedding_key
        Key into ``ldata.gene.obsm`` for the umap panel. Default
        ``"X_umap"`` (scanpy convention).
    heatmap_cmap, palette
        Colormap / categorical palette forwarded to the summary panels.
    show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.figure.Figure
        The composite figure. Individual axes accessible via
        ``fig.axes`` or the attribute ``fig._sclr_gene_report`` dict
        keyed by panel name.
    """
    require_catalog(ldata, "pl.gene_report")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValidationError(f"pl.gene_report: gene={gene!r} not in catalog.")
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"pl.gene_report: groupby={groupby!r} not in gene.obs.columns."
        )

    panels = tuple(panels)
    unknown = [p for p in panels if p not in _DEFAULT_PANELS]
    if unknown:
        raise ValidationError(
            f"pl.gene_report: unknown panels {unknown!r}. "
            f"Allowed: {list(_DEFAULT_PANELS)!r}."
        )
    if not panels:
        raise ValidationError("pl.gene_report: panels is empty.")
    if "coverage" in panels and bam_paths is None:
        raise ValidationError(
            "pl.gene_report: panel 'coverage' requires bam_paths=. "
            "Remove 'coverage' from panels or pass a BAM path / "
            "{group -> BAM path} mapping."
        )

    # Shared mapper for all transcript-axis panels.
    mapper = cat.coords.from_gene(
        gene, intron_scale=intron_scale,
        collapse_introns=collapse_introns, pad=pad,
    )

    tx_ids = resolve_transcripts_for_gene(ldata, gene, transcripts)
    groups = [str(g) for g in ordered_categories(ldata.gene.obs[groupby])]

    # Panel heights: tracks scales with n transcripts; coverage scales
    # with n groups; heatmap fixed; umap square.
    height_map: dict[str, float] = {
        "tracks": max(0.35 * len(tx_ids) + 0.4, 1.2),
        "coverage": max(0.7 * len(groups), 1.2) if bam_paths is not None else 0.8,
        "heatmap": 2.6,
        "umap": 3.0,
    }
    heights = [height_map[p] for p in panels]
    total_h = sum(heights) + 0.6
    if figsize is None:
        figsize = (9, total_h)

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        len(panels), 1, figure=fig,
        height_ratios=heights, hspace=0.45,
    )

    panel_axes: dict[str, object] = {}
    for i, panel in enumerate(panels):
        if panel == "tracks":
            ax = fig.add_subplot(gs[i])
            from sclr.pl.tracks import tracks as _tracks
            _tracks(
                ldata, gene,
                transcripts=transcripts,
                mapper=mapper,
                ax=ax, show=False, save=None,
            )
            panel_axes["tracks"] = ax
        elif panel == "coverage":
            # Use a sub-gridspec so coverage gets its own per-group sub-axes.
            from sclr.pl.coverage import coverage as _coverage
            sub_fig = _coverage(
                ldata, gene, bam_paths,
                groupby=groupby if not isinstance(bam_paths, dict) else None,
                mapper=mapper,
                intron_scale=intron_scale,
                collapse_introns=collapse_introns,
                show=False, save=None,
                fig=None,  # always build a fresh sub-figure
            )
            panel_axes["coverage"] = sub_fig
            # Adopt sub_fig's axes into the main figure by copying their
            # image — easier than embedding sub-figures in mpl.
            # (This is opinionated but reliable across mpl versions.)
            ax_holder = fig.add_subplot(gs[i])
            ax_holder.set_axis_off()
            sub_fig_canvas = sub_fig.canvas
            sub_fig_canvas.draw()
            arr = np.asarray(sub_fig_canvas.buffer_rgba())
            ax_holder.imshow(arr, aspect="auto")
            plt.close(sub_fig)
        elif panel == "heatmap":
            ax = fig.add_subplot(gs[i])
            _draw_heatmap_panel(
                ldata, gene=gene, groupby=groupby, tx_ids=tx_ids,
                cmap=heatmap_cmap, ax=ax,
            )
            panel_axes["heatmap"] = ax
        elif panel == "umap":
            ax = fig.add_subplot(gs[i])
            _draw_umap_panel(
                ldata, groupby=groupby, embedding_key=embedding_key,
                palette=palette, ax=ax,
            )
            panel_axes["umap"] = ax

    fig.suptitle(gene, fontsize=12, fontweight="bold", y=0.995)
    fig._sclr_gene_report = panel_axes  # type: ignore[attr-defined]
    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------


# Import pandas lazily so the module import doesn't pay the cost when
# the user doesn't call gene_report.
import pandas as pd  # noqa: E402


def _draw_heatmap_panel(
    ldata: LongData, *, gene: str, groupby: str, tx_ids: list[str],
    cmap: str, ax
) -> None:
    """Per-group × per-transcript proportion heatmap.

    Aggregates ``ldata.tx.X`` over cells per group, then within-group
    normalizes to the gene's own transcripts (each row sums to 1).
    """
    if "transcript" not in ldata.mod:
        ax.text(0.5, 0.5, "[no transcript modality]", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="gray")
        ax.set_axis_off()
        return
    tx = ldata.tx
    cols = [t for t in tx_ids if t in tx.var_names]
    if not cols:
        ax.text(0.5, 0.5, "[no transcripts for this gene in tx modality]",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_axis_off()
        return
    group_order = [str(g) for g in ordered_categories(ldata.gene.obs[groupby])]
    groups = ldata.gene.obs[groupby].astype(object).astype(str)
    X = tx[:, cols].X
    if hasattr(X, "toarray"):
        X = X.toarray()
    df = pd.DataFrame(X, index=ldata.gene.obs_names, columns=cols)
    df["group"] = pd.Categorical(groups.values, categories=group_order, ordered=True)
    agg = df.groupby("group", observed=True, sort=False).sum(numeric_only=True)
    row_sums = agg.sum(axis=1).replace(0, np.nan)
    prop = agg.div(row_sums, axis=0).fillna(0.0)
    im = ax.imshow(
        prop.values, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0,
    )
    ax.set_yticks(range(prop.shape[0]))
    ax.set_yticklabels(prop.index, fontsize=7)
    ax.set_xticks(range(prop.shape[1]))
    ax.set_xticklabels(prop.columns, rotation=90, fontsize=7)
    ax.set_title("Per-group isoform usage (Π within gene)", fontsize=9)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=7)


def _draw_umap_panel(
    ldata: LongData, *, groupby: str, embedding_key: str,
    palette: PaletteSpec, ax
) -> None:
    coords = ldata.gene.obsm.get(embedding_key)
    if coords is None:
        ax.text(0.5, 0.5,
                f"[no embedding {embedding_key!r} on gene.obsm]",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_axis_off()
        return
    label_series = ldata.gene.obs[groupby]
    labels = label_series.astype(object).astype(str)
    levels = [str(g) for g in ordered_categories(label_series)]
    color_lookup = resolve_palette(levels, palette)
    for c, sub in pd.DataFrame(
        {"x": coords[:, 0], "y": coords[:, 1], "g": labels.values}
    ).groupby("g", sort=False):
        ax.scatter(
            sub["x"], sub["y"], s=5, color=color_lookup[c],
            label=truncate_labels([c], max_len=24)[0],
            alpha=0.75, edgecolors="none", rasterized=True,
        )
    ax.legend(
        fontsize=6, markerscale=2.0, loc="center left",
        bbox_to_anchor=(1.0, 0.5), frameon=False,
    )
    clean_axis(ax, frameon=False)
    ax.set_xlabel(f"{embedding_key} 1", fontsize=8)
    ax.set_ylabel(f"{embedding_key} 2", fontsize=8)
    ax.set_title(f"Embedding colored by {groupby}", fontsize=9)
