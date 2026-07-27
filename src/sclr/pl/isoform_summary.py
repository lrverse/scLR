"""Atomic per-group × per-transcript summary plots for a single gene.

These four functions all answer the same question — **"how does this
gene's transcript composition vary across cell groups?"** — and differ
only in visual encoding:

- :func:`isoform_heatmap`     — colour = mean(layer); rows = groups,
                                  columns = transcripts.
- :func:`isoform_dotplot`     — size = prevalence (fraction of cells in
                                  group with layer > 0), colour = mean(layer);
                                  rows = groups, columns = transcripts.
- :func:`isoform_stacked_bar` — one stacked bar per group; stack segments
                                  are transcripts; height = mean(layer);
                                  total bar height = group's mean gene
                                  total (~1.0 when fed ``layer='proportion'``).
- :func:`isoform_violin`      — one sub-axes per transcript; within each,
                                  a per-group violin of per-cell ``layer``
                                  values. Multi-axes return.

For the "tracks + summary" composite layout, call :func:`pl.tracks`
into a top axes and one of these functions into a bottom axes — three
lines of :mod:`matplotlib.gridspec`, no hidden wrapper.

For per-cell rather than per-group inspection, see
:func:`pl.isoform_heatmap_percell`.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lrdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    get_groupby_values,
    require_transcript_modality,
    resolve_transcripts_for_gene,
    truncate_labels,
)


__all__ = [
    "isoform_dotplot",
    "isoform_heatmap",
    "isoform_stacked_bar",
    "isoform_violin",
]


# ---------------------------------------------------------------------------
# Shared aggregators
# ---------------------------------------------------------------------------


def _gather_per_group(
    ldata: LongData,
    gene: str,
    groupby: str,
    layer: str,
    transcripts: Optional[Sequence[str]],
) -> tuple[list[str], list, np.ndarray]:
    """Return ``(tx_ids, group_labels, M)`` of per-group mean(layer).

    ``M[i, j]`` is the mean of ``mod['transcript'].layers[layer]``
    over cells in group ``i`` for transcript ``j``.
    """
    require_transcript_modality(ldata, "isoform summary")
    tx_ad = ldata.mod["transcript"]
    catalog_tx = resolve_transcripts_for_gene(ldata, gene, transcripts)
    tx_ids = [t for t in catalog_tx if t in tx_ad.var_names]
    if not tx_ids:
        raise ValueError(
            f"isoform summary: gene {gene!r} has transcripts in the catalog "
            "but none of them are present in the transcript modality (likely "
            "filtered out by pp.filter_transcripts). Loosen the filter or "
            "pass an explicit `transcripts=` list."
        )
    if layer not in tx_ad.layers:
        raise ValueError(
            f"isoform summary: layer {layer!r} not found on transcript "
            f"modality; available: {sorted(tx_ad.layers.keys())}. Run "
            "pp.normalize_proportion(...) first."
        )
    L = tx_ad.layers[layer]
    L_dense = L.toarray() if sp.issparse(L) else np.asarray(L)
    tx_idx = [tx_ad.var_names.get_loc(t) for t in tx_ids]
    sub = L_dense[:, tx_idx]
    groups = get_groupby_values(ldata, groupby)
    group_labels = list(pd.unique(groups))
    out = np.full(
        (len(group_labels), len(tx_ids)), np.nan, dtype=np.float64,
    )
    for i, g in enumerate(group_labels):
        mask = (groups == g).to_numpy()
        if mask.any():
            out[i] = sub[mask].mean(axis=0)
    return tx_ids, group_labels, out


def _gather_long(
    ldata: LongData,
    gene: str,
    groupby: str,
    layer: str,
    transcripts: Optional[Sequence[str]],
) -> tuple[list[str], pd.DataFrame]:
    """Per-cell long-form table: columns = ``['transcript', 'group', 'value']``."""
    require_transcript_modality(ldata, "isoform summary")
    tx_ad = ldata.mod["transcript"]
    catalog_tx = resolve_transcripts_for_gene(ldata, gene, transcripts)
    tx_ids = [t for t in catalog_tx if t in tx_ad.var_names]
    if not tx_ids:
        raise ValueError(
            f"isoform summary: gene {gene!r} has transcripts in the catalog "
            "but none of them are in the transcript modality."
        )
    if layer not in tx_ad.layers:
        raise ValueError(
            f"isoform summary: layer {layer!r} not found on transcript modality."
        )
    L = tx_ad.layers[layer]
    L_dense = L.toarray() if sp.issparse(L) else np.asarray(L)
    tx_idx = [tx_ad.var_names.get_loc(t) for t in tx_ids]
    sub = L_dense[:, tx_idx]
    groups = get_groupby_values(ldata, groupby).to_numpy()
    n_cells, n_tx = sub.shape
    df = pd.DataFrame({
        "transcript": np.repeat(tx_ids, n_cells),
        "group": np.tile(groups, n_tx),
        "value": sub.T.ravel(),
    })
    return tx_ids, df


# ---------------------------------------------------------------------------
# isoform_heatmap (single Axes)
# ---------------------------------------------------------------------------


def isoform_heatmap(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    cmap: str = "viridis",
    annotate: bool = False,
    cbar: bool = True,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Per-group × per-transcript mean-layer heatmap.

    Parameters
    ----------
    ldata
        :class:`LongData` with a transcript modality and a catalog.
    gene
        Gene ID; transcripts are resolved via the catalog.
    groupby
        ``ldata.mod["gene"].obs`` column.
    layer
        Transcript-modality layer to aggregate. Default ``"proportion"`` —
        run :func:`pp.normalize_proportion` first.
    transcripts
        Explicit transcript subset; defaults to all transcripts of ``gene``.
    cmap
        Matplotlib colormap.
    annotate
        When True, write numeric values in cells.
    cbar
        Attach a colorbar.
    ax
        Existing axes; when ``None``, a new figure is created.
    show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    tx_ids, group_labels, M = _gather_per_group(
        ldata, gene, groupby, layer, transcripts,
    )

    n_tx = len(tx_ids)
    n_grp = len(group_labels)
    if ax is None:
        _, ax = plt.subplots(
            figsize=(max(3.2, 0.32 * n_tx + 0.9),
                     max(2.2, 0.3 * n_grp + 0.9)),
        )

    im = ax.imshow(M, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(tx_ids)))
    ax.set_xticklabels(tx_ids, rotation=45, ha="right")
    ax.set_yticks(range(len(group_labels)))
    ax.set_yticklabels([str(g) for g in group_labels])
    ax.set_xlabel("transcript")
    ax.set_ylabel(groupby)
    ax.set_title(f"{gene} — mean({layer})")

    if annotate:
        finite = M[np.isfinite(M)]
        if finite.size:
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    v = M[i, j]
                    if not np.isfinite(v):
                        continue
                    bg = im.cmap(im.norm(v))
                    lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
                    color = "white" if lum < 0.5 else "black"
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=6, color=color)
    if cbar:
        cbar_obj = ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cbar_obj.set_label(f"mean({layer})", fontsize=7)
        cbar_obj.ax.tick_params(labelsize=6.5)
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# isoform_dotplot (single Axes)
# ---------------------------------------------------------------------------


def isoform_dotplot(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    cmap: str = "viridis",
    max_dot_size: float = 110.0,
    cbar: bool = True,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Per-group × per-transcript dotplot.

    Dot **size** = prevalence (fraction of cells in the group with
    ``layer > 0`` for that transcript). Dot **colour** = mean(layer).

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and a catalog.
    gene
        Gene whose transcripts are drawn, as a ``gene_id``.
    groupby
        ``obs`` column defining the rows.
    layer
        Layer on the transcript modality supplying the values. The
        default ``"proportion"`` makes colour a within-gene share; pass
        a counts layer for absolute expression. Missing layers raise,
        listing what is available.
    transcripts
        Explicit transcript subset and draw order. ``None`` takes the
        gene's transcripts from the catalog, keeping those still in the
        modality — if a filter removed all of them, that raises rather
        than drawing an empty panel.
    cmap
        Colormap for the mean.
    max_dot_size
        Marker area at prevalence 1.0; sizes scale linearly below it.
    cbar
        Draw the colourbar for the mean.
    ax, show, save
        Standard overrides — ``ax=None`` creates a figure, ``save``
        writes it to that path.

    Returns
    -------
    Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    tx_ids, group_labels, M_mean = _gather_per_group(
        ldata, gene, groupby, layer, transcripts,
    )
    tx_ad = ldata.mod["transcript"]
    L = tx_ad.layers[layer]
    L_dense = L.toarray() if sp.issparse(L) else np.asarray(L)
    tx_idx = [tx_ad.var_names.get_loc(t) for t in tx_ids]
    sub = L_dense[:, tx_idx]
    groups = get_groupby_values(ldata, groupby)
    prev = np.zeros((len(group_labels), len(tx_ids)), dtype=np.float64)
    for i, g in enumerate(group_labels):
        mask = (groups == g).to_numpy()
        if mask.any():
            prev[i] = (sub[mask] > 0).mean(axis=0)

    n_tx = len(tx_ids)
    n_grp = len(group_labels)
    if ax is None:
        _, ax = plt.subplots(
            figsize=(max(2.2, 0.28 * n_tx + 1.5),
                     max(2.2, 0.28 * n_grp + 1.0)),
        )

    ys, xs = np.indices(M_mean.shape)
    sizes = (prev * max_dot_size).ravel()
    colors = M_mean.ravel()
    sc = ax.scatter(
        xs.ravel(), ys.ravel(),
        s=sizes, c=colors, cmap=cmap,
        edgecolor="black", linewidths=0.3,
    )
    ax.set_xticks(range(len(tx_ids)))
    ax.set_xticklabels(tx_ids, rotation=45, ha="right")
    ax.set_yticks(range(len(group_labels)))
    ax.set_yticklabels([str(g) for g in group_labels])
    ax.invert_yaxis()
    ax.set_xlim(-0.5, len(tx_ids) - 0.5)
    ax.set_ylim(len(group_labels) - 0.5, -0.5)
    # Square cells: column (transcript) spacing matches row (group) spacing so
    # the dot grid is balanced rather than stretched wide.
    ax.set_aspect("equal")
    ax.set_xlabel("transcript")
    ax.set_ylabel(groupby)
    ax.set_title(
        f"{gene} — size: prevalence  ·  colour: mean({layer})",
    )
    if cbar:
        cbar_obj = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cbar_obj.set_label(f"mean({layer})", fontsize=7)
        cbar_obj.ax.tick_params(labelsize=6.5)
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# isoform_stacked_bar (single Axes)
# ---------------------------------------------------------------------------


def isoform_stacked_bar(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    palette: PaletteSpec = "omicverse28",
    legend: bool = True,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Per-group stacked-bar of mean transcript composition.

    One bar per group; segments are transcripts; segment height =
    mean(layer) across cells in the group. With ``layer='proportion'``
    each bar sums to ≈ 1 (each cell's transcripts within the gene sum
    to 1 by construction).

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and a catalog.
    gene
        Gene whose transcripts are drawn, as a ``gene_id``.
    groupby
        ``obs`` column defining the bars.
    layer
        Layer supplying the values. ``"proportion"`` gives composition
        bars of equal height; a counts layer makes bar height carry the
        group's expression level too.
    transcripts
        Explicit transcript subset and stacking order. ``None`` takes
        the gene's transcripts from the catalog, keeping those still in
        the modality.
    palette
        Colour spec for the transcript segments.
    legend
        Draw the transcript legend.
    ax, show, save
        Standard overrides — ``ax=None`` creates a figure, ``save``
        writes it to that path.

    Returns
    -------
    Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    tx_ids, group_labels, M = _gather_per_group(
        ldata, gene, groupby, layer, transcripts,
    )
    n_grp = len(group_labels)
    if ax is None:
        _, ax = plt.subplots(
            figsize=(max(3.5, 0.45 * n_grp + 1.2), 3.0),
        )
    color_map = resolve_palette(list(tx_ids), palette)
    bottoms = np.zeros(len(group_labels))
    for j, tx_id in enumerate(tx_ids):
        heights = np.nan_to_num(M[:, j], nan=0.0)
        ax.bar(
            range(len(group_labels)), heights, bottom=bottoms,
            color=color_map[tx_id], edgecolor="white", linewidth=0.3,
            label=tx_id,
        )
        bottoms += heights
    ax.set_xticks(range(len(group_labels)))
    ax.set_xticklabels(
        truncate_labels([str(g) for g in group_labels], max_len=18),
        rotation=45, ha="right",
    )
    ax.set_xlabel(groupby)
    ax.set_ylabel(f"mean({layer})")
    ax.set_title(f"{gene} — composition by {groupby}")
    if legend:
        ax.legend(
            loc="center left", bbox_to_anchor=(1.0, 0.5),
            frameon=False,
        )
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# isoform_violin (multi-axes Figure — one sub-axes per transcript)
# ---------------------------------------------------------------------------


def isoform_violin(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    palette: PaletteSpec = "omicverse28",
    sharey: bool = True,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[tuple[Figure, list[Axes]]]:
    """Per-transcript violin grid; within each panel one violin per group.

    Inherently multi-axes (one sub-axes per transcript), so returns a
    ``(Figure, [Axes])`` tuple rather than a single Axes.

    Unlike the heatmap, dotplot and stacked bar — which all reduce each
    group to a mean — this keeps the per-cell distribution, so a group
    whose mean hides a bimodal split is visible.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and a catalog.
    gene
        Gene whose transcripts are drawn, as a ``gene_id``.
    groupby
        ``obs`` column defining the violins inside each panel.
    layer
        Layer supplying the per-cell values.
    transcripts
        Explicit transcript subset and panel order. ``None`` takes the
        gene's transcripts from the catalog, keeping those still in the
        modality.
    palette
        Colour spec for the groups.
    sharey
        Share the y-axis across panels, so transcripts are comparable
        at a glance. Turn off when one dominant transcript flattens
        the rest.
    figsize
        ``None`` scales the grid to the transcript count.
    show, save
        Display the figure, and/or write it to this path.

    Returns
    -------
    tuple of (Figure, list of Axes) or None
        One axes per transcript.
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    tx_ids, df = _gather_long(ldata, gene, groupby, layer, transcripts)
    group_labels = list(pd.unique(df["group"]))
    group_labels_str = [str(g) for g in group_labels]
    group_colors = resolve_palette(group_labels_str, palette)

    n_tx = len(tx_ids)
    ncols = min(n_tx, 4)
    nrows = ceil(n_tx / ncols)
    if figsize is None:
        figsize = (min(2.0 + 1.4 * ncols, 7.0), 2.4 * nrows + 0.5)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=figsize, sharey=sharey, squeeze=False,
    )
    flat_axes = axes.ravel()
    violin_axes: list[Axes] = []
    for j, tx_id in enumerate(tx_ids):
        ax = flat_axes[j]
        per_group = [
            df.loc[(df["transcript"] == tx_id) & (df["group"] == g), "value"]
                .to_numpy() for g in group_labels
        ]
        per_group_plot = [v if v.size else np.zeros(1) for v in per_group]
        parts = ax.violinplot(per_group_plot, showmedians=True)
        for body, group in zip(parts["bodies"], group_labels_str):
            body.set_facecolor(group_colors[group])
            body.set_edgecolor("none")
            body.set_alpha(0.75)
        for key in ("cbars", "cmins", "cmaxes", "cmedians"):
            if key in parts:
                parts[key].set_color("#4d4d4d")
                parts[key].set_linewidth(0.7)
        ax.set_xticks(range(1, len(group_labels) + 1))
        ax.set_xticklabels(
            truncate_labels(group_labels_str, max_len=18),
            rotation=45, ha="right",
        )
        # Full tx_id — ENSMUST IDs share a long prefix, so truncating from the
        # front collapses panel titles to identical strings; grid panels are
        # wide enough (<=4 cols) for the full id at the 8-pt title size.
        ax.set_title(str(tx_id))
        if j % ncols == 0:
            ax.set_ylabel(layer)
        violin_axes.append(ax)
    for k in range(n_tx, len(flat_axes)):
        flat_axes[k].set_visible(False)
    fig.suptitle(f"{gene} — per-transcript violin by {groupby}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _finalize_fig(fig, show=show, save=save)
    return None if show else (fig, violin_axes)
