"""RNA-editing views of ``mod['editing']``.

A per-gene lollipop track and per-group edited / unedited pies.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import ggplot2_py as gg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ggtracks import (
    PUB_BASE_SIZE,
    GenomicMapper,
    finalize_gg,
    natural_height,
    scale_x_genomic,
    theme_tracks,
    track_palettes,
)
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import dense_subframe, require_layer
from sclr.pl._coords import mapper_from_gene
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import _finalize, get_obs_column, ordered_categories

__all__ = ["editing_pie", "editing_track"]

StemColorBy = Literal["mean_ratio", "region", "edit_type"]

_EDITING_COLOURS = {"edited": "#c2272d", "unedited": "#7f7f7f"}
_ANNOTATE_MIN_FRACTION = 0.05


def editing_track(
    ldata: LongData,
    gene: str,
    *,
    groupby: str | None = None,
    mapper: GenomicMapper | None = None,
    color_by: StemColorBy = "mean_ratio",
    vmin: float = 0.0,
    vmax: float = 1.0,
    palette: str = "ggtracks",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Draw a lollipop track of a gene's editing sites.

    Stem height is the mean editing ratio across cells (per group when
    ``groupby`` is set).

    Parameters
    ----------
    ldata
        Container with an ``editing`` modality (``edited`` / ``unedited``
        layers) and a catalog.
    gene
        Gene id in ``catalog.genes``.
    groupby
        ``obs`` column; one stem per group per site, coloured by group.
    mapper
        Shared :class:`~ggtracks.GenomicMapper`; ``None`` builds one from the gene.
    color_by
        Without ``groupby``: ``"mean_ratio"`` (continuous), ``"region"`` or
        ``"edit_type"`` (categorical, from ``var``).
    vmin, vmax
        Colour limits of the ``"mean_ratio"`` scale.
    palette
        ggtracks palette for the categorical colourings.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    if color_by not in ("mean_ratio", "region", "edit_type"):
        msg = f"color_by={color_by!r}; expected 'mean_ratio', 'region' or 'edit_type'."
        raise ValueError(msg)
    if ldata.catalog is None:
        msg = "ldata.catalog is required."
        raise ValueError(msg)
    cat = ldata.catalog
    if gene not in cat.genes.index:
        msg = f"gene {gene!r} not in catalog."
        raise ValueError(msg)
    ed = ldata.require("editing")
    sites = ed.var[ed.var["gene_id"].astype(str) == str(gene)]
    if sites.empty:
        msg = f"no editing sites for gene {gene!r}."
        raise ValueError(msg)
    if mapper is None:
        mapper = mapper_from_gene(cat, gene)

    site_ids = list(sites.index)
    edited_l = require_layer(ed, "edited", modality="editing", producer="sclr.bam.recover_editing_from_bam")
    unedited_l = require_layer(ed, "unedited", modality="editing", producer="sclr.bam.recover_editing_from_bam")
    edited = dense_subframe(ed, edited_l, site_ids)
    total = edited + dense_subframe(ed, unedited_l, site_ids)
    ratio = edited / total.where(total > 0)
    if groupby is None:
        mean = ratio.mean().to_frame("all").T
    else:
        groups = get_obs_column(ldata, groupby)
        labels = [str(g) for g in ordered_categories(groups)]
        mean = ratio.groupby(groups.astype(str).to_numpy()).mean().reindex(labels)
    df = mean.melt(ignore_index=False, var_name="site", value_name="ratio")
    df = df.dropna(subset=["ratio"]).reset_index(names="group")
    if df.empty:
        msg = f"no editing site of {gene!r} has coverage in any group."
        raise ValueError(msg)
    df["pos"] = sites["pos"].astype(int).reindex(df["site"]).to_numpy()
    df["y0"] = 0.0
    df["region"] = (sites["region"].astype(str) if "region" in sites.columns
                    else pd.Series("", index=sites.index)).reindex(df["site"]).to_numpy()
    df["edit_type"] = (
        (sites["ref_base"].astype(str) + ">" + sites["alt_base"].astype(str))
        if {"ref_base", "alt_base"}.issubset(sites.columns)
        else pd.Series("", index=sites.index)
    ).reindex(df["site"]).to_numpy()

    color_col = "group" if groupby is not None else {
        "region": "region", "edit_type": "edit_type", "mean_ratio": "ratio"}[color_by]
    p = (
        gg.ggplot(df)
        + gg.geom_hline(yintercept=0.0, colour="lightgrey", linewidth=0.4)
        + gg.geom_segment(gg.aes(x="pos", xend="pos", y="y0", yend="ratio", colour=color_col),
                          linewidth=0.8, alpha=0.75)
        + gg.geom_point(gg.aes(x="pos", y="ratio", colour=color_col), size=2.2)
        + scale_x_genomic(mapper, n_breaks=4)
    )
    if color_col == "ratio":
        p = p + gg.scale_color_viridis_c(option="magma", direction=-1, limits=(vmin, vmax),
                                         name="mean ratio")
    else:
        levels = list(dict.fromkeys(df[color_col]))
        p = p + gg.scale_colour_manual(
            values=dict(zip(levels, track_palettes(palette, n=len(levels)), strict=False)), name=color_col)
    p = (
        p
        + gg.labs(title=f"{gene} — RNA editing", x="Genomic position", y="mean editing ratio")
        + theme_tracks(base_size)
    )
    return finalize_gg(p, save=save, height=natural_height(p) + 1.2)


def editing_pie(
    ldata: LongData,
    sites: str | Sequence[str],
    groupby: str,
    *,
    palette: PaletteSpec = None,
    ncols: int = 3,
    annotate_format: str = "{label}\n{pct:.0%}",
    legend: bool = True,
    figsize: tuple[float, float] | None = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Figure | None:
    """Per-group pies of edited vs unedited molecules at one site (or pooled sites).

    Parameters
    ----------
    ldata
        Container with ``mod['editing']`` and its ``edited`` / ``unedited`` layers.
    sites
        One site id or several (pooled), all in ``mod['editing'].var_names``.
    groupby
        ``mod["gene"].obs`` column; one pie per category.
    palette
        Colours for ``edited`` / ``unedited``; ``None`` uses red / grey.
    ncols
        Pies per row.
    annotate_format
        Wedge label with ``{label}``, ``{pct}`` and ``{count}`` fields;
        wedges below 5 % are not labelled.
    legend
        Draw a figure-level legend.
    figsize
        Figure size; ``None`` sizes from the grid.
    show
        Call :func:`matplotlib.pyplot.show` and return ``None``.
    save
        Write the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` when ``show=True``.
    """
    ed = ldata.require("editing")
    sites_list = [sites] if isinstance(sites, str) else list(sites)
    bad = [s for s in sites_list if s not in ed.var_names]
    if bad:
        msg = f"sites not in mod['editing'].var_names: {bad!r}."
        raise ValueError(msg)
    groups = get_obs_column(ldata, groupby)
    labels = [str(g) for g in ordered_categories(groups)]
    counts = pd.DataFrame({
        "edited": dense_subframe(ed, require_layer(ed, "edited", modality="editing", producer="sclr.bam.recover_editing_from_bam"), sites_list).sum(axis=1),
        "unedited": dense_subframe(ed, require_layer(ed, "unedited", modality="editing", producer="sclr.bam.recover_editing_from_bam"), sites_list).sum(axis=1),
    })
    per_group = counts.groupby(groups.astype(str).to_numpy()).sum().reindex(labels, fill_value=0.0)
    props = per_group.div(per_group.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    keys = list(per_group.columns)
    color_map = _EDITING_COLOURS if palette is None else resolve_palette(keys, palette)
    colors = [color_map[k] for k in keys]

    n = len(labels)
    nrows = (n + ncols - 1) // ncols
    if figsize is None:
        figsize = (2.1 * ncols, 2.1 * nrows + (0.5 if legend else 0))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()
    for ax, label in zip(axes_flat, labels, strict=False):
        _draw_pie(ax, props.loc[label].to_numpy(), per_group.loc[label].to_numpy(),
                  keys, colors, annotate_format=annotate_format, title=label)
    for ax in axes_flat[n:]:
        ax.set_axis_off()
    if legend:
        handles = [
            plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=c,
                       markeredgecolor="white", markersize=6, label=k)
            for k, c in zip(keys, colors, strict=False)
        ]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
                   frameon=False, title="status")
    site_str = sites_list[0] if len(sites_list) == 1 else f"{len(sites_list)} sites pooled"
    fig.suptitle(f"editing @ {site_str} — {groupby}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.97 if legend else 1.0, 0.96))
    return _finalize(fig, show=show, save=save)


def _draw_pie(
    ax: Axes, proportions: np.ndarray, counts: np.ndarray, labels: Sequence[str],
    colors: Sequence[str], *, annotate_format: str, title: str,
) -> None:
    """One group's pie; a ``"no data"`` placeholder when the group has no molecules."""
    ax.set_title(title)
    if proportions.sum() <= 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes,
                fontsize=7, color="gray")
        ax.set_axis_off()
        return
    wedges, _ = ax.pie(proportions, colors=list(colors), startangle=90, counterclock=False,
                       wedgeprops={"edgecolor": "white", "linewidth": 0.6})
    for wedge, frac, count, label in zip(wedges, proportions, counts, labels, strict=False):
        if frac < _ANNOTATE_MIN_FRACTION:
            continue
        theta = np.deg2rad(0.5 * (wedge.theta1 + wedge.theta2))
        ax.text(0.62 * np.cos(theta), 0.62 * np.sin(theta),
                annotate_format.format(label=label, pct=frac, count=f"{round(count)}"),
                ha="center", va="center", fontsize=7, color="black")
