"""Alternative-polyadenylation plots.

:func:`apa_volcano` draws :func:`sclr.tl.apa_test` results and
:func:`apa_pie` the per-group polyA-site usage of one gene.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import dense_subframe, require_layer
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import (
    _finalize,
    get_obs_column,
    ordered_categories,
    prepare_ax,
    resolve_label_text,
    truncate_labels,
)
from sclr.pl._volcano import draw_volcano, pair_table

__all__ = ["apa_pie", "apa_volcano"]


def apa_volcano(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "apa_test",
    group_a: str | None = None,
    group_b: str | None = None,
    pvalue_col: str = "p_adj",
    effect_col: str = "delta_pi",
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 10,
    label_col: str | None = None,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (3.4, 3.0),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Volcano plot of :func:`sclr.tl.apa_test` results for one group pair.

    One point per gene: ``delta_pi`` (shift of the dominant polyA site)
    against ``-log10(p_adj)``.

    Parameters
    ----------
    ldata
        Container; reads ``mod['apa'].uns[key]['tables']['results']``.
    key
        ``key_added`` of the :func:`sclr.tl.apa_test` run.
    group_a, group_b
        Pair to plot; both ``None`` auto-selects when the table holds one pair.
    pvalue_col, effect_col
        Result columns for the y- and x-axis.
    pvalue_thresh, effect_thresh
        Cutoffs for the five categories (``up`` / ``down`` / ``p_only`` /
        ``effect_only`` / ``NS``); ``effect_thresh`` applies to ``|effect|``.
    label_top
        Number of ``up`` / ``down`` points to label (ranked by
        ``|effect| * -log10(p)``); ``0`` disables.
    label_col
        ``mod['gene'].var`` column used as label text; ``None`` uses the id.
    legend
        Draw the category legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    ldata.require("apa")
    sub, ga, gb = pair_table(
        ldata, key, modality="apa", group_a=group_a, group_b=group_b,
        pvalue_col=pvalue_col, effect_col=effect_col, producer="sclr.tl.apa_test",
    )
    labels = resolve_label_text(ldata, sub.index.get_level_values("gene_id"), label_col)
    ax = prepare_ax(ax, figsize=figsize)
    draw_volcano(
        ax, sub[effect_col].to_numpy(), sub[pvalue_col].to_numpy(), labels,
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
        label_top=label_top, legend=legend,
        xlabel=f"{effect_col} ({gb} − {ga}, dominant polyA site)",
        ylabel=f"−log10({pvalue_col})",
        title=title if title is not None else f"APA: {ga} vs {gb}",
        **kwargs,
    )
    return _finalize(ax, show=show, save=save)


def _site_counts(
    ldata: LongData, gene: str, sites: Sequence[str] | None, layer: str | None,
) -> pd.DataFrame:
    """Dense cells × polyA-site counts for ``gene`` (all its sites or ``sites``)."""
    apa = ldata.require("apa")
    gene_sites = apa.var_names[apa.var["gene_id"].astype(str) == str(gene)]
    if len(gene_sites) == 0:
        msg = f"gene {gene!r} has no polyA sites in mod['apa']."
        raise ValueError(msg)
    if sites is not None:
        unknown = [s for s in sites if s not in apa.var_names]
        if unknown:
            msg = f"sites {unknown!r} not in mod['apa'].var_names."
            raise ValueError(msg)
        wrong = [s for s in sites if s not in set(gene_sites)]
        if wrong:
            msg = f"sites {wrong!r} are not assigned to gene {gene!r}."
            raise ValueError(msg)
        gene_sites = list(sites)
    matrix = require_layer(apa, layer, modality="apa")
    return dense_subframe(apa, matrix, gene_sites)


def _collapse_to_top(counts: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Keep the ``top_n`` sites by total count; pool the rest into ``_other``."""
    if top_n <= 0 or top_n >= counts.shape[1]:
        return counts
    order = counts.sum(axis=0).sort_values(ascending=False, kind="stable").index
    top = counts[order[:top_n]].copy()
    top["_other"] = counts[order[top_n:]].sum(axis=1)
    return top


def _draw_pie(
    ax: Axes,
    proportions: np.ndarray,
    counts: np.ndarray,
    labels: Sequence[str],
    colors: Sequence[str],
    *,
    annotate_format: str | None,
    annotate_threshold: float,
    title: str,
) -> None:
    """One group's pie, or a ``no data`` placeholder when the group is empty."""
    ax.set_title(title)
    if proportions.sum() <= 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        ax.set_axis_off()
        return
    wedges, _ = ax.pie(
        proportions, colors=list(colors), startangle=90, counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 0.6},
    )
    if annotate_format is None:
        return
    for wedge, frac, count, label in zip(wedges, proportions, counts, labels, strict=False):
        if frac < annotate_threshold:
            continue
        theta = np.deg2rad(0.5 * (wedge.theta1 + wedge.theta2))
        ax.text(
            0.62 * np.cos(theta), 0.62 * np.sin(theta),
            annotate_format.format(label=label, pct=frac, count=round(count)),
            ha="center", va="center",
        )


def apa_pie(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    sites: Sequence[str] | None = None,
    layer: str | None = None,
    top_n: int = 6,
    ncols: int = 3,
    annotate_format: str | None = "{label}\n{pct:.0%}",
    annotate_threshold: float = 0.05,
    legend: bool = True,
    figsize: tuple[float, float] | None = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Figure | None:
    """One pie per group of the polyA-site usage of a single gene.

    Counts are summed over the cells of each group and normalised; sites
    beyond ``top_n`` (by total count) are pooled into an ``_other`` slice.
    Colours are shared across panels.

    Parameters
    ----------
    ldata
        Container with a ``mod['apa']`` whose ``var['gene_id']`` maps sites to genes.
    gene
        Gene id whose sites are drawn.
    groupby
        ``mod['gene'].obs`` column defining the panels.
    sites
        Explicit site ids to draw (must belong to ``gene``); overrides ``top_n``.
    layer
        ``mod['apa']`` layer to read; ``None`` reads ``.X``.
    top_n
        Number of sites kept before pooling the rest into ``_other``.
    ncols
        Panels per row.
    annotate_format
        Format string written on slices above ``annotate_threshold``, with
        ``{label}``, ``{pct}`` and ``{count}`` substitutions; ``None`` disables.
    annotate_threshold
        Minimum slice fraction that receives an annotation.
    legend
        Draw a shared site legend to the right of the panels.
    figsize, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the grid.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    groups = get_obs_column(ldata, groupby)
    counts = _site_counts(ldata, gene, sites, layer)
    if sites is None:
        counts = _collapse_to_top(counts, top_n)
    per_group = counts.groupby(groups.astype(str).to_numpy()).sum()
    group_labels = [str(g) for g in ordered_categories(groups)]
    per_group = per_group.reindex(group_labels).fillna(0.0)
    proportions = per_group.div(per_group.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    slice_labels = list(counts.columns)
    color_map = resolve_palette(slice_labels, "scLR28")
    colors = [color_map[s] for s in slice_labels]

    n = len(group_labels)
    nrows = (n + ncols - 1) // ncols
    if figsize is None:
        figsize = (2.1 * ncols, 2.1 * nrows + (0.5 if legend else 0))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for ax, name in zip(axes.ravel(), group_labels, strict=False):
        _draw_pie(
            ax, proportions.loc[name].to_numpy(), per_group.loc[name].to_numpy(),
            slice_labels, colors, annotate_format=annotate_format,
            annotate_threshold=annotate_threshold, title=name,
        )
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()

    if legend:
        names = ["other" if s == "_other" else s for s in truncate_labels(slice_labels)]
        handles = [
            plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=c,
                       markeredgecolor="white", label=name)
            for name, c in zip(names, colors, strict=False)
        ]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
                   frameon=False, title="polyA site")
    fig.suptitle(f"{gene} — polyA-site usage by {groupby}")
    fig.tight_layout(rect=(0, 0, 0.97 if legend else 1.0, 0.96))
    return _finalize(fig, show=show, save=save)
