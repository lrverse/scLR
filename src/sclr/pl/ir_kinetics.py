"""Retained-intron kinetics views of a :func:`sclr.tl.dsplice` run on RI events.

``ψ_RI = inclusion / (inclusion + exclusion)`` per cell; a low mean marks
co-transcriptional removal, a high mean post-transcriptional persistence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from sclr._resolvers import dense_subframe, read_uns_payload, require_layer
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import (
    _finalize,
    draw_threshold_lines,
    get_obs_column,
    ordered_categories,
    prepare_ax,
)
from sclr.pl._volcano import categorize, category_scatter, neg_log10, select_pair

__all__ = ["ir_distribution", "ir_kinetics", "ir_paired"]

_REGIME_COLOURS = ("#a6cee3", "#fb9a99")


def _ri_summaries(
    ldata: LongData, key: str, *, min_coverage: int, groupby: str | None,
    co_threshold: float, post_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Return the result table, per-event summary (coverage, mean ψ) and per-group mean ψ."""
    if not 0.0 < co_threshold < post_threshold < 1.0:
        msg = f"thresholds must satisfy 0 < co_threshold < post_threshold < 1; got {co_threshold}, {post_threshold}."
        raise ValueError(msg)
    ev = ldata.require("event")
    _, results = read_uns_payload(ldata, key, modality="event", producer="sclr.tl.dsplice")
    ids = results.index.get_level_values("event_id").unique()
    ids = ids[ev.var.loc[ids, "event_type"].to_numpy() == "RI"]
    incl = dense_subframe(ev, require_layer(ev, "inclusion", modality="event", producer="sclr.pp.compute_psi"), ids)
    excl = dense_subframe(ev, require_layer(ev, "exclusion", modality="event", producer="sclr.pp.compute_psi"), ids)
    psi = dense_subframe(ev, ev.X, ids)
    summary = pd.DataFrame({
        "coverage": incl.sum(axis=0) + excl.sum(axis=0),
        "psi_mean": psi.mean(axis=0),
    })
    summary = summary[summary["coverage"] >= min_coverage]
    if summary.empty:
        msg = f"no RI event passes min_coverage={min_coverage}."
        raise ValueError(msg)
    per_group = None
    if groupby is not None:
        groups = get_obs_column(ldata, groupby)
        per_group = psi.groupby(groups.astype(str).to_numpy()).mean()[summary.index]
    return results, summary, per_group


def _pair(results, summary, *, group_a, group_b, pvalue_thresh, effect_thresh):
    """Return the result slice for one pair, aligned to the coverage-filtered events."""
    sub, ga, gb = select_pair(results, group_a, group_b)
    sub = sub.loc[sub.index.intersection(summary.index)]
    eff = sub["effect_size"].to_numpy(dtype=float)
    p = sub["p_adj"].to_numpy(dtype=float)
    cats = categorize(eff, p, pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh)
    return sub.index, eff, p, cats, ga, gb


def _shade(ax: Axes, co: float, post: float, axis: Literal["x", "y", "both"]) -> None:
    for span in ((ax.axhspan,) if axis == "y" else (ax.axvspan,) if axis == "x" else (ax.axhspan, ax.axvspan)):
        span(0.0, co, color=_REGIME_COLOURS[0], alpha=0.12, zorder=0)
        span(post, 1.0, color=_REGIME_COLOURS[1], alpha=0.12, zorder=0)


def _scatter(ax, x, y, cats, ids, *, eff, p, label_top, legend, extra_handles=(), **kwargs):
    category_scatter(
        ax, x, y, cats, labels=[str(i) for i in ids], score=np.abs(eff) * neg_log10(p),
        label_top=label_top, legend=legend, extra_handles=extra_handles,
        s=22.0, alpha=0.8, edgecolor="black", linewidths=0.25, **kwargs,
    )


def ir_kinetics(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "dsplice",
    group_a: str | None = None,
    group_b: str | None = None,
    min_coverage: int = 10,
    co_threshold: float = 0.3,
    post_threshold: float = 0.7,
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 8,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (4.0, 3.6),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Total coverage × mean ψ_RI of every retained-intron event.

    Parameters
    ----------
    ldata
        Container with ``mod['event']`` (``inclusion`` / ``exclusion`` layers).
    key
        ``key_added`` of the :func:`sclr.tl.dsplice` run (on ``event_types=["RI"]``);
        reads ``mod['event'].uns[key]['tables']['results']``.
    group_a, group_b
        Pair to read ``effect_size`` / ``p_adj`` from; both ``None`` auto-selects
        when the table holds one pair.
    min_coverage
        Events whose inclusion + exclusion total over all cells is below this are dropped.
    co_threshold, post_threshold
        Mean-ψ bounds of the co-transcriptional (below) and post-transcriptional
        (above) regimes, shaded in the background.
    pvalue_thresh, effect_thresh
        Cutoffs of the five significance categories colouring the points.
    label_top
        Number of ``up`` / ``down`` events to label; ``0`` disables.
    legend
        Draw the legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    results, summary, _ = _ri_summaries(
        ldata, key, min_coverage=min_coverage, groupby=None,
        co_threshold=co_threshold, post_threshold=post_threshold,
    )
    ids, eff, p, cats, ga, gb = _pair(
        results, summary, group_a=group_a, group_b=group_b,
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
    )
    x = np.log10(np.maximum(summary.loc[ids, "coverage"].to_numpy(), 1.0))
    y = summary.loc[ids, "psi_mean"].to_numpy()
    ax = prepare_ax(ax, figsize=figsize, title=title or f"IR kinetics: {ga} vs {gb}",
                    xlabel="log10(total inclusion + exclusion reads)",
                    ylabel="mean ψ_RI across all cells")
    _shade(ax, co_threshold, post_threshold, "y")
    draw_threshold_lines(ax, hlines=(co_threshold, post_threshold))
    regimes = [
        Line2D([], [], color=_REGIME_COLOURS[0], lw=6, alpha=0.32, label=f"co-tx (ψ < {co_threshold:g})"),
        Line2D([], [], color=_REGIME_COLOURS[1], lw=6, alpha=0.32, label=f"post-tx (ψ > {post_threshold:g})"),
    ]
    _scatter(ax, x, y, cats, ids, eff=eff, p=p, label_top=label_top, legend=legend,
             extra_handles=regimes, **kwargs)
    ax.set_ylim(-0.02, 1.02)
    return _finalize(ax, show=show, save=save)


def ir_paired(  # noqa: PLR0913
    ldata: LongData,
    *,
    groupby: str,
    key: str = "dsplice",
    group_a: str | None = None,
    group_b: str | None = None,
    min_coverage: int = 10,
    co_threshold: float = 0.3,
    post_threshold: float = 0.7,
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 8,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (4.0, 3.6),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Mean ψ_RI in ``group_a`` × mean ψ_RI in ``group_b`` per event.

    Parameters
    ----------
    ldata
        Container with ``mod['event']`` (``inclusion`` / ``exclusion`` layers).
    groupby
        ``mod['gene'].obs`` column the per-group means are taken over.
    key
        ``key_added`` of the :func:`sclr.tl.dsplice` run (on ``event_types=["RI"]``);
        reads ``mod['event'].uns[key]['tables']['results']``.
    group_a, group_b
        Pair to read ``effect_size`` / ``p_adj`` from; both ``None`` auto-selects
        when the table holds one pair.
    min_coverage
        Events whose inclusion + exclusion total over all cells is below this are dropped.
    co_threshold, post_threshold
        Mean-ψ bounds of the co-transcriptional (below) and post-transcriptional
        (above) regimes, shaded in the background.
    pvalue_thresh, effect_thresh
        Cutoffs of the five significance categories colouring the points.
    label_top
        Number of ``up`` / ``down`` events to label; ``0`` disables.
    legend
        Draw the legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    results, summary, per_group = _ri_summaries(
        ldata, key, min_coverage=min_coverage, groupby=groupby,
        co_threshold=co_threshold, post_threshold=post_threshold,
    )
    ids, eff, p, cats, ga, gb = _pair(
        results, summary, group_a=group_a, group_b=group_b,
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
    )
    x = per_group.loc[ga, ids].to_numpy()
    y = per_group.loc[gb, ids].to_numpy()
    ax = prepare_ax(ax, figsize=figsize, title=title or f"paired ψ_RI ({ga} vs {gb})",
                    xlabel=f"mean ψ_RI in {ga}", ylabel=f"mean ψ_RI in {gb}")
    _shade(ax, co_threshold, post_threshold, "both")
    ax.plot([0, 1], [0, 1], transform=ax.transAxes, color="grey", linestyle="--", linewidth=0.6, alpha=0.7)
    draw_threshold_lines(ax, vlines=(co_threshold, post_threshold), hlines=(co_threshold, post_threshold))
    _scatter(ax, x, y, cats, ids, eff=eff, p=p, label_top=label_top, legend=legend, **kwargs)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    return _finalize(ax, show=show, save=save)


def ir_distribution(  # noqa: PLR0913
    ldata: LongData,
    *,
    groupby: str,
    key: str = "dsplice",
    min_coverage: int = 10,
    co_threshold: float = 0.3,
    post_threshold: float = 0.7,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (4.0, 3.6),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Per-group ECDF of mean ψ_RI over retained-intron events.

    Parameters
    ----------
    ldata
        Container with ``mod['event']`` (``inclusion`` / ``exclusion`` layers).
    groupby
        ``mod['gene'].obs`` column; one curve per group.
    key
        ``key_added`` of the :func:`sclr.tl.dsplice` run (on ``event_types=["RI"]``);
        reads ``mod['event'].uns[key]['tables']['results']``.
    min_coverage
        Events whose inclusion + exclusion total over all cells is below this are dropped.
    co_threshold, post_threshold
        Mean-ψ bounds of the co-transcriptional (below) and post-transcriptional
        (above) regimes, shaded in the background.
    legend
        Draw the group legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.step`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    _, _, per_group = _ri_summaries(
        ldata, key, min_coverage=min_coverage, groupby=groupby,
        co_threshold=co_threshold, post_threshold=post_threshold,
    )
    levels = [str(g) for g in ordered_categories(get_obs_column(ldata, groupby)) if str(g) in per_group.index]
    colours = resolve_palette(levels, "scLR28")
    ax = prepare_ax(ax, figsize=figsize, title=title or f"ψ_RI ECDF by {groupby}",
                    xlabel="mean ψ_RI", ylabel="cumulative fraction of events")
    _shade(ax, co_threshold, post_threshold, "x")
    for g in levels:
        xs = np.sort(per_group.loc[g].dropna().to_numpy())
        if xs.size:
            ax.step(xs, np.linspace(1.0 / xs.size, 1.0, xs.size), where="post",
                    color=colours[g], label=g, **kwargs)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.02)
    if legend:
        ax.legend(loc="best", frameon=False, title=groupby)
    return _finalize(ax, show=show, save=save)
