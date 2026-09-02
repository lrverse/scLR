"""Intron-retention kinetics views.

Visualises :func:`sclr.tl.intron_retention` output through a long-read
lens: the **mean retention ratio** of each RI event, decomposed by group
and contrasted against either total event coverage (the kinetic view)
or against the paired group ratio (the differential view), with an
optional distributional summary.

What "kinetics" means here
--------------------------
For a retained-intron event, ``ψ_RI = inclusion / (inclusion + exclusion)``
where **inclusion** is the count of molecules that *retain* the intron and
**exclusion** is the count of molecules where the intron was spliced out.
The classical interpretation:

- ``ψ_RI`` low → intron is efficiently removed (**co-transcriptional**
  splicing regime: by the time the polymerase reaches the end of the
  transcript, the intron is gone).
- ``ψ_RI`` high → intron persists in mature transcripts
  (**post-transcriptional** regime, or a stable retention isoform).

scLR cannot label individual molecules as "nascent" vs "mature" — we
don't have ChrRNA fractionation in the contract — so these plots are the
honest mid-ground: they show the retention-ratio landscape across well-
covered events, with the co- and post-tx regimes shaded to give the
reader the standard kinetic mental model, plus the per-event
significance of any group difference. For an actual nascent-vs-mature
deconvolution the user should reach for a multi-fraction protocol; for
this view the data scLR has is sufficient.

Three views, three functions
----------------------------
- :func:`ir_kinetics` — coverage (x) vs mean ``ψ_RI`` (y); the shaded
  background marks the co-tx (``ψ < co_threshold``) and post-tx
  (``ψ > post_threshold``) regimes. Point colour is the 5-bucket
  significance scheme.
- :func:`ir_paired` — mean ``ψ_RI`` of group A (x) vs group B (y), with
  the diagonal reference. Off-diagonal events shifted retention between
  groups. Point colour is the 5-bucket significance scheme.
- :func:`ir_distribution` — per-group ECDF of mean ``ψ_RI`` across
  events. The co- and post-tx threshold guides mark the same regimes as
  :func:`ir_kinetics`. Useful when you care about the *shape* of the
  retention distribution shift, not individual events.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes

from lrdata import LongData
from sclr._resolvers import read_uns_payload
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    draw_threshold_lines,
    get_obs_column,
    ordered_categories,
    place_labels,
    prepare_ax,
)
from sclr.pl._volcano import (
    DEFAULT_CATEGORY_ORDER,
    LabelBy,
    attach_volcano_legend,
    categorize,
    draw_scatter_by_category,
    neg_log10_safe,
    select_pair,
    select_top_for_labels,
    validate_category_order,
)

__all__ = ["ir_kinetics", "ir_paired", "ir_distribution"]


def ir_kinetics(
    ldata: LongData,
    *,
    key: str = "intron_retention",
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    co_threshold: float = 0.3,
    post_threshold: float = 0.7,
    coverage_layer_pair: tuple[str, str] = ("inclusion", "exclusion"),
    min_coverage: int = 10,
    pvalue_col: str = "p_adj",
    effect_col: str = "effect_size",
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    show_regimes: bool = True,
    regime_alpha: float = 0.12,
    regime_colors: tuple[str, str] = ("#a6cee3", "#fb9a99"),
    label_top: int = 8,
    label_by: LabelBy = "combined",
    label_col: Optional[str] = None,
    label_kwargs: Optional[Mapping] = None,
    arrow_kwargs: Optional[Mapping] = None,
    use_adjusttext: Optional[bool] = None,
    palette: PaletteSpec = "volcano5",
    category_order: Sequence[str] = DEFAULT_CATEGORY_ORDER,
    point_size: float = 22.0,
    point_alpha: float = 0.8,
    point_edge_color: str = "black",
    point_edge_width: float = 0.25,
    scatter_kwargs: Optional[Mapping] = None,
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    threshold_lines: bool = True,
    threshold_line_kwargs: Optional[Mapping] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (4.0, 3.6),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Coverage × mean ψ_RI scatter of :func:`sclr.tl.intron_retention`.

    Companions: :func:`ir_paired` (per-group ψ_A vs ψ_B) and
    :func:`ir_distribution` (per-group ECDF).

    Parameters
    ----------
    ldata
        Container; requires ``mod['event']`` and a prior
        :func:`sclr.tl.intron_retention` call whose results land at
        ``ldata.mod['event'].uns[key]['results']``.
    key
        Key under ``ldata.mod['event'].uns`` (default ``"intron_retention"``).
    group_a, group_b
        Which pair to read effect / p columns from. When the result
        table contains exactly one pair, both are auto-detected.
    co_threshold, post_threshold
        Define the co-tx / post-tx regimes. Default ``(0.3, 0.7)``: the
        intermediate band is ``ψ ∈ [0.3, 0.7]``. Both must lie in (0, 1)
        and ``co_threshold < post_threshold``.
    coverage_layer_pair
        Names of the two ``mod['event'].layers`` used to assemble total
        coverage. Default ``("inclusion", "exclusion")`` — the contract
        :func:`sclr.pp.compute_psi` lays down.
    min_coverage
        Per-event filter: total reads (sum over cells of inclusion +
        exclusion) below this are excluded from the plot. Default
        ``10`` — matches the typical :func:`sclr.tl.dsplice`
        ``min_coverage``.
    pvalue_col, effect_col
        Result-table columns used to assemble the volcano-style
        categorisation. Defaults: ``"p_adj"`` / ``"effect_size"``.
    pvalue_thresh, effect_thresh
        Cutoffs forwarded to the 5-bucket categoriser.
    show_regimes
        Shade the co-tx and post-tx regime bands.
    regime_alpha, regime_colors
        Visual tuning for the regime bands. ``regime_colors[0]`` is the
        co-tx band, ``[1]`` is the post-tx band.
    label_top
        Number of high-impact events to annotate. Eligibility uses the
        same ``up``/``down`` rule as :func:`sclr.pl.dtu_volcano`. Set
        ``0`` to disable.
    label_by
        Ranking metric for label selection.
    label_col
        Column on the event modality's ``var`` used as the label text
        (e.g. ``"gene_id"``). ``None`` labels with the raw ``event_id``.
    label_kwargs, arrow_kwargs, use_adjusttext
        Forwarded to :func:`sclr.pl._utils.place_labels`.
    palette
        Palette spec for the 5-bucket categories (default ``"volcano5"``).
    category_order
        Permutation of the canonical 5 categories.
    point_size, point_alpha, point_edge_color, point_edge_width,
    scatter_kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.
    legend, legend_kwargs
        Show/customise the legend.
    threshold_lines, threshold_line_kwargs
        Draw horizontal guides at ``co_threshold`` / ``post_threshold``.
    title, xlabel, ylabel
        Override the auto-derived axis labels.
    xlim, ylim, figsize, ax, show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.

    Raises
    ------
    ValueError
        Required modality / layers / result-table missing; threshold
        ordering wrong; pair ambiguous / unknown.
    """
    caller = "pl.ir_kinetics"
    validate_category_order(category_order, caller=caller)
    ev, results, incl_total, excl_total, mean_psi_all, _, keep, event_ids = (
        _load_ri_summaries(
            ldata, key=key, coverage_layer_pair=coverage_layer_pair,
            groupby=None, min_coverage=min_coverage,
            co_threshold=co_threshold, post_threshold=post_threshold,
            caller=caller,
        )
    )
    common_ids, pos, eff, p, categories, ga, gb = _align_pair(
        results, group_a=group_a, group_b=group_b,
        event_ids=event_ids, keep=keep,
        effect_col=effect_col, pvalue_col=pvalue_col,
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
        caller=caller,
    )

    total = incl_total[pos] + excl_total[pos]
    psi_mean = mean_psi_all[pos]
    log_cov = np.log10(np.maximum(total, 1.0))

    ax = prepare_ax(
        ax,
        figsize=figsize,
        frameon=True,
        title=title or f"IR kinetics: {ga} vs {gb}",
        xlabel=xlabel or "log10(total inclusion + exclusion reads)",
        ylabel=ylabel or "mean ψ_RI across all cells",
    )

    if show_regimes:
        _shade_regimes(
            ax=ax,
            co_threshold=co_threshold, post_threshold=post_threshold,
            regime_alpha=regime_alpha, regime_colors=regime_colors,
            axis="y",
        )

    # Use the shared volcano category scatter — same colour story
    handles, _ = draw_scatter_by_category(
        ax=ax,
        eff=log_cov, neglog_p=psi_mean, categories=categories,
        palette=palette, category_order=category_order,
        point_size=point_size, point_alpha=point_alpha,
        point_edge_color=point_edge_color, point_edge_width=point_edge_width,
        scatter_kwargs=scatter_kwargs,
    )

    if threshold_lines:
        draw_threshold_lines(
            ax,
            hlines=(co_threshold, post_threshold),
            line_kwargs=threshold_line_kwargs,
        )

    if label_top > 0:
        order = select_top_for_labels(
            eff=eff, p=p, neglog_p=neg_log10_safe(p),
            categories=categories, label_top=label_top, label_by=label_by,
            caller=caller,
        )
        if order.size:
            text_labels = _resolve_event_labels(
                ev, common_ids[order], label_col, caller=caller,
            )
            place_labels(
                ax,
                log_cov[order], psi_mean[order], text_labels,
                text_kwargs=label_kwargs,
                arrow_kwargs=arrow_kwargs,
                use_adjusttext=use_adjusttext,
            )

    if legend:
        legend_lines = [
            plt.Line2D([], [], color=regime_colors[0], lw=6, alpha=regime_alpha + 0.2,
                       label=f"co-tx (ψ < {co_threshold:g})"),
            plt.Line2D([], [], color=regime_colors[1], lw=6, alpha=regime_alpha + 0.2,
                       label=f"post-tx (ψ > {post_threshold:g})"),
        ]
        handles = legend_lines + handles
        attach_volcano_legend(ax=ax, handles=handles, legend_kwargs=legend_kwargs)

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(-0.02, 1.02)

    return _finalize_ax(ax, show=show, save=save)


def ir_paired(
    ldata: LongData,
    *,
    groupby: str,
    key: str = "intron_retention",
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    co_threshold: float = 0.3,
    post_threshold: float = 0.7,
    coverage_layer_pair: tuple[str, str] = ("inclusion", "exclusion"),
    min_coverage: int = 10,
    pvalue_col: str = "p_adj",
    effect_col: str = "effect_size",
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    show_regimes: bool = True,
    regime_alpha: float = 0.12,
    regime_colors: tuple[str, str] = ("#a6cee3", "#fb9a99"),
    label_top: int = 8,
    label_by: LabelBy = "combined",
    label_col: Optional[str] = None,
    label_kwargs: Optional[Mapping] = None,
    arrow_kwargs: Optional[Mapping] = None,
    use_adjusttext: Optional[bool] = None,
    palette: PaletteSpec = "volcano5",
    category_order: Sequence[str] = DEFAULT_CATEGORY_ORDER,
    point_size: float = 22.0,
    point_alpha: float = 0.8,
    point_edge_color: str = "black",
    point_edge_width: float = 0.25,
    scatter_kwargs: Optional[Mapping] = None,
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    threshold_lines: bool = True,
    threshold_line_kwargs: Optional[Mapping] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (4.0, 3.6),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Per-group ψ_A vs ψ_B scatter of :func:`sclr.tl.intron_retention`.

    Off-diagonal events shifted retention between the two groups; the
    diagonal is the no-change reference. Companions: :func:`ir_kinetics`
    and :func:`ir_distribution`.

    Parameters
    ----------
    ldata
        Container; requires ``mod['event']`` and a prior
        :func:`sclr.tl.intron_retention` call whose results land at
        ``ldata.mod['event'].uns[key]['results']``.
    groupby
        ``ldata.mod['gene'].obs`` column holding the groups the per-group
        mean ψ_RI vectors are computed over. Use the same column you
        passed to :func:`sclr.tl.intron_retention`.
    key
        Key under ``ldata.mod['event'].uns`` (default ``"intron_retention"``).
    group_a, group_b
        Which pair to plot (x = ``group_a``, y = ``group_b``). When the
        result table contains exactly one pair, both are auto-detected.
    co_threshold, post_threshold
        Define the co-tx / post-tx regimes (shaded on both axes).
    coverage_layer_pair
        Names of the two ``mod['event'].layers`` used to assemble total
        coverage. Default ``("inclusion", "exclusion")``.
    min_coverage
        Per-event filter: total reads (sum over cells of inclusion +
        exclusion) below this are excluded from the plot.
    pvalue_col, effect_col
        Result-table columns used to assemble the volcano-style
        categorisation. Defaults: ``"p_adj"`` / ``"effect_size"``.
    pvalue_thresh, effect_thresh
        Cutoffs forwarded to the 5-bucket categoriser.
    show_regimes
        Shade the co-tx and post-tx regime bands on both axes.
    regime_alpha, regime_colors
        Visual tuning for the regime bands.
    label_top
        Number of high-impact events to annotate. Set ``0`` to disable.
    label_by
        Ranking metric for label selection.
    label_col
        Column on the event modality's ``var`` used as the label text.
        ``None`` labels with the raw ``event_id``.
    label_kwargs, arrow_kwargs, use_adjusttext
        Forwarded to :func:`sclr.pl._utils.place_labels`.
    palette
        Palette spec for the 5-bucket categories (default ``"volcano5"``).
    category_order
        Permutation of the canonical 5 categories.
    point_size, point_alpha, point_edge_color, point_edge_width,
    scatter_kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.
    legend, legend_kwargs
        Show/customise the legend.
    threshold_lines, threshold_line_kwargs
        Draw the y=x reference plus ``co_threshold`` / ``post_threshold``
        guides on both axes.
    title, xlabel, ylabel
        Override the auto-derived axis labels.
    xlim, ylim, figsize, ax, show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.

    Raises
    ------
    ValueError
        Required modality / layers / result-table missing; threshold
        ordering wrong; pair ambiguous / unknown; a result-table group
        missing from ``obs[groupby]``.
    """
    caller = "pl.ir_paired"
    validate_category_order(category_order, caller=caller)
    ev, results, _, _, _, per_group, keep, event_ids = _load_ri_summaries(
        ldata, key=key, coverage_layer_pair=coverage_layer_pair,
        groupby=groupby, min_coverage=min_coverage,
        co_threshold=co_threshold, post_threshold=post_threshold,
        caller=caller,
    )
    common_ids, pos, eff, p, categories, ga, gb = _align_pair(
        results, group_a=group_a, group_b=group_b,
        event_ids=event_ids, keep=keep,
        effect_col=effect_col, pvalue_col=pvalue_col,
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
        caller=caller,
    )
    if ga not in per_group or gb not in per_group:
        raise ValueError(
            f"{caller}: pair ({ga!r}, {gb!r}) is in the result table "
            f"but at least one group is missing from obs[{groupby!r}] = "
            f"{sorted(per_group)!r}. Use the same groupby you passed to "
            "tl.intron_retention."
        )
    psi_a = per_group[ga][pos]
    psi_b = per_group[gb][pos]

    ax = prepare_ax(
        ax, figsize=figsize, frameon=True,
        title=title or f"IR kinetics — paired ψ ({ga} vs {gb})",
        xlabel=xlabel or f"mean ψ_RI in {ga}",
        ylabel=ylabel or f"mean ψ_RI in {gb}",
    )

    if show_regimes:
        _shade_regimes(
            ax=ax, co_threshold=co_threshold, post_threshold=post_threshold,
            regime_alpha=regime_alpha, regime_colors=regime_colors,
            axis="both",
        )

    handles, _ = draw_scatter_by_category(
        ax=ax,
        eff=psi_a, neglog_p=psi_b, categories=categories,
        palette=palette, category_order=category_order,
        point_size=point_size, point_alpha=point_alpha,
        point_edge_color=point_edge_color, point_edge_width=point_edge_width,
        scatter_kwargs=scatter_kwargs,
    )

    if threshold_lines:
        # Diagonal + horizontal / vertical regime guides
        diag_kw: dict = {"color": "grey", "linestyle": "--",
                         "linewidth": 0.6, "alpha": 0.7}
        if threshold_line_kwargs:
            diag_kw.update(threshold_line_kwargs)
        ax.plot([0, 1], [0, 1], transform=ax.transAxes, **diag_kw)
        draw_threshold_lines(
            ax,
            vlines=(co_threshold, post_threshold),
            hlines=(co_threshold, post_threshold),
            line_kwargs=threshold_line_kwargs,
        )

    if label_top > 0:
        order = select_top_for_labels(
            eff=eff, p=p, neglog_p=neg_log10_safe(p),
            categories=categories, label_top=label_top, label_by=label_by,
            caller=caller,
        )
        if order.size:
            text_labels = _resolve_event_labels(
                ev, common_ids[order], label_col, caller=caller,
            )
            place_labels(
                ax,
                psi_a[order], psi_b[order], text_labels,
                text_kwargs=label_kwargs,
                arrow_kwargs=arrow_kwargs,
                use_adjusttext=use_adjusttext,
            )

    if legend:
        attach_volcano_legend(ax=ax, handles=handles, legend_kwargs=legend_kwargs)

    ax.set_xlim(xlim if xlim else (-0.02, 1.02))
    ax.set_ylim(ylim if ylim else (-0.02, 1.02))
    ax.set_aspect("equal", adjustable="box")
    return _finalize_ax(ax, show=show, save=save)


def ir_distribution(
    ldata: LongData,
    *,
    groupby: str,
    key: str = "intron_retention",
    co_threshold: float = 0.3,
    post_threshold: float = 0.7,
    coverage_layer_pair: tuple[str, str] = ("inclusion", "exclusion"),
    min_coverage: int = 10,
    show_regimes: bool = True,
    regime_alpha: float = 0.12,
    regime_colors: tuple[str, str] = ("#a6cee3", "#fb9a99"),
    palette: PaletteSpec = "omicverse28",
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (4.0, 3.6),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Per-group ECDF of mean ψ_RI across retained-intron events.

    Shows the *shape* of the retention distribution shift rather than
    individual events. Companions: :func:`ir_kinetics` and
    :func:`ir_paired`.

    Parameters
    ----------
    ldata
        Container; requires ``mod['event']`` and a prior
        :func:`sclr.tl.intron_retention` call whose results land at
        ``ldata.mod['event'].uns[key]['results']``.
    groupby
        ``ldata.mod['gene'].obs`` column; one ECDF curve is drawn per
        group.
    key
        Key under ``ldata.mod['event'].uns`` (default ``"intron_retention"``).
    co_threshold, post_threshold
        Define the co-tx / post-tx regimes (shaded along x).
    coverage_layer_pair
        Names of the two ``mod['event'].layers`` used to assemble total
        coverage. Default ``("inclusion", "exclusion")``.
    min_coverage
        Per-event filter: total reads (sum over cells of inclusion +
        exclusion) below this are excluded event-wise.
    show_regimes
        Shade the co-tx and post-tx regime bands.
    regime_alpha, regime_colors
        Visual tuning for the regime bands.
    palette
        Per-group palette spec (default ``"omicverse28"``).
    legend, legend_kwargs
        Show/customise the per-group legend.
    title, xlabel, ylabel
        Override the auto-derived axis labels.
    xlim, ylim, figsize, ax, show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.

    Raises
    ------
    ValueError
        Required modality / layers / result-table missing; threshold
        ordering wrong; ``groupby`` column absent.
    """
    caller = "pl.ir_distribution"
    _, _, _, _, _, per_group, keep, _ = _load_ri_summaries(
        ldata, key=key, coverage_layer_pair=coverage_layer_pair,
        groupby=groupby, min_coverage=min_coverage,
        co_threshold=co_threshold, post_threshold=post_threshold,
        caller=caller,
    )
    groups = get_obs_column(ldata, groupby, kwarg_name="groupby")
    group_labels = [str(g) for g in ordered_categories(groups) if str(g) in per_group]
    if not group_labels:
        raise ValueError(
            f"{caller}: no groups overlap between obs[{groupby!r}] and "
            "the computed per-group ψ_RI dict."
        )
    ax = prepare_ax(
        ax, figsize=figsize, frameon=True,
        title=title or f"IR kinetics — ψ_RI ECDF by {groupby}",
        xlabel=xlabel or "mean ψ_RI",
        ylabel=ylabel or "cumulative fraction of events",
    )
    if show_regimes:
        _shade_regimes(
            ax=ax, co_threshold=co_threshold, post_threshold=post_threshold,
            regime_alpha=regime_alpha, regime_colors=regime_colors,
            axis="x",
        )
    color_map = resolve_palette(group_labels, palette)
    for g in group_labels:
        vals = per_group[g][keep]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        xs = np.sort(vals)
        ys = np.linspace(1.0 / xs.size, 1.0, xs.size)
        ax.step(xs, ys, where="post", color=color_map[g], linewidth=1.4, label=g)
    ax.set_xlim(xlim if xlim else (-0.02, 1.02))
    ax.set_ylim(ylim if ylim else (0.0, 1.02))
    if legend:
        lkw: dict = {"loc": "best", "frameon": False}
        if legend_kwargs:
            lkw.update(legend_kwargs)
        ax.legend(**lkw, title=groupby)
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------


def _load_ri_summaries(
    ldata: LongData,
    *,
    key: str,
    coverage_layer_pair: tuple[str, str],
    groupby: Optional[str],
    min_coverage: int,
    co_threshold: float,
    post_threshold: float,
    caller: str,
):
    """Validate inputs, fetch the :func:`sclr.tl.intron_retention` payload
    and compute the per-event summaries every IR view starts from.

    Returns ``(ev, results, incl_total, excl_total, mean_psi_all,
    per_group, keep, event_ids)``; the vectors are aligned to the unique
    ``event_id`` order of the result index and ``keep`` masks events at
    or above ``min_coverage``.
    """
    if not (0.0 < co_threshold < post_threshold < 1.0):
        raise ValueError(
            f"{caller}: thresholds must satisfy "
            "0 < co_threshold < post_threshold < 1; "
            f"got co={co_threshold!r}, post={post_threshold!r}."
        )
    if "event" not in ldata.mod:
        raise ValueError(f"{caller} requires modality 'event'.")
    ev = ldata.mod["event"]
    _, results = read_uns_payload(
        ldata, key, caller=caller, modality="event",
        hint="Run sclr.tl.intron_retention(...) first.",
    )
    if results.empty:
        raise ValueError(
            f"{caller}: mod['event'].uns[{key!r}]['results'] is empty."
        )
    if "event_id" not in results.index.names:
        raise ValueError(
            f"{caller}: result index must carry an 'event_id' level."
        )
    incl_total, excl_total, mean_psi_all, per_group = _compute_event_summaries(
        ldata=ldata, ev=ev,
        groupby=groupby,
        coverage_layer_pair=coverage_layer_pair,
        results_index=results.index,
        caller=caller,
    )
    keep = (incl_total + excl_total) >= min_coverage
    if not keep.any():
        raise ValueError(
            f"{caller}: no RI events pass min_coverage={min_coverage} "
            "(the inclusion + exclusion total across cells). Re-run "
            "tl.intron_retention or relax the threshold."
        )
    event_ids = np.asarray(results.index.get_level_values("event_id").unique())
    return ev, results, incl_total, excl_total, mean_psi_all, per_group, keep, event_ids


def _align_pair(
    results: pd.DataFrame,
    *,
    group_a: Optional[str],
    group_b: Optional[str],
    event_ids: np.ndarray,
    keep: np.ndarray,
    effect_col: str,
    pvalue_col: str,
    pvalue_thresh: float,
    effect_thresh: float,
    caller: str,
):
    """Select the (group_a, group_b) result slice and align it to the
    coverage-filtered event set.

    Returns ``(common_ids, pos, eff, p, categories, ga, gb)`` where
    ``pos`` indexes the summary vectors from :func:`_load_ri_summaries`.
    """
    sub, ga, gb = select_pair(results, group_a, group_b, caller=caller)
    pair_ids = sub.index.get_level_values("event_id").to_numpy()
    common_ids = pair_ids[np.isin(pair_ids, event_ids[keep])]
    if common_ids.size == 0:
        raise ValueError(
            f"{caller}: no events overlap between tl.intron_retention "
            f"results pair {(ga, gb)!r} and the coverage-filtered event set."
        )
    pos = pd.Index(event_ids).get_indexer(common_ids)
    sub_aligned = sub.loc[common_ids]
    eff = sub_aligned[effect_col].to_numpy(dtype=float)
    p = sub_aligned[pvalue_col].to_numpy(dtype=float)
    categories = categorize(
        eff, p, pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
    )
    return common_ids, pos, eff, p, categories, ga, gb


def _compute_event_summaries(
    *,
    ldata: LongData,
    ev,
    groupby: Optional[str],
    coverage_layer_pair: tuple[str, str],
    results_index: pd.MultiIndex,
    caller: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[dict[str, np.ndarray]]]:
    """For every RI event in ``results``: total coverage, mean ψ, per-group ψ.

    Returns ``(incl_total, excl_total, mean_psi_all, per_group)``. Each
    vector is aligned with the ordered ``event_id`` level of
    ``results_index`` (i.e. ``unique()`` order).
    """
    inc_name, exc_name = coverage_layer_pair
    if inc_name not in ev.layers or exc_name not in ev.layers:
        raise ValueError(
            f"{caller}: mod['event'] is missing layer(s) "
            f"{coverage_layer_pair!r}; available: {sorted(ev.layers)}."
        )
    event_ids = list(results_index.get_level_values("event_id").unique())
    missing = [e for e in event_ids if e not in ev.var_names]
    if missing:
        raise ValueError(
            f"{caller}: {len(missing)} event(s) from the result table "
            "are not in mod['event'].var_names — the modality has been "
            f"reindexed. First few: {missing[:3]!r}."
        )
    col_idx = [ev.var_names.get_loc(e) for e in event_ids]
    incl_block = _dense_cols(ev.layers[inc_name], col_idx)
    excl_block = _dense_cols(ev.layers[exc_name], col_idx)
    incl_total = incl_block.sum(axis=0)
    excl_total = excl_block.sum(axis=0)

    # Per-cell ψ — use the modality's .X directly so we get the same
    # NaN-masking pp.compute_psi applied.
    psi = np.asarray(ev.X)[:, col_idx].astype(np.float64)
    with np.errstate(invalid="ignore"):
        mean_psi_all = np.nanmean(psi, axis=0)

    per_group: Optional[dict[str, np.ndarray]] = None
    if groupby is not None:
        groups = get_obs_column(ldata, groupby, kwarg_name="groupby").to_numpy()
        per_group = {}
        for g in pd.unique(groups):
            mask = (groups == g)
            if not mask.any():
                continue
            with np.errstate(invalid="ignore"):
                per_group[str(g)] = np.nanmean(psi[mask], axis=0)
    return incl_total, excl_total, mean_psi_all, per_group


def _dense_cols(layer, col_idx: list[int]) -> np.ndarray:
    """Slice ``layer[:, col_idx]`` and densify it to a float64 ndarray."""
    sub = layer[:, col_idx]
    return (sub.toarray() if sp.issparse(sub) else np.asarray(sub)).astype(np.float64)


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------


def _shade_regimes(
    *,
    ax: Axes,
    co_threshold: float, post_threshold: float,
    regime_alpha: float, regime_colors: tuple[str, str],
    axis: Literal["x", "y", "both"],
) -> None:
    """Shade the co-tx and post-tx regime bands on the requested axis."""
    co_c, post_c = regime_colors
    if axis in ("y", "both"):
        ax.axhspan(0.0, co_threshold, color=co_c, alpha=regime_alpha, zorder=0)
        ax.axhspan(post_threshold, 1.0, color=post_c, alpha=regime_alpha, zorder=0)
    if axis in ("x", "both"):
        ax.axvspan(0.0, co_threshold, color=co_c, alpha=regime_alpha, zorder=0)
        ax.axvspan(post_threshold, 1.0, color=post_c, alpha=regime_alpha, zorder=0)


def _resolve_event_labels(
    ev, event_ids: np.ndarray, label_col: Optional[str], *, caller: str,
) -> list[str]:
    """Map event IDs to label strings, falling back to the raw ID on miss."""
    if label_col is None:
        return [str(e) for e in event_ids]
    if label_col not in ev.var.columns:
        raise ValueError(
            f"{caller}: label_col={label_col!r} not in mod['event'].var; "
            f"available: {list(ev.var.columns)[:8]}..."
        )
    series = ev.var[label_col]
    out: list[str] = []
    for eid in event_ids:
        s = str(eid)
        if s in series.index and pd.notna(series.loc[s]):
            out.append(str(series.loc[s]))
        else:
            out.append(s)
    return out
