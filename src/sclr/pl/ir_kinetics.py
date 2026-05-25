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
don't have ChrRNA fractionation in the contract — so this plot is the
honest mid-ground: it shows the retention-ratio landscape across well-
covered events, with the co- and post-tx regimes shaded to give the
reader the standard kinetic mental model, plus the per-event
significance of any group difference. For an actual nascent-vs-mature
deconvolution the user should reach for a multi-fraction protocol; for
this view the data scLR has is sufficient.

Three view modes
----------------
- ``mode="kinetics"`` (default) — coverage (x) vs mean ``ψ_RI`` (y);
  the shaded background marks the co-tx (``ψ < co_threshold``) and
  post-tx (``ψ > post_threshold``) regimes. Point colour is the 5-bucket
  significance scheme.
- ``mode="paired"`` — mean ``ψ_RI`` of group A (x) vs group B (y), with
  the diagonal reference. Off-diagonal events shifted retention between
  groups. Point colour is the 5-bucket significance scheme.
- ``mode="distribution"`` — per-group ECDF of mean ``ψ_RI`` across
  events. The co- and post-tx threshold guides mark the same regimes as
  ``mode="kinetics"``. Useful when you care about the *shape* of the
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

from sclr._constants import EVENT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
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
    select_top_for_labels,
    validate_category_order,
)

__all__ = ["ir_kinetics"]


KineticsMode = Literal["kinetics", "paired", "distribution"]


def ir_kinetics(
    ldata: LongData,
    *,
    key: str = "intron_retention",
    mode: KineticsMode = "kinetics",
    groupby: Optional[str] = None,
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
    distribution_palette: PaletteSpec = "omicverse28",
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
    figsize: tuple[float, float] = (6, 5),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Intron-retention kinetics view of :func:`sclr.tl.intron_retention`.

    Parameters
    ----------
    ldata
        Container; requires ``mod['event']`` and a prior
        :func:`sclr.tl.intron_retention` call whose results land at
        ``ldata.event.uns[key]['results']``.
    key
        Key under ``ldata.event.uns`` (default ``"intron_retention"``).
    mode
        ``"kinetics"`` (default) / ``"paired"`` / ``"distribution"`` —
        see the module docstring.
    groupby
        ``ldata.gene.obs`` column. Required for ``mode="distribution"``.
        For ``mode="kinetics"`` it is optional; when ``None`` the panel
        uses the across-all-cells mean ``ψ_RI`` and colour-codes by the
        5-bucket significance of the *first* available pair in the
        result table.
    group_a, group_b
        Which pair to read effect / p columns from. When the result
        table contains exactly one pair, both are auto-detected. When
        ``mode="distribution"``, the panel shows every group from
        ``obs[groupby]`` instead and these arguments are ignored.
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
        ``min_coverage`` and gates ``mode="kinetics"`` /
        ``mode="paired"``. ``mode="distribution"`` applies the same
        filter event-wise.
    pvalue_col, effect_col
        Result-table columns used to assemble the volcano-style
        categorisation. Defaults: ``"p_adj"`` / ``"effect_size"``.
    pvalue_thresh, effect_thresh
        Cutoffs forwarded to the 5-bucket categoriser.
    show_regimes
        Shade the co-tx and post-tx regime bands (modes ``"kinetics"``
        and ``"distribution"``).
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
        Scatter-mode palette spec (defaults to the 5-bucket
        ``"volcano5"``).
    distribution_palette
        Per-group palette used by ``mode="distribution"``.
    category_order
        Permutation of the canonical 5 categories.
    point_size, point_alpha, point_edge_color, point_edge_width,
    scatter_kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.
    legend, legend_kwargs
        Show/customise the legend.
    threshold_lines, threshold_line_kwargs
        For ``mode="paired"`` only: draw a y=x reference plus the
        ``co_threshold`` / ``post_threshold`` lines on both axes.
        For ``mode="kinetics"``: regime band edges + horizontal at 0.5
        are drawn through this path.
    title, xlabel, ylabel
        Override the auto-derived axis labels.
    xlim, ylim, figsize, ax, show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValidationError
        Required modality / layers / result-table missing; ``mode``
        unknown; threshold ordering wrong; ``groupby`` required but
        absent; pair ambiguous / unknown.
    """
    if not (0.0 < co_threshold < post_threshold < 1.0):
        raise ValidationError(
            f"pl.ir_kinetics: thresholds must satisfy "
            "0 < co_threshold < post_threshold < 1; "
            f"got co={co_threshold!r}, post={post_threshold!r}."
        )
    if mode not in ("kinetics", "paired", "distribution"):
        raise ValidationError(
            f"pl.ir_kinetics: mode={mode!r}; expected 'kinetics', "
            "'paired', or 'distribution'."
        )
    validate_category_order(category_order, caller="pl.ir_kinetics")

    ldata.require(EVENT, _caller="pl.ir_kinetics")
    ev = ldata.event
    results = _fetch_results(ev, key)
    incl_total, excl_total, mean_psi_all, per_group = _compute_event_summaries(
        ldata=ldata, ev=ev,
        groupby=groupby,
        coverage_layer_pair=coverage_layer_pair,
        results_index=results.index,
    )
    keep = (incl_total + excl_total) >= min_coverage
    if not keep.any():
        raise ValidationError(
            f"pl.ir_kinetics: no RI events pass min_coverage={min_coverage} "
            "(the inclusion + exclusion total across cells). Re-run "
            "tl.intron_retention or relax the threshold."
        )
    event_ids = np.asarray(results.index.get_level_values("event_id").unique())

    if mode == "distribution":
        return _draw_distribution(
            ax=ax,
            ldata=ldata, ev=ev, groupby=groupby,
            event_ids=event_ids, keep=keep,
            per_group=per_group,
            co_threshold=co_threshold,
            post_threshold=post_threshold,
            show_regimes=show_regimes,
            regime_alpha=regime_alpha, regime_colors=regime_colors,
            palette=distribution_palette,
            legend=legend, legend_kwargs=legend_kwargs,
            title=title, xlabel=xlabel, ylabel=ylabel,
            xlim=xlim, ylim=ylim,
            figsize=figsize, show=show, save=save,
        )

    # --- scatter modes (kinetics / paired) ---------------------------------
    pair, sub = _select_pair(results, group_a, group_b)
    pair_ids = sub.index.get_level_values("event_id").to_numpy()
    # Sub-table reindex by event_ids — they are unique within one pair.
    # Subset our coverage / psi vectors to those event ids in the same order.
    common_ids = pair_ids[np.isin(pair_ids, event_ids[keep])]
    if common_ids.size == 0:
        raise ValidationError(
            "pl.ir_kinetics: no events overlap between tl.intron_retention "
            f"results pair {pair!r} and the coverage-filtered event set."
        )
    pos = pd.Index(event_ids).get_indexer(common_ids)
    sub_aligned = sub.loc[common_ids]
    eff = sub_aligned[effect_col].to_numpy(dtype=float)
    p = sub_aligned[pvalue_col].to_numpy(dtype=float)
    categories = categorize(
        eff, p, pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
    )

    if mode == "kinetics":
        return _draw_kinetics(
            ax=ax,
            event_ids=common_ids, pos=pos,
            incl_total=incl_total, excl_total=excl_total,
            mean_psi_all=mean_psi_all,
            categories=categories, eff=eff, p=p,
            co_threshold=co_threshold, post_threshold=post_threshold,
            show_regimes=show_regimes,
            regime_alpha=regime_alpha, regime_colors=regime_colors,
            palette=palette, category_order=category_order,
            point_size=point_size, point_alpha=point_alpha,
            point_edge_color=point_edge_color, point_edge_width=point_edge_width,
            scatter_kwargs=scatter_kwargs,
            label_top=label_top, label_by=label_by, label_col=label_col,
            label_kwargs=label_kwargs, arrow_kwargs=arrow_kwargs,
            use_adjusttext=use_adjusttext,
            ev=ev,
            legend=legend, legend_kwargs=legend_kwargs,
            threshold_lines=threshold_lines,
            threshold_line_kwargs=threshold_line_kwargs,
            title=title, xlabel=xlabel, ylabel=ylabel,
            xlim=xlim, ylim=ylim,
            pair=pair, pvalue_col=pvalue_col,
            figsize=figsize, show=show, save=save,
        )
    # mode == "paired"
    if per_group is None:
        raise ValidationError(
            "pl.ir_kinetics: mode='paired' requires groupby= so per-group "
            "mean ψ_RI vectors can be computed."
        )
    ga, gb = pair
    if ga not in per_group or gb not in per_group:
        raise ValidationError(
            f"pl.ir_kinetics: pair ({ga!r}, {gb!r}) is in the result table "
            f"but at least one group is missing from obs[{groupby!r}] = "
            f"{sorted(per_group)!r}. Use the same groupby you passed to "
            "tl.intron_retention."
        )
    psi_a = per_group[ga][pos]
    psi_b = per_group[gb][pos]
    return _draw_paired(
        ax=ax,
        event_ids=common_ids, psi_a=psi_a, psi_b=psi_b,
        categories=categories, eff=eff, p=p,
        ga=ga, gb=gb,
        palette=palette, category_order=category_order,
        point_size=point_size, point_alpha=point_alpha,
        point_edge_color=point_edge_color, point_edge_width=point_edge_width,
        scatter_kwargs=scatter_kwargs,
        co_threshold=co_threshold, post_threshold=post_threshold,
        show_regimes=show_regimes,
        regime_alpha=regime_alpha, regime_colors=regime_colors,
        label_top=label_top, label_by=label_by, label_col=label_col,
        label_kwargs=label_kwargs, arrow_kwargs=arrow_kwargs,
        use_adjusttext=use_adjusttext,
        ev=ev,
        legend=legend, legend_kwargs=legend_kwargs,
        threshold_lines=threshold_lines,
        threshold_line_kwargs=threshold_line_kwargs,
        title=title, xlabel=xlabel, ylabel=ylabel,
        xlim=xlim, ylim=ylim,
        figsize=figsize, show=show, save=save,
    )


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------


def _fetch_results(ev, key: str) -> pd.DataFrame:
    """Fetch and validate ``ev.uns[key]['results']`` from the event modality."""
    if key not in ev.uns:
        raise ValidationError(
            f"pl.ir_kinetics: ldata.event.uns has no key {key!r}; "
            f"available: {sorted(ev.uns)}. Run sclr.tl.intron_retention(...) "
            "first."
        )
    payload = ev.uns[key]
    if not isinstance(payload, Mapping) or "results" not in payload:
        raise ValidationError(
            f"pl.ir_kinetics: ldata.event.uns[{key!r}] does not contain a "
            f"'results' DataFrame (got {type(payload).__name__})."
        )
    df = payload["results"]
    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"pl.ir_kinetics: ldata.event.uns[{key!r}]['results'] must be a "
            f"DataFrame, got {type(df).__name__}."
        )
    if df.empty:
        raise ValidationError(
            f"pl.ir_kinetics: ldata.event.uns[{key!r}]['results'] is empty."
        )
    if "event_id" not in df.index.names:
        raise ValidationError(
            "pl.ir_kinetics: result index must carry an 'event_id' level."
        )
    return df


def _compute_event_summaries(
    *,
    ldata: LongData,
    ev,
    groupby: Optional[str],
    coverage_layer_pair: tuple[str, str],
    results_index: pd.MultiIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[dict[str, np.ndarray]]]:
    """For every RI event in ``results``: total coverage, mean ψ, per-group ψ.

    Returns ``(incl_total, excl_total, mean_psi_all, per_group)``. Each
    vector is aligned with the ordered ``event_id`` level of
    ``results_index`` (i.e. ``unique()`` order).
    """
    inc_name, exc_name = coverage_layer_pair
    if inc_name not in ev.layers or exc_name not in ev.layers:
        raise ValidationError(
            f"pl.ir_kinetics: mod['event'] is missing layer(s) "
            f"{coverage_layer_pair!r}; available: {sorted(ev.layers)}."
        )
    event_ids = list(results_index.get_level_values("event_id").unique())
    missing = [e for e in event_ids if e not in ev.var_names]
    if missing:
        raise ValidationError(
            f"pl.ir_kinetics: {len(missing)} event(s) from the result table "
            "are not in mod['event'].var_names — the modality has been "
            f"reindexed. First few: {missing[:3]!r}."
        )
    col_idx = [ev.var_names.get_loc(e) for e in event_ids]
    incl_block = _dense_cols(ev.layers[inc_name], col_idx)
    excl_block = _dense_cols(ev.layers[exc_name], col_idx)
    total_block = incl_block + excl_block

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


def _select_pair(
    df: pd.DataFrame,
    group_a: Optional[str],
    group_b: Optional[str],
) -> tuple[tuple[str, str], pd.DataFrame]:
    """Return ``(pair, sub_table)`` for the requested ``(group_a, group_b)``."""
    if not all(lvl in df.index.names for lvl in ("group_a", "group_b")):
        raise ValidationError(
            "pl.ir_kinetics: results index must have ('group_a', 'group_b') "
            f"levels; got {df.index.names}."
        )
    available = (
        df.index.droplevel("event_id").unique().tolist()
        if "event_id" in df.index.names
        else df.index.unique().tolist()
    )
    if group_a is None and group_b is None:
        if len(available) == 1:
            pair = available[0]
        else:
            raise ValidationError(
                f"pl.ir_kinetics: multiple group pairs ({len(available)}); "
                "pass group_a= and group_b= to disambiguate. "
                f"Available pairs: {available[:6]}..."
            )
    elif group_a is None or group_b is None:
        raise ValidationError(
            "pl.ir_kinetics: pass BOTH group_a and group_b, or neither."
        )
    else:
        pair = (group_a, group_b)
        if pair not in available:
            raise ValidationError(
                f"pl.ir_kinetics: pair {pair!r} not in results. Available: "
                f"{available[:6]}..."
            )
    sub = df.xs(pair, level=("group_a", "group_b"))
    return pair, sub


# ---------------------------------------------------------------------------
# kinetics mode
# ---------------------------------------------------------------------------


def _draw_kinetics(
    *,
    ax: Optional[Axes],
    event_ids: np.ndarray, pos: np.ndarray,
    incl_total: np.ndarray, excl_total: np.ndarray,
    mean_psi_all: np.ndarray,
    categories: np.ndarray, eff: np.ndarray, p: np.ndarray,
    co_threshold: float, post_threshold: float,
    show_regimes: bool, regime_alpha: float,
    regime_colors: tuple[str, str],
    palette: PaletteSpec, category_order: Sequence[str],
    point_size: float, point_alpha: float,
    point_edge_color: str, point_edge_width: float,
    scatter_kwargs: Optional[Mapping],
    label_top: int, label_by: LabelBy, label_col: Optional[str],
    label_kwargs: Optional[Mapping], arrow_kwargs: Optional[Mapping],
    use_adjusttext: Optional[bool],
    ev,
    legend: bool, legend_kwargs: Optional[Mapping],
    threshold_lines: bool, threshold_line_kwargs: Optional[Mapping],
    title: Optional[str], xlabel: Optional[str], ylabel: Optional[str],
    xlim: Optional[tuple[float, float]], ylim: Optional[tuple[float, float]],
    pair: tuple[str, str],
    pvalue_col: str,
    figsize: tuple[float, float],
    show: bool, save: Union[str, Path, None],
) -> Axes:
    """Render the ``mode='kinetics'`` panel: coverage × mean ψ scatter."""
    total = incl_total[pos] + excl_total[pos]
    psi_mean = mean_psi_all[pos]
    log_cov = np.log10(np.maximum(total, 1.0))

    ax = prepare_ax(
        ax,
        figsize=figsize,
        frameon=True,
        title=title or f"IR kinetics: {pair[0]} vs {pair[1]}",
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
            caller="pl.ir_kinetics",
        )
        if order.size:
            text_labels = _resolve_event_labels(ev, event_ids[order], label_col)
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


# ---------------------------------------------------------------------------
# paired mode
# ---------------------------------------------------------------------------


def _draw_paired(
    *,
    ax: Optional[Axes],
    event_ids: np.ndarray,
    psi_a: np.ndarray, psi_b: np.ndarray,
    categories: np.ndarray, eff: np.ndarray, p: np.ndarray,
    ga: str, gb: str,
    palette: PaletteSpec, category_order: Sequence[str],
    point_size: float, point_alpha: float,
    point_edge_color: str, point_edge_width: float,
    scatter_kwargs: Optional[Mapping],
    co_threshold: float, post_threshold: float,
    show_regimes: bool, regime_alpha: float,
    regime_colors: tuple[str, str],
    label_top: int, label_by: LabelBy, label_col: Optional[str],
    label_kwargs: Optional[Mapping], arrow_kwargs: Optional[Mapping],
    use_adjusttext: Optional[bool],
    ev,
    legend: bool, legend_kwargs: Optional[Mapping],
    threshold_lines: bool, threshold_line_kwargs: Optional[Mapping],
    title: Optional[str], xlabel: Optional[str], ylabel: Optional[str],
    xlim: Optional[tuple[float, float]], ylim: Optional[tuple[float, float]],
    figsize: tuple[float, float],
    show: bool, save: Union[str, Path, None],
) -> Axes:
    """Render the ``mode='paired'`` panel: per-group ψ_A vs ψ_B scatter."""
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
            caller="pl.ir_kinetics",
        )
        if order.size:
            text_labels = _resolve_event_labels(ev, event_ids[order], label_col)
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


# ---------------------------------------------------------------------------
# distribution mode
# ---------------------------------------------------------------------------


def _draw_distribution(
    *,
    ax: Optional[Axes],
    ldata: LongData, ev, groupby: Optional[str],
    event_ids: np.ndarray, keep: np.ndarray,
    per_group: Optional[dict[str, np.ndarray]],
    co_threshold: float, post_threshold: float,
    show_regimes: bool, regime_alpha: float,
    regime_colors: tuple[str, str],
    palette: PaletteSpec,
    legend: bool, legend_kwargs: Optional[Mapping],
    title: Optional[str], xlabel: Optional[str], ylabel: Optional[str],
    xlim: Optional[tuple[float, float]], ylim: Optional[tuple[float, float]],
    figsize: tuple[float, float],
    show: bool, save: Union[str, Path, None],
) -> Axes:
    """Render the ``mode='distribution'`` panel: per-group ECDF of mean ψ_RI."""
    if groupby is None or per_group is None:
        raise ValidationError(
            "pl.ir_kinetics(mode='distribution'): requires groupby= so "
            "per-group ψ_RI distributions can be computed."
        )
    groups = get_obs_column(ldata, groupby, kwarg_name="groupby")
    group_labels = [str(g) for g in ordered_categories(groups) if str(g) in per_group]
    if not group_labels:
        raise ValidationError(
            "pl.ir_kinetics(mode='distribution'): no groups overlap between "
            f"obs[{groupby!r}] and the computed per-group ψ_RI dict."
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
        lkw: dict = {"loc": "best", "fontsize": 8, "frameon": False}
        if legend_kwargs:
            lkw.update(legend_kwargs)
        ax.legend(**lkw, title=groupby)
    return _finalize_ax(ax, show=show, save=save)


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
    ev, event_ids: np.ndarray, label_col: Optional[str],
) -> list[str]:
    """Map event IDs to label strings, falling back to the raw ID on miss."""
    if label_col is None:
        return [str(e) for e in event_ids]
    if label_col not in ev.var.columns:
        raise ValidationError(
            f"pl.ir_kinetics: label_col={label_col!r} not in mod['event'].var; "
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
