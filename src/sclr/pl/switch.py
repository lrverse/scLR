"""Stacked-proportion plot for isoform switch results.

Consumes ``ldata.mod['gene'].uns[key]`` written by :func:`sclr.tl.switch`. For a
focal gene, draws each transcript's mean proportion across bins of the
``along`` covariate (a pseudotime or categorical state), stacked so the
column totals to ~1 when fed ``layer='proportion'``.

The switch ``results`` table is per-gene (one row per gene that passed
``min_delta_pi``) with the ``dominant_tx_id`` — the transcript whose
``|Δπ|`` was largest. We use that to optionally highlight the
"switching" transcript with a trace overlay and a legend marker.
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
from matplotlib.lines import Line2D

from lrdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    bin_continuous,
    get_obs_column,
    is_categorical,
    ordered_categories,
    place_labels,
    prepare_ax,
    resolve_transcripts_for_gene,
)

OrderingT = Literal[
    "switch_endpoint",
    "dominant_first",
    "mean_proportion",
    "explicit",
]
StyleT = Literal["area", "bar", "auto"]


def switch_plot(
    ldata: LongData,
    gene: str,
    *,
    along: Optional[str] = None,
    key: str = "switch",
    transcripts: Optional[Sequence[str]] = None,
    ordering: OrderingT = "switch_endpoint",
    bins: Optional[int] = None,
    bin_strategy: Literal["deciles", "equal_width", "equal_count"] = "deciles",
    layer: str = "proportion",
    style: StyleT = "auto",
    palette: PaletteSpec = "omicverse28",
    show_dominant_trace: bool = True,
    dominant_trace_kwargs: Optional[Mapping] = None,
    annotate_dominant_in_legend: bool = True,
    annotate_significance: bool = True,
    significance_thresh: float = 0.05,
    fill_alpha: float = 0.9,
    bar_edge_color: str = "white",
    bar_edge_width: float = 0.3,
    bar_kwargs: Optional[Mapping] = None,
    area_kwargs: Optional[Mapping] = None,
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    legend_max_label_len: int = 22,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    figsize: tuple[float, float] = (4.2, 3.0),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Stacked-proportion plot of one gene's transcripts across ``along``.

    Parameters
    ----------
    ldata
        Container. Reads ``ldata.mod['transcript'].layers[layer]`` (per-cell proportion
        matrix) and ``ldata.mod['gene'].uns[key]`` (switch results + params).
    gene
        Focal gene_id. Resolved against the catalog (preferred) or
        ``ldata.mod['transcript'].var['gene_id']``.
    along
        Column in ``ldata.mod['gene'].obs``. ``None`` uses
        ``ldata.mod['gene'].uns[key]['params']['along']`` so the caller doesn't
        repeat themselves.
    key
        Key under ``ldata.mod['gene'].uns`` (default ``"switch"``).
    transcripts
        Subset of transcript IDs to draw. ``None`` (default) draws all
        transcripts of ``gene`` that are present in the modality.
    ordering
        Geometric stacking order:

        - ``"switch_endpoint"`` (default) — order by ``(last_bin_mean
          − first_bin_mean)`` ascending. Transcripts that lose
          proportion are at the bottom; gainers at the top. Best for
          visualizing a switch.
        - ``"dominant_first"`` — ``dominant_tx_id`` (per switch
          results) at the top of the stack; remaining transcripts by
          ``switch_endpoint``.
        - ``"mean_proportion"`` — descending mean across all cells.
        - ``"explicit"`` — preserve the order of ``transcripts=``;
          requires ``transcripts`` to be supplied.
    bins
        Number of bins for continuous ``along``. ``None`` falls back to
        10 — the plot's binning is independent of any prior
        :func:`sclr.tl.switch` call (which is categorical-only as of
        v0.2; for proper continuous-trajectory testing see
        :func:`sclr.tl.traj_switch`).
    bin_strategy
        Forwarded to :func:`sclr.pl._utils.bin_continuous`. Ignored for
        categorical ``along``.
    layer
        Per-cell proportion layer on the transcript modality. Must
        exist; we don't auto-compute. Default ``"proportion"``.
    style
        ``"auto"`` picks ``"area"`` for continuous ``along``, ``"bar"``
        for categorical. Override freely.
    palette
        Anything :func:`resolve_palette` accepts.
    show_dominant_trace
        Overlay the dominant transcript's per-bin mean as a thick line
        on top of the stack. Only drawn when switch results contain a
        row for this gene.
    dominant_trace_kwargs
        Forwarded to :meth:`Axes.plot`. Default style is a black line
        with line markers; override with e.g. ``{"color": "red"}``.
    annotate_dominant_in_legend
        Prefix the dominant transcript's legend entry with ``"★ "``.
    annotate_significance
        If switch results contain a row for ``gene`` with
        ``p_adj < significance_thresh``, append a star to the title.
    significance_thresh
        Cutoff used for the title star annotation.
    fill_alpha
        Alpha of stacked fills (both bar and area styles).
    bar_edge_color, bar_edge_width, bar_kwargs, area_kwargs
        Per-style cosmetic kwargs forwarded to ``ax.bar`` and
        ``ax.stackplot`` respectively. Use these for fine control;
        per-style defaults are tuned for publication.
    legend, legend_kwargs, legend_max_label_len
        Legend show / customize. Long transcript IDs are truncated to
        ``legend_max_label_len`` characters (with ``"…"``) to keep the
        legend readable.
    xlabel, ylabel, title
        Auto-derived when ``None``.
    figsize, ax, show, save
        Standard scanpy-style finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValueError
        Missing proportion ``layer`` on the transcript modality;
        unknown gene; empty bins; explicit-ordering without
        ``transcripts=``; ``along`` cannot be resolved (neither
        explicitly passed nor present in
        ``ldata.mod['gene'].uns[key]['params']['along']``);
        ``ldata.mod['gene'].uns[key]`` exists but is not a dict-with-results.

    Notes
    -----
    The plot is still drawn when no :func:`tl.switch` results exist for
    ``key`` (the key is simply absent from ``ldata.mod['gene'].uns``): the
    stack is rendered, but no significance star, no dominant trace,
    and the legend has no "★" marker. To require results, check
    ``key in ldata.mod['gene'].uns`` before calling.
    """
    if "transcript" not in ldata.mod:

        raise ValueError("pl.switch_plot" + f" requires modality {'transcript'!r}.")
    tx_ad = ldata.mod['transcript']
    if layer not in tx_ad.layers:
        raise ValueError(
            f"pl.switch_plot: layer {layer!r} not found on transcript "
            f"modality; available: {sorted(tx_ad.layers)}. Run "
            f"pp.normalize_proportion(...) first."
        )

    params, results = _fetch_switch_payload(ldata, key)
    along = _resolve_along(along, params)
    bins = _resolve_bins(bins)

    tx_list = _resolve_tx_list(ldata, gene, transcripts)
    if len(tx_list) < 2:
        raise ValueError(
            f"pl.switch_plot: gene {gene!r} has only {len(tx_list)} "
            f"transcript(s) in the modality (need ≥ 2 to show a switch). "
            f"Loosen pp.filter_transcripts or pass `transcripts=` explicitly."
        )

    along_values = get_obs_column(ldata, along, kwarg_name="along")
    bin_idx, bin_centers, bin_labels, is_cat = _bin_along(
        along_values, bins=bins, bin_strategy=bin_strategy
    )

    M, valid_bins = _per_bin_means(
        tx_ad=tx_ad, tx_list=tx_list, layer=layer, bin_idx=bin_idx, n_bins=len(bin_centers),
    )
    if not valid_bins.any():
        raise ValueError(
            "pl.switch_plot: no bins contain cells; check that `along` is "
            "not all NaN and that bin_strategy yields non-empty bins."
        )
    M = M[valid_bins]
    bin_centers = bin_centers[valid_bins]
    bin_labels = [b for b, keep in zip(bin_labels, valid_bins) if keep]

    dominant_tx_id = _maybe_dominant_tx_id(results, gene)
    order, ordered_tx = _order_transcripts(
        ordering=ordering, tx_list=tx_list, M=M,
        dominant_tx_id=dominant_tx_id, explicit=transcripts,
    )
    M_ord = M[:, order]
    color_map = resolve_palette(ordered_tx, palette)

    resolved_style = _resolve_style(style, is_cat)

    ax = prepare_ax(
        ax,
        figsize=figsize,
        frameon=True,
        title=title if title is not None else _default_title(
            gene, results, dominant_tx_id,
            annotate_significance=annotate_significance,
            significance_thresh=significance_thresh,
        ),
        xlabel=xlabel if xlabel is not None else along,
        ylabel=ylabel if ylabel is not None else f"mean({layer})",
    )

    if resolved_style == "area":
        _draw_area(
            ax=ax, bin_centers=bin_centers, M_ord=M_ord,
            ordered_tx=ordered_tx, color_map=color_map,
            fill_alpha=fill_alpha, area_kwargs=area_kwargs,
        )
    else:
        _draw_bars(
            ax=ax, bin_centers=bin_centers, bin_labels=bin_labels,
            M_ord=M_ord, ordered_tx=ordered_tx, color_map=color_map,
            fill_alpha=fill_alpha, bar_edge_color=bar_edge_color,
            bar_edge_width=bar_edge_width, bar_kwargs=bar_kwargs,
            is_cat=is_cat,
        )

    if show_dominant_trace and dominant_tx_id is not None and dominant_tx_id in ordered_tx:
        _draw_dominant_trace(
            ax=ax, bin_centers=bin_centers,
            M_ord=M_ord, ordered_tx=ordered_tx,
            dominant_tx_id=dominant_tx_id,
            dominant_trace_kwargs=dominant_trace_kwargs,
            resolved_style=resolved_style, is_cat=is_cat,
        )

    if legend:
        _draw_legend(
            ax=ax, ordered_tx=ordered_tx, color_map=color_map,
            dominant_tx_id=dominant_tx_id if annotate_dominant_in_legend else None,
            max_label_len=legend_max_label_len, legend_kwargs=legend_kwargs,
        )

    ax.figure.tight_layout()
    return _finalize_ax(ax, show=show, save=save)


def _fetch_switch_payload(ldata: LongData, key: str) -> tuple[dict, pd.DataFrame]:
    """Return ``(params, results_df)`` or an empty result table if absent.

    When ``key`` is missing from ``ldata.mod['gene'].uns`` an empty DataFrame is
    returned so the plot can still draw the stacked proportions (just
    without the dominant-trace, legend ★, or significance annotation).
    This is intentional — see :func:`switch_plot`'s ``Notes`` section.
    When ``key`` IS present but malformed, a ``ValueError`` is raised.
    """
    payload = ldata.mod['gene'].uns.get(key)
    if payload is None:
        return {}, pd.DataFrame(
            columns=["dominant_tx_id", "delta_pi_max", "ref_pi", "alt_pi",
                     "statistic", "p_value", "p_adj"]
        )
    if not isinstance(payload, Mapping) or "results" not in payload:
        raise ValueError(
            f"pl.switch_plot: ldata.mod['gene'].uns[{key!r}] does not contain a "
            f"'results' DataFrame (got {type(payload).__name__})."
        )
    params = dict(payload.get("params") or {})
    results = payload["results"]
    if not isinstance(results, pd.DataFrame):
        raise ValueError(
            f"pl.switch_plot: ldata.mod['gene'].uns[{key!r}]['results'] must be a "
            f"DataFrame, got {type(results).__name__}."
        )
    return params, results


def _resolve_along(along: Optional[str], params: Mapping) -> str:
    """Return explicit ``along`` else the one persisted by ``tl.switch``."""
    if along is not None:
        return along
    if "along" in params and params["along"] is not None:
        return str(params["along"])
    raise ValueError(
        "pl.switch_plot: along= is required when switch results are absent "
        "or their params['along'] was not stored. Pass along= explicitly."
    )


def _resolve_bins(bins: Optional[int]) -> int:
    """Pick a bin count for the continuous-along path.

    pl.switch_plot owns its own binning; tl.switch no longer carries
    ``n_bins`` (the numeric-along path was removed — see
    :func:`sclr.tl.traj_switch` for proper trajectory tests), so this
    helper no longer consults the payload params. For categorical
    ``along`` the value returned here is irrelevant —
    :func:`_bin_along` discards it and uses the unique-category count.
    """
    if bins is not None:
        if bins < 2:
            raise ValueError(
                f"pl.switch_plot: bins must be ≥ 2 (got {bins})."
            )
        return bins
    return 10


def _resolve_tx_list(
    ldata: LongData,
    gene: str,
    transcripts: Optional[Sequence[str]],
) -> list[str]:
    """Resolve transcript IDs for ``gene``, filtered to those in the modality."""
    catalog_tx = resolve_transcripts_for_gene(ldata, gene, transcripts)
    tx_ad = ldata.mod['transcript']
    return [t for t in catalog_tx if t in tx_ad.var_names]


def _bin_along(
    values: pd.Series,
    *,
    bins: int,
    bin_strategy: str,
) -> tuple[np.ndarray, np.ndarray, list[str], bool]:
    """Return ``(bin_idx, bin_centers, bin_labels, is_cat)``.

    For categorical ``values``, ``bin_centers`` are integer positions
    and ``bin_labels`` are the categorical level strings (in natural
    order).
    """
    if is_categorical(values):
        if isinstance(values.dtype, pd.CategoricalDtype):
            levels = ordered_categories(values)
        else:
            levels = sorted(pd.unique(values.dropna()).tolist())
        idx = np.full(len(values), -1, dtype=int)
        for i, lv in enumerate(levels):
            idx[(values == lv).to_numpy()] = i
        centers = np.arange(len(levels), dtype=float)
        return idx, centers, [str(lv) for lv in levels], True

    arr = values.to_numpy(dtype=float)
    idx, centers = bin_continuous(arr, n_bins=bins, strategy=bin_strategy)
    labels = [f"{c:.3g}" for c in centers]
    return idx, centers, labels, False


def _per_bin_means(
    *,
    tx_ad,
    tx_list: list[str],
    layer: str,
    bin_idx: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(M, valid_bins)`` where ``M[b, j]`` is the mean of the
    layer for transcript ``tx_list[j]`` across cells in bin ``b``.

    ``valid_bins[b]`` is True iff at least one cell lives in bin ``b``.
    Returned ``M`` retains NaN for any (bin, tx) where all cells were NaN.
    """
    L = tx_ad.layers[layer]
    L_dense = L.toarray() if sp.issparse(L) else np.asarray(L)
    L_dense = L_dense.astype(np.float64, copy=False)
    tx_idx = np.array(
        [tx_ad.var_names.get_loc(t) for t in tx_list], dtype=int,
    )
    sub = L_dense[:, tx_idx]

    M = np.full((n_bins, len(tx_list)), np.nan, dtype=np.float64)
    valid = np.zeros(n_bins, dtype=bool)
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        valid[b] = True
        with np.errstate(invalid="ignore"):
            M[b] = np.nanmean(sub[mask], axis=0)
    M = np.nan_to_num(M, nan=0.0)
    return M, valid


def _order_transcripts(
    *,
    ordering: OrderingT,
    tx_list: list[str],
    M: np.ndarray,
    dominant_tx_id: Optional[str],
    explicit: Optional[Sequence[str]],
) -> tuple[np.ndarray, list[str]]:
    """Return ``(order_indices, ordered_tx_list)``."""
    n = len(tx_list)
    if ordering == "explicit":
        if explicit is None:
            raise ValueError(
                "pl.switch_plot: ordering='explicit' requires a non-None "
                "transcripts= list."
            )
        order = []
        for t in explicit:
            if t in tx_list:
                order.append(tx_list.index(t))
        order_arr = np.array(order, dtype=int)
    elif ordering == "switch_endpoint":
        delta = M[-1] - M[0]
        order_arr = np.argsort(delta, kind="stable")
    elif ordering == "mean_proportion":
        order_arr = np.argsort(-M.mean(axis=0), kind="stable")
    elif ordering == "dominant_first":
        delta = M[-1] - M[0]
        base = np.argsort(delta, kind="stable")
        if dominant_tx_id is not None and dominant_tx_id in tx_list:
            dom_i = tx_list.index(dominant_tx_id)
            rest = [i for i in base if i != dom_i]
            order_arr = np.array(rest + [dom_i], dtype=int)
        else:
            order_arr = base
    else:
        raise ValueError(
            f"pl.switch_plot: unknown ordering {ordering!r}; expected one of "
            f"'switch_endpoint', 'dominant_first', 'mean_proportion', 'explicit'."
        )
    ordered_tx = [tx_list[i] for i in order_arr]
    return order_arr, ordered_tx


def _resolve_style(style: StyleT, is_cat: bool) -> Literal["area", "bar"]:
    """Pick a concrete style (``"area"``/``"bar"``); ``"auto"`` resolves by dtype."""
    if style == "auto":
        return "bar" if is_cat else "area"
    if style in ("area", "bar"):
        return style  # type: ignore[return-value]
    raise ValueError(
        f"pl.switch_plot: style must be 'auto', 'area', or 'bar'; got {style!r}."
    )


def _draw_area(
    *,
    ax: Axes,
    bin_centers: np.ndarray,
    M_ord: np.ndarray,
    ordered_tx: list[str],
    color_map: dict,
    fill_alpha: float,
    area_kwargs: Optional[Mapping],
) -> None:
    """Stackplot the (bins x transcripts) proportion matrix onto ``ax``."""
    kw: dict = {"alpha": fill_alpha}
    if area_kwargs:
        kw.update(area_kwargs)
    colors = [color_map[t] for t in ordered_tx]
    # stackplot takes per-series rows: (n_series, n_x).
    ax.stackplot(bin_centers, M_ord.T, colors=colors, **kw)
    ax.set_xlim(bin_centers[0], bin_centers[-1])


def _draw_bars(
    *,
    ax: Axes,
    bin_centers: np.ndarray,
    bin_labels: list[str],
    M_ord: np.ndarray,
    ordered_tx: list[str],
    color_map: dict,
    fill_alpha: float,
    bar_edge_color: str,
    bar_edge_width: float,
    bar_kwargs: Optional[Mapping],
    is_cat: bool,
) -> None:
    """Draw a stacked bar chart of per-bin transcript proportions on ``ax``."""
    kw: dict = {
        "edgecolor": bar_edge_color,
        "linewidth": bar_edge_width,
        "alpha": fill_alpha,
    }
    if bar_kwargs:
        kw.update(bar_kwargs)
    bottoms = np.zeros(M_ord.shape[0])
    width = (
        1.0 if is_cat
        else float(np.median(np.diff(bin_centers))) if len(bin_centers) > 1
        else 1.0
    )
    for j, tx_id in enumerate(ordered_tx):
        ax.bar(
            bin_centers, M_ord[:, j], bottom=bottoms,
            width=width, color=color_map[tx_id], **kw,
        )
        bottoms = bottoms + M_ord[:, j]
    if is_cat:
        ax.set_xticks(bin_centers)
        ax.set_xticklabels(bin_labels, rotation=45, ha="right")


def _draw_dominant_trace(
    *,
    ax: Axes,
    bin_centers: np.ndarray,
    M_ord: np.ndarray,
    ordered_tx: list[str],
    dominant_tx_id: str,
    dominant_trace_kwargs: Optional[Mapping],
    resolved_style: str,
    is_cat: bool,
) -> None:
    """Overlay the dominant transcript's mean per bin as a thick line.

    For ``area`` style the line is the per-bin mean of just that
    transcript (NOT the cumulative). For ``bar`` style we overlay at
    the bin centers with markers.
    """
    j = ordered_tx.index(dominant_tx_id)
    trace = M_ord[:, j]
    kw: dict = {"color": "black", "linewidth": 1.5, "marker": "o",
                "markersize": 4, "markerfacecolor": "white",
                "markeredgecolor": "black", "markeredgewidth": 1.0,
                "label": f"{dominant_tx_id} (mean)"}
    if dominant_trace_kwargs:
        kw.update(dominant_trace_kwargs)
    ax.plot(bin_centers, trace, **kw)


def _draw_legend(
    *,
    ax: Axes,
    ordered_tx: list[str],
    color_map: dict,
    dominant_tx_id: Optional[str],
    max_label_len: int,
    legend_kwargs: Optional[Mapping],
) -> None:
    """Build square-marker handles for ``ordered_tx`` and attach as legend."""
    handles = []
    # Reverse so the top of the stack appears first in the legend.
    for tx_id in reversed(ordered_tx):
        label = _truncate(tx_id, max_label_len)
        if dominant_tx_id is not None and tx_id == dominant_tx_id:
            label = "★ " + label
        handles.append(Line2D(
            [0], [0], marker="s", linestyle="none",
            markerfacecolor=color_map[tx_id], markeredgecolor="none",
            markersize=8, label=label,
        ))
    kw: dict = {
        "loc": "center left", "bbox_to_anchor": (1.0, 0.5),
        "frameon": False, "title": "transcript",
    }
    if legend_kwargs:
        kw.update(legend_kwargs)
    ax.legend(handles=handles, **kw)


def _gene_subframe(results: pd.DataFrame, gene: str) -> Optional[pd.DataFrame]:
    """Return all rows in ``results`` belonging to ``gene``.

    Accepts either a flat ``Index(name='gene_id')`` or a
    ``MultiIndex(gene_id, group_a, group_b)``. Returns ``None`` if the
    gene is absent.
    """
    if results.empty:
        return None
    if isinstance(results.index, pd.MultiIndex):
        if "gene_id" not in (results.index.names or []):
            return None
        levels = results.index.get_level_values("gene_id")
        if gene not in levels:
            return None
        sub = results.xs(gene, level="gene_id", drop_level=False)
        return sub if not sub.empty else None
    if gene not in results.index:
        return None
    sub = results.loc[[gene]]
    return sub


def _maybe_dominant_tx_id(results: pd.DataFrame, gene: str) -> Optional[str]:
    """Return ``gene``'s dominant transcript id (most-significant row), else None."""
    sub = _gene_subframe(results, gene)
    if sub is None or "dominant_tx_id" not in sub.columns:
        return None
    # Multi-contrast results may have several rows per gene; pick the most
    # significant by p_adj (or first row when p_adj absent).
    if "p_adj" in sub.columns and sub["p_adj"].notna().any():
        row = sub.sort_values("p_adj").iloc[0]
    else:
        row = sub.iloc[0]
    val = row.get("dominant_tx_id")
    return str(val) if val is not None and not pd.isna(val) else None


def _default_title(
    gene: str,
    results: pd.DataFrame,
    dominant_tx_id: Optional[str],
    *,
    annotate_significance: bool,
    significance_thresh: float,
) -> str:
    """Compose the default plot title from ``gene`` and switch results."""
    sub = _gene_subframe(results, gene)
    if sub is None:
        return f"{gene} (no switch result)"
    star = ""
    if annotate_significance and "p_adj" in sub.columns:
        p_min = sub["p_adj"].min(skipna=True)
        if pd.notna(p_min) and float(p_min) < significance_thresh:
            star = " *"
    if dominant_tx_id is not None:
        return f"{gene} (switch: {dominant_tx_id}){star}"
    return f"{gene}{star}"


def _truncate(s: str, max_len: int) -> str:
    """Truncate ``s`` to ``max_len`` characters, replacing the tail with ``…``."""
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"
