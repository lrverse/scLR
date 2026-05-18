"""Volcano plot for differential transcript usage results.

Consumes ``ldata.tx.uns[key]['results']`` written by :func:`sclr.tl.dtu`.
The result table is multi-indexed by ``(gene_id, group_a, group_b)``;
this function plots **one pair** at a time. When the table contains
exactly one pair, ``group_a`` / ``group_b`` are auto-detected.

Design notes
------------
- Every aesthetic is a kwarg with a documented default. No hardcoded
  thresholds, colors, or sizes.
- Categories form a 5-bucket partition (NS, p_only, effect_only, down,
  up). Palette and category order are independently configurable so
  users can reproduce house styles.
- Label placement is delegated to :func:`sclr.pl._utils.place_labels`
  which lazily imports :mod:`adjustText` if available.
- Optional ``label_col`` looks up human-readable names from
  ``ldata.gene.var`` (typically ``"gene_name"``) so labels show
  *MYC* instead of *ENSG00000136997*.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    draw_threshold_lines,
    place_labels,
    prepare_ax,
)

# Canonical category order. Drawing order = list order, so NS is drawn
# first (bottom) and "up"/"down" last (on top). The legend reverses
# this so the meaningful categories appear first.
DEFAULT_CATEGORY_ORDER: tuple[str, ...] = (
    "NS",
    "p_only",
    "effect_only",
    "down",
    "up",
)


def dtu_volcano(
    ldata: LongData,
    *,
    key: str = "dtu",
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    pvalue_col: str = "p_adj",
    effect_col: str = "effect_size",
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 10,
    label_by: Literal["combined", "p", "effect"] = "combined",
    label_col: Optional[str] = None,
    label_kwargs: Optional[Mapping] = None,
    arrow_kwargs: Optional[Mapping] = None,
    use_adjusttext: Optional[bool] = None,
    palette: PaletteSpec = "volcano5",
    category_order: Sequence[str] = DEFAULT_CATEGORY_ORDER,
    point_size: float = 12.0,
    point_alpha: float = 0.7,
    point_edge_color: str = "none",
    point_edge_width: float = 0.0,
    scatter_kwargs: Optional[Mapping] = None,
    threshold_lines: bool = True,
    threshold_line_kwargs: Optional[Mapping] = None,
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (6, 5),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Volcano plot of DTU results for one ``(group_a, group_b)`` pair.

    Parameters
    ----------
    ldata
        Container; reads ``ldata.tx.uns[key]['results']``.
    key
        Key under ``ldata.tx.uns`` (default ``"dtu"``; matches the
        ``key_added`` default of :func:`sclr.tl.dtu`).
    group_a, group_b
        The pairwise comparison to plot. If both are ``None`` and the
        result table contains exactly one pair, that pair is used.
        Otherwise both must be supplied.
    pvalue_col, effect_col
        Result-table columns used for the y- and x-axis. Defaults
        match :func:`sclr.tl.dtu`'s output (``"p_adj"`` and
        ``"effect_size"``).
    pvalue_thresh, effect_thresh
        Cutoffs used for categorization (``up`` / ``down`` /
        ``effect_only`` / ``p_only`` / ``NS``). ``effect_thresh`` is
        evaluated as ``|effect|``.
    label_top
        Number of points to annotate with text labels (0 disables).
    label_by
        Ranking metric for label selection:
        - ``"combined"`` → ``|effect| * -log10(p)`` (the EnhancedVolcano
          convention; balances effect-size and significance).
        - ``"p"`` → smallest p first.
        - ``"effect"`` → largest ``|effect|`` first.
        Labels are drawn only for points that pass BOTH thresholds.
    label_col
        Column in ``ldata.gene.var`` used as the label text. ``None``
        (default) labels with the raw gene_id. Typical use:
        ``label_col="gene_name"``.
    label_kwargs, arrow_kwargs, use_adjusttext
        Forwarded to :func:`sclr.pl._utils.place_labels`.
    palette
        Anything :func:`sclr.pl._palettes.resolve_palette` accepts.
        Default ``"volcano5"`` is a 5-color colorblind-conscious set.
    category_order
        Order of the 5 categories. Determines z-order (later = on top)
        and legend order (legend reverses; see ``legend_kwargs`` to
        override). Must be a permutation of
        :data:`DEFAULT_CATEGORY_ORDER`.
    point_size, point_alpha, point_edge_color, point_edge_width,
    scatter_kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.
        ``scatter_kwargs`` overrides individual kwargs and gives full
        access to ``marker``, ``linewidths``, etc.
    threshold_lines, threshold_line_kwargs
        Draw dashed cutoff lines at ``±effect_thresh`` (vertical) and
        ``-log10(pvalue_thresh)`` (horizontal). ``threshold_line_kwargs``
        forwarded to :func:`sclr.pl._utils.draw_threshold_lines`.
    legend, legend_kwargs
        Show/customize the category legend.
    xlabel, ylabel, title
        Auto-derived sensibly when ``None``; override freely.
    xlim, ylim
        Hard axis bounds; ``None`` defers to matplotlib autoscale.
    figsize, ax, show, save
        Standard scanpy-style finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValidationError
        DTU results missing, columns missing, group pair ambiguous /
        not found, ``category_order`` invalid.
    """
    df = _fetch_results(ldata, key)
    sub, ga, gb = _select_pair(df, group_a, group_b)
    _validate_columns(sub, pvalue_col, effect_col)
    _validate_category_order(category_order)

    eff = sub[effect_col].to_numpy(dtype=float)
    p = sub[pvalue_col].to_numpy(dtype=float)
    neglog_p = _neg_log10(p)
    categories = _categorize(eff, p, pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh)
    color_map = resolve_palette(category_order, palette)

    ax = prepare_ax(
        ax,
        figsize=figsize,
        frameon=True,
        title=title if title is not None else f"DTU: {ga} vs {gb}",
        xlabel=xlabel if xlabel is not None else f"{effect_col} ({gb} − {ga})",
        ylabel=ylabel if ylabel is not None else f"−log10({pvalue_col})",
    )

    scatter_base: dict = {
        "s": point_size,
        "alpha": point_alpha,
        "edgecolor": point_edge_color,
        "linewidths": point_edge_width,
    }
    if scatter_kwargs:
        scatter_base.update(scatter_kwargs)

    handles: list[Line2D] = []
    for cat in category_order:
        mask = categories == cat
        n_cat = int(mask.sum())
        if mask.any():
            ax.scatter(
                eff[mask], neglog_p[mask],
                color=color_map[cat],
                label=_category_label(cat, n=n_cat),
                **scatter_base,
            )
        # Always emit a legend handle (with count, including 0) so
        # legends are stable across pairs that differ in which
        # categories happen to be populated.
        handles.append(
            _legend_proxy(cat, color_map[cat], point_size, point_alpha, n=n_cat)
        )

    if threshold_lines:
        draw_threshold_lines(
            ax,
            vlines=(-effect_thresh, effect_thresh),
            hlines=(-np.log10(pvalue_thresh),),
            line_kwargs=threshold_line_kwargs,
        )

    if label_top > 0:
        _draw_labels(
            ax=ax,
            ldata=ldata,
            gene_ids=sub.index.get_level_values("gene_id").to_numpy()
                     if "gene_id" in sub.index.names
                     else sub["gene_id"].to_numpy(),
            eff=eff,
            neglog_p=neglog_p,
            p=p,
            categories=categories,
            pvalue_thresh=pvalue_thresh,
            effect_thresh=effect_thresh,
            label_top=label_top,
            label_by=label_by,
            label_col=label_col,
            text_kwargs=label_kwargs,
            arrow_kwargs=arrow_kwargs,
            use_adjusttext=use_adjusttext,
        )

    if legend:
        lkw: dict = {"loc": "best", "fontsize": 8, "frameon": False}
        if legend_kwargs:
            lkw.update(legend_kwargs)
        ax.legend(handles=list(reversed(handles)), **lkw)

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _fetch_results(ldata: LongData, key: str) -> pd.DataFrame:
    ldata.require(TRANSCRIPT, _caller="pl.dtu_volcano")
    tx_ad = ldata.tx
    if key not in tx_ad.uns:
        raise ValidationError(
            f"pl.dtu_volcano: ldata.tx.uns has no key {key!r}; available: "
            f"{sorted(tx_ad.uns)}. Run sclr.tl.dtu(...) first."
        )
    payload = tx_ad.uns[key]
    if not isinstance(payload, Mapping) or "results" not in payload:
        raise ValidationError(
            f"pl.dtu_volcano: ldata.tx.uns[{key!r}] does not contain a "
            f"'results' DataFrame (got {type(payload).__name__})."
        )
    df = payload["results"]
    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"pl.dtu_volcano: ldata.tx.uns[{key!r}]['results'] must be a "
            f"DataFrame, got {type(df).__name__}."
        )
    if df.empty:
        raise ValidationError(
            f"pl.dtu_volcano: ldata.tx.uns[{key!r}]['results'] is empty — "
            f"nothing to plot. tl.dtu may have rejected every gene "
            f"(check min_gene_total / min_isoforms_per_gene)."
        )
    return df


def _select_pair(
    df: pd.DataFrame,
    group_a: Optional[str],
    group_b: Optional[str],
) -> tuple[pd.DataFrame, str, str]:
    """Return ``(subset, group_a, group_b)`` for the requested pair."""
    pair_levels = ("group_a", "group_b")
    if not all(lvl in df.index.names for lvl in pair_levels):
        raise ValidationError(
            f"pl.dtu_volcano: results index must have levels {pair_levels}; "
            f"got {df.index.names}."
        )
    available_pairs = (
        df.index.droplevel("gene_id").unique().tolist()
        if "gene_id" in df.index.names
        else df.index.unique().tolist()
    )

    if group_a is None and group_b is None:
        if len(available_pairs) == 1:
            ga, gb = available_pairs[0]
        else:
            raise ValidationError(
                f"pl.dtu_volcano: multiple group pairs in results "
                f"({len(available_pairs)}); pass group_a= and group_b= "
                f"to disambiguate. Available pairs: {available_pairs[:6]}..."
            )
    elif group_a is None or group_b is None:
        raise ValidationError(
            "pl.dtu_volcano: pass BOTH group_a and group_b, or neither "
            "(in which case the pair is auto-detected when unique)."
        )
    else:
        ga, gb = group_a, group_b
        if (ga, gb) not in available_pairs:
            raise ValidationError(
                f"pl.dtu_volcano: pair ({ga!r}, {gb!r}) not in results. "
                f"Available pairs: {available_pairs[:6]}..."
            )

    sub = df.xs((ga, gb), level=("group_a", "group_b"))
    return sub, ga, gb


def _validate_columns(sub: pd.DataFrame, pvalue_col: str, effect_col: str) -> None:
    missing = [c for c in (pvalue_col, effect_col) if c not in sub.columns]
    if missing:
        raise ValidationError(
            f"pl.dtu_volcano: result columns missing: {missing!r}; "
            f"available: {sorted(sub.columns)}."
        )


def _validate_category_order(category_order: Sequence[str]) -> None:
    seen = set(category_order)
    expected = set(DEFAULT_CATEGORY_ORDER)
    if seen != expected:
        raise ValidationError(
            f"pl.dtu_volcano: category_order must be a permutation of "
            f"{sorted(expected)}; got {sorted(seen)}."
        )


def _neg_log10(p: np.ndarray) -> np.ndarray:
    """``-log10(p)`` with safe handling of zeros / NaNs.

    Exact zeros are mapped to the smallest non-zero p value among the
    input (so they remain finite and plot at the top of the panel).
    NaN inputs propagate to NaN, which matplotlib skips.
    """
    p_safe = np.asarray(p, dtype=float).copy()
    with np.errstate(invalid="ignore"):
        nz = p_safe > 0
    if not nz.any():
        # Defensively avoid log10(0) for every value.
        p_floor = np.finfo(float).tiny
    else:
        p_floor = p_safe[nz].min()
    p_safe = np.where(p_safe > 0, p_safe, p_floor)
    return -np.log10(p_safe)


def _categorize(
    eff: np.ndarray,
    p: np.ndarray,
    *,
    pvalue_thresh: float,
    effect_thresh: float,
) -> np.ndarray:
    """Return per-row category labels (string array)."""
    abs_eff = np.abs(eff)
    sig_p = p < pvalue_thresh
    big_eff = abs_eff >= effect_thresh

    cats = np.full(eff.shape, "NS", dtype=object)
    cats[sig_p & ~big_eff] = "p_only"
    cats[~sig_p & big_eff] = "effect_only"
    cats[sig_p & big_eff & (eff > 0)] = "up"
    cats[sig_p & big_eff & (eff < 0)] = "down"
    return cats


def _category_label(cat: str, *, n: int) -> str:
    pretty = {
        "NS":          "NS",
        "p_only":      "p < α only",
        "effect_only": "|Δπ| only",
        "down":        "down",
        "up":          "up",
    }[cat]
    return f"{pretty} (n={n})"


def _legend_proxy(
    cat: str,
    color: str,
    point_size: float,
    point_alpha: float,
    *,
    n: Optional[int] = None,
) -> Line2D:
    """Build a proxy artist for the legend (size-normalized marker)."""
    label = _category_label(cat, n=n) if n is not None else cat
    return Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor=color, markeredgecolor="none",
        markersize=max(4.0, np.sqrt(point_size)),
        alpha=point_alpha, label=label,
    )


def _draw_labels(
    *,
    ax: Axes,
    ldata: LongData,
    gene_ids: np.ndarray,
    eff: np.ndarray,
    neglog_p: np.ndarray,
    p: np.ndarray,
    categories: np.ndarray,
    pvalue_thresh: float,
    effect_thresh: float,
    label_top: int,
    label_by: str,
    label_col: Optional[str],
    text_kwargs: Optional[Mapping],
    arrow_kwargs: Optional[Mapping],
    use_adjusttext: Optional[bool],
) -> None:
    # Only label points passing both thresholds (i.e., up + down).
    sig_mask = np.isin(categories, ("up", "down"))
    if not sig_mask.any():
        return

    if label_by == "combined":
        # |effect| * -log10(p); both already in plot units.
        score = np.abs(eff) * neglog_p
    elif label_by == "p":
        score = -np.log10(np.where(p > 0, p, np.finfo(float).tiny))
    elif label_by == "effect":
        score = np.abs(eff)
    else:
        raise ValidationError(
            f"label_by must be 'combined', 'p', or 'effect'; got {label_by!r}."
        )
    score = np.where(sig_mask, score, -np.inf)

    n_to_label = min(label_top, int(sig_mask.sum()))
    if n_to_label <= 0:
        return
    order = np.argpartition(-score, n_to_label - 1)[:n_to_label]
    labels = _resolve_label_text(ldata, gene_ids[order], label_col)
    place_labels(
        ax,
        eff[order], neglog_p[order], labels,
        text_kwargs=text_kwargs,
        arrow_kwargs=arrow_kwargs,
        use_adjusttext=use_adjusttext,
    )


def _resolve_label_text(
    ldata: LongData,
    gene_ids: np.ndarray,
    label_col: Optional[str],
) -> list[str]:
    if label_col is None:
        return [str(g) for g in gene_ids]
    var = ldata.gene.var
    if label_col not in var.columns:
        raise ValidationError(
            f"pl.dtu_volcano: label_col={label_col!r} not in ldata.gene.var "
            f"columns; available: {list(var.columns)[:8]}..."
        )
    series = var[label_col]
    out: list[str] = []
    for gid in gene_ids:
        gid_s = str(gid)
        if gid_s in series.index and pd.notna(series.loc[gid_s]):
            out.append(str(series.loc[gid_s]))
        else:
            out.append(gid_s)  # fall back to the gene ID itself
    return out
