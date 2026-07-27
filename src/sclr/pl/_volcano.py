"""Shared volcano-plot internals for ``pl.dtu_volcano`` / ``pl.apa_volcano``.

A volcano panel has the same shape regardless of which upstream test
produced it: effect size on x, ``-log10(pvalue)`` on y, five categorical
colors, optional threshold lines, optional point labels. The differences
between :func:`sclr.tl.dtu` and :func:`sclr.tl.apa_test` (and any future
test producing a ``(feature_id, group_a, group_b)`` result table with
effect + p columns) live in the **fetch** stage, which is
:func:`sclr._resolvers.read_uns_payload`. This module owns the drawing
plus the two steps that operate on the fetched table itself —
:func:`select_pair` and :func:`validate_columns`.

This module is private; consumers import from ``sclr.pl._volcano``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import draw_threshold_lines

# Drawing order = list order, so NS is drawn first (bottom) and
# "up"/"down" last (on top). The legend reverses this so the
# meaningful categories appear first.
DEFAULT_CATEGORY_ORDER: tuple[str, ...] = (
    "NS",
    "p_only",
    "effect_only",
    "down",
    "up",
)

LabelBy = Literal["combined", "p", "effect"]


def select_pair(
    df: pd.DataFrame,
    group_a: Optional[str],
    group_b: Optional[str],
    *,
    caller: str,
) -> tuple[pd.DataFrame, str, str]:
    """Slice a per-pair result table down to one ``(group_a, group_b)``.

    ``tl`` writes one row per feature *per contrast*, so a result table
    holding several contrasts cannot be plotted as a single panel. The
    pair is taken from the index levels ``group_a`` / ``group_b``; any
    further level (``gene_id``, ``event_id``, …) is ignored when
    enumerating the available pairs.

    Passing neither group auto-selects when exactly one contrast is
    present, which is the common case and keeps the call short. Passing
    only one of the two is rejected rather than guessed at.

    Parameters
    ----------
    df
        Result table indexed by at least ``group_a`` and ``group_b``.
    group_a, group_b
        The contrast to plot, or both ``None`` to auto-select.
    caller
        Public function name to prefix errors with.

    Returns
    -------
    ``(subset, group_a, group_b)`` — the subset has the two group levels
    dropped.
    """
    pair_levels = ("group_a", "group_b")
    if not all(lvl in df.index.names for lvl in pair_levels):
        raise ValueError(
            f"{caller}: results index must have levels {pair_levels}; "
            f"got {df.index.names}."
        )
    extra = [n for n in df.index.names if n not in pair_levels]
    available = df.index.droplevel(extra).unique().tolist()

    if group_a is None and group_b is None:
        if len(available) != 1:
            raise ValueError(
                f"{caller}: multiple group pairs in results "
                f"({len(available)}); pass group_a= and group_b= to "
                f"disambiguate. Available pairs: {available[:6]}..."
            )
        ga, gb = available[0]
    elif group_a is None or group_b is None:
        raise ValueError(
            f"{caller}: pass BOTH group_a and group_b, or neither "
            "(in which case the pair is auto-detected when unique)."
        )
    else:
        ga, gb = group_a, group_b
        if (ga, gb) not in available:
            raise ValueError(
                f"{caller}: pair ({ga!r}, {gb!r}) not in results. "
                f"Available pairs: {available[:6]}..."
            )

    return df.xs((ga, gb), level=pair_levels), ga, gb


def validate_columns(
    sub: pd.DataFrame, pvalue_col: str, effect_col: str, *, caller: str
) -> None:
    """Raise if the per-pair sub-table lacks ``pvalue_col`` or ``effect_col``."""
    missing = [c for c in (pvalue_col, effect_col) if c not in sub.columns]
    if missing:
        raise ValueError(
            f"{caller}: result columns missing: {missing!r}; "
            f"available: {sorted(sub.columns)}."
        )


def neg_log10_safe(p: np.ndarray) -> np.ndarray:
    """``-log10(p)`` with safe handling of zeros / NaNs.

    Exact zeros are mapped to the smallest non-zero ``p`` value among the
    input so they remain finite and plot at the top of the panel. NaN
    inputs propagate (the caller is expected to mask them out).
    """
    p_safe = np.asarray(p, dtype=float).copy()
    with np.errstate(invalid="ignore"):
        nz = p_safe > 0
    if not nz.any():
        p_floor = np.finfo(float).tiny
    else:
        p_floor = p_safe[nz].min()
    p_safe = np.where(p_safe > 0, p_safe, p_floor)
    return -np.log10(p_safe)


def categorize(
    eff: np.ndarray,
    p: np.ndarray,
    *,
    pvalue_thresh: float,
    effect_thresh: float,
) -> np.ndarray:
    """Return per-row category labels (object array) from the 5-bucket scheme."""
    abs_eff = np.abs(eff)
    sig_p = p < pvalue_thresh
    big_eff = abs_eff >= effect_thresh
    cats = np.full(eff.shape, "NS", dtype=object)
    cats[sig_p & ~big_eff] = "p_only"
    cats[~sig_p & big_eff] = "effect_only"
    cats[sig_p & big_eff & (eff > 0)] = "up"
    cats[sig_p & big_eff & (eff < 0)] = "down"
    return cats


def validate_category_order(
    category_order: Sequence[str], *, caller: str,
) -> None:
    """Raise unless ``category_order`` is a permutation of the canonical 5."""
    seen = set(category_order)
    expected = set(DEFAULT_CATEGORY_ORDER)
    if seen != expected:
        raise ValueError(
            f"{caller}: category_order must be a permutation of "
            f"{sorted(expected)}; got {sorted(seen)}."
        )


def category_label(cat: str, *, n: int) -> str:
    """Pretty-printed legend label for ``cat`` decorated with point count ``n``."""
    pretty = {
        "NS":          "NS",
        "p_only":      "p < α only",
        "effect_only": "|effect| only",
        "down":        "down",
        "up":          "up",
    }[cat]
    return f"{pretty} (n={n})"


def legend_proxy(
    cat: str, color: str,
    point_size: float, point_alpha: float,
    *,
    n: int,
) -> Line2D:
    """Off-axes ``Line2D`` proxy artist used to populate the volcano legend.

    The legend draws one entry per category — including categories whose
    scatter is empty — so the entry must come from a proxy rather than
    relying on the scatter call's auto-discovered label.
    """
    return Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor=color, markeredgecolor="none",
        markersize=max(4.0, np.sqrt(point_size)),
        alpha=point_alpha, label=category_label(cat, n=n),
    )


def draw_scatter_by_category(
    *,
    ax: Axes,
    eff: np.ndarray,
    neglog_p: np.ndarray,
    categories: np.ndarray,
    palette: PaletteSpec,
    category_order: Sequence[str],
    point_size: float,
    point_alpha: float,
    point_edge_color: str,
    point_edge_width: float,
    scatter_kwargs: Optional[Mapping],
) -> tuple[list[Line2D], dict[str, str]]:
    """Scatter the points category-by-category; return ``(handles, color_map)``.

    ``handles`` carries one entry per category in ``category_order`` —
    including categories with zero points — so the legend is stable across
    pair switches that change which categories are populated.
    """
    color_map = resolve_palette(category_order, palette)
    base: dict = {
        "s": point_size,
        "alpha": point_alpha,
        "edgecolor": point_edge_color,
        "linewidths": point_edge_width,
    }
    if scatter_kwargs:
        base.update(scatter_kwargs)
    handles: list[Line2D] = []
    for cat in category_order:
        mask = categories == cat
        n_cat = int(mask.sum())
        if mask.any():
            ax.scatter(
                eff[mask], neglog_p[mask],
                color=color_map[cat],
                label=category_label(cat, n=n_cat),
                **base,
            )
        handles.append(
            legend_proxy(cat, color_map[cat], point_size, point_alpha, n=n_cat)
        )
    return handles, color_map


def select_top_for_labels(
    *,
    eff: np.ndarray,
    p: np.ndarray,
    neglog_p: np.ndarray,
    categories: np.ndarray,
    label_top: int,
    label_by: LabelBy,
    caller: str,
) -> np.ndarray:
    """Indices of points to annotate.

    Only points categorized as ``up`` or ``down`` are eligible. Among
    them, the top ``label_top`` by the requested ranking score are
    returned. Returns an empty array when ``label_top <= 0`` or no
    eligible points exist.
    """
    if label_top <= 0:
        return np.empty(0, dtype=int)
    sig_mask = np.isin(categories, ("up", "down"))
    if not sig_mask.any():
        return np.empty(0, dtype=int)

    if label_by == "combined":
        score = np.abs(eff) * neglog_p
    elif label_by == "p":
        score = -np.log10(np.where(p > 0, p, np.finfo(float).tiny))
    elif label_by == "effect":
        score = np.abs(eff)
    else:
        raise ValueError(
            f"{caller}: label_by must be 'combined', 'p', or 'effect'; "
            f"got {label_by!r}."
        )
    score = np.where(sig_mask, score, -np.inf)
    n_to_label = int(min(label_top, int(sig_mask.sum())))
    if n_to_label <= 0:
        return np.empty(0, dtype=int)
    return np.argpartition(-score, n_to_label - 1)[:n_to_label]


def draw_threshold_overlay(
    *,
    ax: Axes,
    pvalue_thresh: float,
    effect_thresh: float,
    threshold_line_kwargs: Optional[Mapping],
) -> None:
    """Draw ``±effect_thresh`` vertical and ``-log10(pvalue_thresh)`` horizontal."""
    draw_threshold_lines(
        ax,
        vlines=(-effect_thresh, effect_thresh),
        hlines=(-np.log10(pvalue_thresh),),
        line_kwargs=threshold_line_kwargs,
    )


def attach_volcano_legend(
    *,
    ax: Axes,
    handles: list[Line2D],
    legend_kwargs: Optional[Mapping],
) -> None:
    """Attach the standard volcano legend (reversed order, frameless)."""
    lkw: dict = {"loc": "best", "fontsize": 6.5, "frameon": False}
    if legend_kwargs:
        lkw.update(legend_kwargs)
    ax.legend(handles=list(reversed(handles)), **lkw)
