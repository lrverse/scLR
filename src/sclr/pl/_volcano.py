"""Shared volcano-plot internals for ``pl.dtu_volcano`` / ``pl.apa_volcano``.

A volcano panel has the same shape regardless of which upstream test
produced it: effect size on x, ``-log10(pvalue)`` on y, five categorical
colors, optional threshold lines, optional point labels. The differences
between :func:`sclr.tl.dtu` and :func:`sclr.tl.apa_test` (and any future
test producing a ``(feature_id, group_a, group_b)`` result table with
effect + p columns) live in the **fetch** + **select-pair** + **label
resolution** stage. This module owns only the drawing.

This module is private; consumers import from ``sclr.pl._volcano``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Optional, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from sclr._exceptions import ValidationError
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
        raise ValidationError(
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
        raise ValidationError(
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
    lkw: dict = {"loc": "best", "fontsize": 8, "frameon": False}
    if legend_kwargs:
        lkw.update(legend_kwargs)
    ax.legend(handles=list(reversed(handles)), **lkw)
