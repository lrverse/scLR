"""Volcano drawing shared by the volcano panels, and the category-coloured scatter under it.

The volcano is used by ``dtu_volcano`` / ``apa_volcano`` / ``utr3_volcano`` /
``isoform_diversity_volcano`` / ``differential_variability_volcano``; the
``ir_*`` panels reuse the scatter.

Fetching the result table is :func:`sclr._resolvers.read_uns_payload`'s job;
this module takes the table.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from sclr._resolvers import read_uns_payload
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import draw_threshold_lines, place_labels

# Drawing order: NS first (bottom), up/down last (top); the legend is reversed.
CATEGORY_ORDER: tuple[str, ...] = ("NS", "p_only", "effect_only", "down", "up")

_PRETTY = {
    "NS": "NS",
    "p_only": "p < α only",
    "effect_only": "|effect| only",
    "down": "down",
    "up": "up",
}


def select_pair(
    df: pd.DataFrame,
    group_a: str | None,
    group_b: str | None,
) -> tuple[pd.DataFrame, str, str]:
    """Slice a per-contrast result table down to one ``(group_a, group_b)``.

    Both ``None`` auto-selects when exactly one contrast is present.

    Returns
    -------
    ``(subset, group_a, group_b)`` with the two group levels dropped.
    """
    pair_levels = ("group_a", "group_b")
    if not all(lvl in df.index.names for lvl in pair_levels):
        msg = f"results index must have levels {pair_levels}; got {df.index.names}."
        raise ValueError(msg)
    extra = [n for n in df.index.names if n not in pair_levels]
    available = df.index.droplevel(extra).unique().tolist()

    if group_a is None and group_b is None:
        if len(available) != 1:
            msg = (
                f"multiple group pairs in results ({len(available)}); pass "
                f"group_a= and group_b=. Available pairs: {available[:6]}..."
            )
            raise ValueError(msg)
        ga, gb = available[0]
    elif group_a is None or group_b is None:
        msg = "pass BOTH group_a and group_b, or neither."
        raise ValueError(msg)
    else:
        ga, gb = group_a, group_b
        if (ga, gb) not in available:
            msg = f"pair ({ga!r}, {gb!r}) not in results. Available pairs: {available[:6]}..."
            raise ValueError(msg)
    return df.xs((ga, gb), level=pair_levels), ga, gb


def validate_columns(sub: pd.DataFrame, pvalue_col: str, effect_col: str) -> None:
    """Raise if ``sub`` lacks ``pvalue_col`` or ``effect_col``."""
    missing = [c for c in (pvalue_col, effect_col) if c not in sub.columns]
    if missing:
        msg = f"result columns missing: {missing!r}; available: {sorted(sub.columns)}."
        raise ValueError(msg)


def pair_table(
    ldata: LongData,
    key: str,
    *,
    modality: str,
    group_a: str | None,
    group_b: str | None,
    pvalue_col: str,
    effect_col: str,
    producer: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """One ``(group_a, group_b)`` slice of ``mod[modality].uns[key]['tables']['results']``."""
    _, df = read_uns_payload(ldata, key, modality=modality, producer=producer)
    if df.empty:
        msg = f"mod[{modality!r}].uns[{key!r}]['results'] is empty; nothing to plot."
        raise ValueError(msg)
    sub, ga, gb = select_pair(df, group_a, group_b)
    validate_columns(sub, pvalue_col, effect_col)
    return sub, ga, gb


def neg_log10(p: np.ndarray) -> np.ndarray:
    """``-log10(p)``; exact zeros take the smallest non-zero ``p``, NaN propagates."""
    p_safe = np.asarray(p, dtype=float)
    with np.errstate(invalid="ignore"):
        nz = p_safe > 0
    p_floor = p_safe[nz].min() if nz.any() else np.finfo(float).tiny
    return -np.log10(np.where(nz, p_safe, p_floor))


def categorize(
    eff: np.ndarray,
    p: np.ndarray,
    *,
    pvalue_thresh: float,
    effect_thresh: float,
) -> np.ndarray:
    """Per-row category (object array) from the 5-bucket scheme."""
    sig_p = p < pvalue_thresh
    big_eff = np.abs(eff) >= effect_thresh
    cats = np.full(eff.shape, "NS", dtype=object)
    cats[sig_p & ~big_eff] = "p_only"
    cats[~sig_p & big_eff] = "effect_only"
    cats[sig_p & big_eff & (eff > 0)] = "up"
    cats[sig_p & big_eff & (eff < 0)] = "down"
    return cats


def category_scatter(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    categories: np.ndarray,
    *,
    labels: Sequence[str],
    score: np.ndarray,
    label_top: int,
    legend: bool,
    extra_handles: Sequence[Line2D] = (),
    **kwargs,
) -> None:
    """Scatter ``(x, y)`` coloured by category, with top labels and a legend.

    The ``label_top`` ``up`` / ``down`` points with the highest ``score`` are
    labelled.

    ``kwargs`` go to :meth:`matplotlib.axes.Axes.scatter`; ``s`` and ``alpha``
    also size and shade the legend markers.
    """
    kw = {"s": 6.0, "alpha": 0.7, "edgecolor": "none", "linewidths": 0.0, **kwargs}
    colours = resolve_palette(CATEGORY_ORDER, "volcano5")
    handles = []
    for cat in CATEGORY_ORDER:
        mask = categories == cat
        label = f"{_PRETTY[cat]} (n={int(mask.sum())})"
        if mask.any():
            ax.scatter(x[mask], y[mask], color=colours[cat], label=label, **kw)
        handles.append(Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor=colours[cat],
            markeredgecolor="none", markersize=max(4.0, np.sqrt(kw["s"])),
            alpha=kw["alpha"], label=label,
        ))
    sig = np.isin(categories, ("up", "down"))
    n_label = int(min(label_top, sig.sum()))
    if n_label > 0:
        idx = np.argpartition(-np.where(sig, score, -np.inf), n_label - 1)[:n_label]
        place_labels(ax, x[idx], y[idx], [labels[i] for i in idx])
    if legend:
        ax.legend(handles=[*extra_handles, *handles][::-1], loc="best", fontsize=6.5, frameon=False)


def draw_volcano(  # noqa: PLR0913
    ax: Axes,
    eff: np.ndarray,
    p: np.ndarray,
    labels: Sequence[str],
    *,
    pvalue_thresh: float,
    effect_thresh: float,
    label_top: int,
    xlabel: str,
    ylabel: str,
    title: str,
    legend: bool = True,
    **kwargs,
) -> Axes:
    """Draw effect size against ``-log10(p)`` as a volcano.

    Categorised scatter, threshold lines at ``±effect_thresh`` /
    ``pvalue_thresh``, top labels and legend.
    """
    eff = np.asarray(eff, dtype=float)
    p = np.asarray(p, dtype=float)
    neglog_p = neg_log10(p)
    cats = categorize(eff, p, pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh)
    category_scatter(
        ax, eff, neglog_p, cats, labels=labels, score=np.abs(eff) * neglog_p,
        label_top=label_top, legend=legend, **kwargs,
    )
    draw_threshold_lines(
        ax, vlines=(-effect_thresh, effect_thresh), hlines=(-np.log10(pvalue_thresh),),
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax
