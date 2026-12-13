"""Plots for :func:`sclr.tl.splicing_variability`.

The ρ landscape (histogram by class + class pie) and a feature × group ρ heatmap.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import read_uns_payload
from sclr.pl._utils import _finalize, clean_axis

__all__ = ["splicing_variability_landscape", "variability_heatmap"]


_CLASS_COLORS = {
    "overdispersed_global": "#d62728",
    "overdispersed_contextual": "#ff7f0e",
    "sampling_like": "#1f77b4",
    "untestable": "#7f7f7f",
}


def splicing_variability_landscape(
    ldata: LongData,
    *,
    key: str = "splicing_variability",
    figsize: tuple[float, float] = (6.8, 3.2),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Figure | Axes | None:
    """ρ landscape: stacked histogram of mean ρ per class, plus a class pie.

    Features without a converged fit have no ``rho_mean``; they are
    absent from the histogram but counted in the pie as ``untestable``.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['feature_classification']``.
    key
        ``key_added`` of the :func:`sclr.tl.splicing_variability` run.
    figsize, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    ax
        Draw only the histogram on this axes and return it.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        The two-panel figure, or the histogram :class:`~matplotlib.axes.Axes`
        when ``ax`` is given; ``None`` when ``show=True``.
    """
    _, cl = read_uns_payload(ldata, key, table="feature_classification", producer="sclr.tl.splicing_variability")
    classes = cl["classification"].astype(str)
    if ax is None:
        fig, (ax_hist, ax_pie) = plt.subplots(1, 2, figsize=figsize)
    else:
        ax_hist, ax_pie = ax, None

    finite = cl["rho_mean"].notna()
    present = [c for c in _CLASS_COLORS if (classes[finite] == c).any()]
    if present:
        ax_hist.hist(
            [cl.loc[finite & (classes == c), "rho_mean"] for c in present],
            bins=30, stacked=True, color=[_CLASS_COLORS[c] for c in present],
            label=present, edgecolor="black", linewidth=0.4,
        )
    ax_hist.set_xlabel("mean ρ across converged groups")
    ax_hist.set_ylabel("# features")
    ax_hist.set_title("over-dispersion (ρ) landscape")
    ax_hist.legend(loc="best")
    clean_axis(ax_hist)
    if ax_pie is None:
        return _finalize(ax_hist, show=show, save=save)

    counts = classes.value_counts()
    ordered = [c for c in _CLASS_COLORS if c in counts.index]
    ax_pie.pie(
        [int(counts[c]) for c in ordered], labels=ordered,
        colors=[_CLASS_COLORS[c] for c in ordered], autopct="%1.0f%%", startangle=90,
    )
    ax_pie.set_title("classification mix")
    fig.tight_layout()
    return _finalize(fig, show=show, save=save)


def variability_heatmap(
    ldata: LongData,
    *,
    key: str = "splicing_variability",
    top_n: int = 40,
    features: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Feature × group heatmap of ρ, rows ranked by ``rho_max``.

    Only converged fits are drawn, as in the classification; an asterisk
    marks a cell whose DM-LRT is significant after BH-FDR.

    Parameters
    ----------
    ldata
        Container; reads the ``feature_classification`` and
        ``per_feature_group`` tables of ``mod['gene'].uns[key]``.
    key
        ``key_added`` of the :func:`sclr.tl.splicing_variability` run.
    top_n
        Number of features shown, ranked by ``rho_max``.
    features
        Explicit rows in this order; overrides ``top_n``.
    groups
        Columns in this order; groups without a fit are left out.
        ``None`` keeps every fitted group, sorted.
    figsize, ax, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the table.
    kwargs
        Forwarded to :func:`seaborn.heatmap`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    payload, cl = read_uns_payload(ldata, key, table="feature_classification", producer="sclr.tl.splicing_variability")
    per = payload["tables"]["per_feature_group"]
    if features is None:
        rows = cl.sort_values("rho_max", ascending=False).head(top_n).index.tolist()
    else:
        rows = [str(f) for f in features]
        missing = [f for f in rows if f not in cl.index]
        if missing:
            msg = f"features not in the classification table: {missing[:5]}"
            raise ValueError(msg)
    sub = per[per["feature_id"].isin(rows) & per["converged"]]
    if sub.empty:
        msg = f"mod['gene'].uns[{key!r}]['per_feature_group'] has no rows for the selected features."
        raise ValueError(msg)
    mat = sub.pivot_table(index="feature_id", columns="group", values="rho", aggfunc="mean").reindex(rows)
    if groups is not None:
        mat = mat[[g for g in groups if g in mat.columns]]
    sig = (
        sub.pivot_table(index="feature_id", columns="group", values="significant", aggfunc="any")
        .reindex_like(mat).fillna(value=False).to_numpy(dtype=bool)
    )

    if ax is None:
        if figsize is None:
            figsize = (max(2.8, 0.32 * mat.shape[1] + 1.0), max(2.5, 0.20 * mat.shape[0] + 0.6))
        _, ax = plt.subplots(figsize=figsize)
    kw = {"cmap": "viridis", "cbar_kws": {"label": "ρ"}, "linewidths": 0.2, "linecolor": "white"}
    kw.update(kwargs)
    sns.heatmap(mat, ax=ax, **kw)
    # the asterisk glyph sits high in its em box; shift it down to centre it
    for i, j in zip(*np.nonzero(sig), strict=False):
        ax.text(j + 0.5, i + 0.65, "*", color="black", ha="center", va="center")
    ax.set_xlabel("group")
    ax.set_ylabel("feature")
    ax.set_title(f"ρ, top {len(rows)} features by ρ_max")
    return _finalize(ax, show=show, save=save)
