"""Plots consuming :func:`sclr.tl.splicing_variability` results.

- :func:`splicing_variability_landscape` — per-classification scatter +
  pie of the canonical 4-class label distribution.
- :func:`variability_heatmap` — gene × group ρ matrix for the top-K
  features (sorted by ``rho_max`` desc).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._utils import _finalize_ax, _finalize_fig, clean_axis


__all__ = ["splicing_variability_landscape", "variability_heatmap"]


_CLASS_COLORS = {
    "overdispersed_global": "#d62728",
    "overdispersed_contextual": "#ff7f0e",
    "sampling_like": "#1f77b4",
    "untestable": "#7f7f7f",
}


def _fetch_variability(ldata: LongData, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if key not in gene_modality(ldata).uns:
        raise ValueError(
            f"ldata.mod['gene'].uns has no key {key!r}; run sclr.tl.splicing_variability first."
        )
    payload = gene_modality(ldata).uns[key]
    return (
        payload["tables"]["feature_classification"].copy(),
        payload["tables"]["per_feature_group"].copy(),
    )


def splicing_variability_landscape(
    ldata: LongData,
    *,
    key: str = "splicing_variability",
    figsize: tuple[float, float] = (6.8, 3.2),
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Figure]:
    """Two-panel landscape: ρ_mean histogram + classification pie.

    The histogram overlays one translucent series per
    :func:`sclr.tl.splicing_variability` class and the pie counts them,
    so the two panels answer
    "how over-dispersed" and "how many of each kind" together. Features
    whose fit never converged carry no ``rho_mean`` and are excluded
    from the histogram while still appearing in the pie as
    ``untestable``.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].uns[key]`` holds a
        :func:`sclr.tl.splicing_variability` payload.
    key
        ``uns`` key written by :func:`sclr.tl.splicing_variability`.
    figsize, show, save
        Figure size for the pair of panels, whether to display, and an
        optional path to write to.

    Returns
    -------
    Figure or None
        Holding the histogram and the pie.
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    cl, _ = _fetch_variability(ldata, key)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    finite = cl.dropna(subset=["rho_mean"])
    for cls in _CLASS_COLORS:
        sub = finite[finite["classification"].astype(str) == cls]
        if sub.empty:
            continue
        ax1.hist(
            sub["rho_mean"], bins=30, alpha=0.6,
            color=_CLASS_COLORS[cls], label=cls,
        )
    ax1.set_xlabel("mean ρ across converged groups")
    ax1.set_ylabel("# features")
    ax1.set_title("over-dispersion (ρ) landscape")
    ax1.legend(loc="best")
    clean_axis(ax1)

    counts = cl["classification"].value_counts()
    ordered = [c for c in _CLASS_COLORS if c in counts.index]
    sizes = [int(counts[c]) for c in ordered]
    colors = [_CLASS_COLORS[c] for c in ordered]
    ax2.pie(
        sizes, labels=ordered, colors=colors,
        autopct="%1.0f%%", startangle=90,
        textprops={"fontsize": 6.5},
    )
    ax2.set_title("classification mix")

    fig.tight_layout()
    return _finalize_fig(fig, show=show, save=save)


def variability_heatmap(
    ldata: LongData,
    *,
    key: str = "splicing_variability",
    top_n: int = 40,
    figsize: Optional[tuple[float, float]] = None,
    cmap: str = "viridis",
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Top-N features × groups ρ heatmap (rows ranked by ρ_max desc).

    A black asterisk in the upper-left of each cell marks a significant
    DM-LRT (after BH-FDR).

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].uns[key]`` holds a
        :func:`sclr.tl.splicing_variability` payload.
    key
        ``uns`` key written by :func:`sclr.tl.splicing_variability`.
    top_n
        How many features to show, ranked by ``rho_max`` — the single
        most over-dispersed group — so a gene variable in one context
        only is not lost behind uniformly-moderate ones.
    figsize
        ``None`` scales to the feature and group counts.
    cmap
        Colormap for ρ.
    ax, show, save
        Standard overrides — ``ax=None`` creates a figure, ``save``
        writes it to that path.

    Returns
    -------
    Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    cl, per = _fetch_variability(ldata, key)
    top = cl.sort_values("rho_max", ascending=False).head(top_n).index.tolist()
    sub = per[per["feature_id"].isin(top)].copy()
    if sub.empty:
        raise ValueError(
            "variability_heatmap: empty per_feature_group table — "
            "did you run splicing_variability with valid groupby?"
        )
    mat = sub.pivot_table(
        index="feature_id", columns="group", values="rho", aggfunc="mean",
    ).reindex(index=top)
    sig = sub.pivot_table(
        index="feature_id", columns="group", values="significant", aggfunc="any",
    ).reindex_like(mat).fillna(False)

    if ax is None:
        if figsize is None:
            figsize = (
                max(2.8, 0.32 * mat.shape[1] + 1.0),
                max(2.5, 0.20 * mat.shape[0] + 0.6),
            )
        _, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        mat, cmap=cmap, ax=ax, cbar_kws={"label": "ρ"},
        linewidths=0.2, linecolor="white",
    )
    for i, gene in enumerate(mat.index):
        for j, group in enumerate(mat.columns):
            if bool(sig.iloc[i, j]):
                ax.text(j + 0.05, i + 0.3, "*", color="black", fontsize=6.5)
    ax.set_xlabel("group")
    ax.set_ylabel("feature")
    ax.set_title(f"ρ heatmap — top {len(top)} features by ρ_max")
    ax.figure.tight_layout()
    return _finalize_ax(ax, show=show, save=save)
