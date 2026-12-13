"""Plots for :func:`sclr.tl.differential_utr3_length`.

A volcano of the median 3' UTR length shifts and a per-gene length
distribution by group.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from lrdata import LongData
from matplotlib.axes import Axes

from sclr._resolvers import gene_modality, require_layer, resolve_obs_groups
from sclr.pl._utils import _finalize, prepare_ax, resolve_label_text
from sclr.pl._volcano import draw_volcano, pair_table

__all__ = ["utr3_distribution", "utr3_volcano"]


def utr3_volcano(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "differential_utr3",
    group_a: str | None = None,
    group_b: str | None = None,
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 50.0,
    label_top: int = 10,
    label_col: str | None = None,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (3.4, 3.2),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Volcano plot of differential 3' UTR length for one group pair.

    x is ``delta_utr3`` (median length of ``group_a`` minus ``group_b``,
    nt), y is ``-log10(p_adj)``.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['results']``.
    key
        ``key_added`` of the :func:`sclr.tl.differential_utr3_length` run.
    group_a, group_b
        Pair to plot; both ``None`` auto-selects when the table holds one pair.
    pvalue_thresh, effect_thresh
        Cutoffs for the five categories (``up`` / ``down`` / ``p_only`` /
        ``effect_only`` / ``NS``); ``effect_thresh`` applies to ``|effect|``.
    label_top
        Number of ``up`` / ``down`` points to label (ranked by
        ``|effect| * -log10(p)``); ``0`` disables.
    label_col
        ``mod['gene'].var`` column used as label text; ``None`` uses the id.
    legend
        Draw the category legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    sub, ga, gb = pair_table(
        ldata, key, modality="gene", group_a=group_a, group_b=group_b,
        pvalue_col="p_adj", effect_col="delta_utr3", producer="sclr.tl.differential_utr3_length",
    )
    labels = resolve_label_text(ldata, sub.index.get_level_values("gene_id"), label_col)
    ax = prepare_ax(ax, figsize=figsize)
    draw_volcano(
        ax, sub["delta_utr3"].to_numpy(), sub["p_adj"].to_numpy(), labels,
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
        label_top=label_top, legend=legend,
        xlabel=f"Δ median 3′ UTR length (nt) [{ga} − {gb}]",
        ylabel="−log10(p_adj)",
        title=title if title is not None else f"3′ UTR length: {ga} vs {gb}",
        **kwargs,
    )
    return _finalize(ax, show=show, save=save)


def utr3_distribution(
    ldata: LongData,
    gene_id: str,
    *,
    groupby: str | None = None,
    layer: str = "utr3_length",
    rug: bool = False,
    figsize: tuple[float, float] = (3.5, 2.5),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Per-group histogram (with KDE) of one gene's 3' UTR lengths.

    A dashed line marks each group's median.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].layers[layer]`` holds per-cell UTR
        lengths from :func:`sclr.pp.utr3_length_matrix`.
    gene_id
        Gene to plot.
    groupby
        ``mod['gene'].obs`` column splitting the cells; ``None`` pools them.
    layer
        Layer holding the per-(cell, gene) 3' UTR length.
    rug
        Add a per-cell rug along the x axis.
    figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :func:`seaborn.histplot`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    gene_ad = gene_modality(ldata)
    col = gene_ad.var_names.get_loc(gene_id)
    mat = require_layer(gene_ad, layer, modality="gene", producer="sclr.pp.utr3_length_matrix")
    values = np.asarray(mat[:, col], dtype=float).ravel()
    groups = (
        resolve_obs_groups(ldata, groupby, modality="gene").astype(str).to_numpy()
        if groupby is not None else np.full(values.shape, "all")
    )
    df = pd.DataFrame({"utr3_length": values, "group": groups}).dropna()

    ax = prepare_ax(ax, figsize=figsize)
    hist_kw = {"stat": "density", "kde": True, "element": "step", "common_norm": False}
    hist_kw.update(kwargs)
    sns.histplot(data=df, x="utr3_length", hue="group", ax=ax, **hist_kw)
    if rug:
        sns.rugplot(data=df, x="utr3_length", hue="group", ax=ax, legend=False)
    for med in df.groupby("group")["utr3_length"].median():
        ax.axvline(med, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("3′ UTR length (nt)")
    ax.set_ylabel("density")
    name = gene_ad.var["gene_name"].get(gene_id) if "gene_name" in gene_ad.var else None
    ax.set_title(gene_id if pd.isna(name) else str(name))
    if groupby is None and ax.get_legend() is not None:
        ax.get_legend().remove()
    return _finalize(ax, show=show, save=save)
