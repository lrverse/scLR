"""Plots for :func:`sclr.tl.isoform_diversity`.

A per-group violin of isoform entropy and a volcano of the per-(gene, pair)
entropy test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from lrdata import LongData
from matplotlib.axes import Axes

from sclr._resolvers import gene_modality, read_uns_payload, require_layer
from sclr.pl._utils import _finalize, prepare_ax
from sclr.pl._volcano import draw_volcano, select_pair

__all__ = ["isoform_diversity_violin", "isoform_diversity_volcano"]


def isoform_diversity_violin(
    ldata: LongData,
    *,
    groupby: str,
    gene: str | None = None,
    layer: str = "isoform_entropy",
    obs_col: str = "isoform_entropy_mean",
    figsize: tuple[float, float] = (3.5, 2.8),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Per-group violin of isoform-usage Shannon entropy.

    Parameters
    ----------
    ldata
        Container after :func:`sclr.tl.isoform_diversity`.
    groupby
        ``mod['gene'].obs`` column splitting the violins.
    gene
        Draw this gene's column of ``layers[layer]``; ``None`` draws the
        per-cell mean in ``obs[obs_col]``.
    layer, obs_col
        Entropy layer and per-cell summary column written by the tool.
    figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :func:`scanpy.pl.violin`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    import scanpy as sc

    gene_ad = gene_modality(ldata)
    if gene is None:
        key = obs_col
        ad = gene_ad
    else:
        if gene not in gene_ad.var_names:
            msg = f"gene={gene!r} not in mod['gene'].var_names."
            raise ValueError(msg)
        key = f"isoform_entropy:{gene}"
        ad = gene_ad[:, [gene]].copy()
        ent = require_layer(gene_ad, layer, modality="gene", producer="sclr.tl.isoform_diversity")
        ad.obs[key] = np.asarray(ent[:, gene_ad.var_names.get_loc(gene)]).ravel()
    ax = prepare_ax(ax, figsize=figsize)
    sc.pl.violin(ad, keys=key, groupby=groupby, ax=ax, show=False, **kwargs)
    ax.set_ylabel("isoform entropy (bits)")
    ax.set_title(f"isoform diversity — {gene if gene is not None else 'mean across genes'}")
    return _finalize(ax, show=show, save=save)


def isoform_diversity_volcano(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "isoform_diversity",
    group_a: str | None = None,
    group_b: str | None = None,
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 6,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (3.6, 3.2),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Volcano of the per-(gene, pair) differential-entropy test.

    x is ``delta_entropy`` (``group_b`` minus ``group_a``, bits), y is
    ``-log10(p_adj)``. Without ``group_a`` / ``group_b`` every tested pair
    is drawn on one panel.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['results']``
        from a :func:`sclr.tl.isoform_diversity` run with ``groupby=``.
    key
        ``key_added`` of the tool run.
    group_a, group_b
        Restrict to one pair.
    pvalue_thresh, effect_thresh
        Cutoffs on ``p_adj`` and ``|delta_entropy|`` for the categories.
    label_top
        Number of ``up`` / ``down`` points to label; ``0`` disables.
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
    _, df = read_uns_payload(ldata, key, producer="sclr.tl.isoform_diversity")
    if df.empty:
        msg = f"mod['gene'].uns[{key!r}] holds no tested pairs; run tl.isoform_diversity with groupby=."
        raise ValueError(msg)
    if group_a is not None or group_b is not None:
        df, ga, gb = select_pair(df, group_a, group_b)
        xlabel = f"Δ entropy ({gb} − {ga}, bits)"
    else:
        xlabel = "Δ entropy (group_b − group_a, bits)"
    ax = prepare_ax(ax, figsize=figsize)
    draw_volcano(
        ax, df["delta_entropy"].to_numpy(), df["p_adj"].to_numpy(),
        df.index.get_level_values("gene_id").astype(str).tolist(),
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
        label_top=label_top, legend=legend, xlabel=xlabel,
        ylabel="−log10(p_adj)",
        title=title if title is not None else "differential isoform diversity",
        **kwargs,
    )
    return _finalize(ax, show=show, save=save)
