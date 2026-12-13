"""Per-group × per-transcript composition plots of one gene.

Heatmap, dotplot, stacked bar and violin, all over
``mod['transcript'].layers[layer]``.

Cells that never detected the gene (stored as ``0.0`` by
:func:`sclr.pp.normalize_proportion`) are dropped before averaging, so a
composition panel sums to 1 rather than to the detection rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import dense_subframe, gene_modality, require_layer
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import (
    _finalize,
    ordered_categories,
    resolve_transcripts_for_gene,
)

__all__ = [
    "isoform_dotplot",
    "isoform_heatmap",
    "isoform_stacked_bar",
    "isoform_violin",
]

UndetectedT = Literal["auto", "nan", "zero"]

def _decode_undetected(sub: np.ndarray, mode: UndetectedT) -> np.ndarray:
    """Boolean mask of the cells to keep: ``False`` where the gene is undetected."""
    keep = np.ones(sub.shape[0], dtype=bool)
    if mode == "zero":
        return keep
    row = np.nansum(sub, axis=1)
    undetected = row == 0
    if not undetected.any():
        return keep
    if mode == "auto" and not np.allclose(row[~undetected], 1.0, atol=1e-6):
        return keep
    return ~undetected


def _gene_view(
    ldata: LongData,
    gene: str,
    groupby: str,
    layer: str,
    transcripts: Sequence[str] | None,
    undetected: UndetectedT,
) -> AnnData:
    """Build the detected cells × requested transcripts view of ``gene``, ``.X`` = ``layer``.

    Detection is judged over every transcript of the gene in the modality,
    not only the requested subset.
    """
    tx_ad = ldata.require("transcript")
    all_tx = [t for t in resolve_transcripts_for_gene(ldata, gene, None) if t in tx_ad.var_names]
    tx_ids = [t for t in resolve_transcripts_for_gene(ldata, gene, transcripts)
              if t in tx_ad.var_names]
    if not tx_ids:
        msg = f"gene {gene!r}: none of its transcripts are in mod['transcript']."
        raise ValueError(msg)
    full = dense_subframe(tx_ad, require_layer(tx_ad, layer, modality="transcript", producer="sclr.pp.normalize_proportion"), all_tx)
    keep = _decode_undetected(full.to_numpy(), undetected)
    groups = gene_modality(ldata).obs[groupby]
    obs = pd.DataFrame({groupby: pd.Categorical(
        groups.astype(str).to_numpy()[keep],
        categories=[str(c) for c in ordered_categories(groups)],
    )}, index=tx_ad.obs_names[keep])
    return AnnData(X=full.loc[keep, tx_ids].to_numpy(), obs=obs, var=pd.DataFrame(index=tx_ids))


def _main_ax(axes_dict: dict, ax: Axes | None, *, show: bool, save) -> Axes | None:
    return _finalize(ax if ax is not None else axes_dict["mainplot_ax"], show=show, save=save)


def isoform_heatmap(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Sequence[str] | None = None,
    undetected: UndetectedT = "auto",
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Draw a groups × transcripts heatmap of ``mean(layer)``.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and a catalog.
    gene
        ``gene_id`` whose transcripts are drawn.
    groupby
        ``mod['gene'].obs`` column defining the groups.
    layer
        Transcript-modality layer supplying the values; ``"proportion"`` is
        written by :func:`sclr.pp.normalize_proportion`.
    transcripts
        Transcript subset and order; ``None`` draws every transcript of
        ``gene`` present in the modality.
    undetected
        ``"auto"`` drops cells that never detected the gene when ``layer`` is
        a composition (their block is all ``0.0``); ``"nan"`` always drops
        them; ``"zero"`` keeps the stored zeros.
    ax, show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :func:`scanpy.pl.matrixplot`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    ad = _gene_view(ldata, gene, groupby, layer, transcripts, undetected)
    kwargs.setdefault("cmap", "viridis")
    kwargs.setdefault("colorbar_title", f"mean({layer})")
    kwargs.setdefault("title", gene)
    axes = sc.pl.matrixplot(ad, list(ad.var_names), groupby, ax=ax, show=False, **kwargs)
    return _main_ax(axes, ax, show=show, save=save)


def isoform_dotplot(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Sequence[str] | None = None,
    undetected: UndetectedT = "auto",
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Draw a groups × transcripts dotplot of detection fraction and ``mean(layer)``.

    Dot size is the fraction of cells with ``layer > 0``, colour is ``mean(layer)``.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and a catalog.
    gene
        ``gene_id`` whose transcripts are drawn.
    groupby
        ``mod['gene'].obs`` column defining the groups.
    layer
        Transcript-modality layer supplying the values; ``"proportion"`` is
        written by :func:`sclr.pp.normalize_proportion`.
    transcripts
        Transcript subset and order; ``None`` draws every transcript of
        ``gene`` present in the modality.
    undetected
        ``"auto"`` drops cells that never detected the gene when ``layer`` is
        a composition (their block is all ``0.0``); ``"nan"`` always drops
        them; ``"zero"`` keeps the stored zeros.
    ax, show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :func:`scanpy.pl.dotplot`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    ad = _gene_view(ldata, gene, groupby, layer, transcripts, undetected)
    kwargs.setdefault("cmap", "viridis")
    kwargs.setdefault("colorbar_title", f"mean({layer})")
    kwargs.setdefault("title", gene)
    axes = sc.pl.dotplot(ad, list(ad.var_names), groupby, expression_cutoff=0.0,
                         ax=ax, show=False, **kwargs)
    return _main_ax(axes, ax, show=show, save=save)


def isoform_stacked_bar(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Sequence[str] | None = None,
    undetected: UndetectedT = "auto",
    palette: str | None = "scLR28",
    legend: bool = True,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """One stacked bar per group; segment height = ``mean(layer)`` per transcript.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and a catalog.
    gene
        ``gene_id`` whose transcripts are drawn.
    groupby
        ``mod['gene'].obs`` column defining the groups.
    layer
        Transcript-modality layer supplying the values; ``"proportion"`` is
        written by :func:`sclr.pp.normalize_proportion`.
    transcripts
        Transcript subset and order; ``None`` draws every transcript of
        ``gene`` present in the modality.
    undetected
        ``"auto"`` drops cells that never detected the gene when ``layer`` is
        a composition (their block is all ``0.0``); ``"nan"`` always drops
        them; ``"zero"`` keeps the stored zeros.
    palette, legend
        Transcript colours and whether to draw their legend.
    figsize, ax, show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.bar`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    ad = _gene_view(ldata, gene, groupby, layer, transcripts, undetected)
    M = pd.DataFrame(ad.X, index=ad.obs_names, columns=ad.var_names).groupby(
        ad.obs[groupby], observed=True).mean()
    heights = M.fillna(0.0).to_numpy()
    bottoms = np.cumsum(heights, axis=1) - heights
    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (max(3.5, 0.45 * len(M) + 1.2), 3.0))
    colours = resolve_palette(list(M.columns), palette)
    x = np.arange(len(M))
    for j, tx_id in enumerate(M.columns):
        ax.bar(x, heights[:, j], bottom=bottoms[:, j], color=colours[tx_id],
               edgecolor="white", linewidth=0.3, label=tx_id, **kwargs)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in M.index], rotation=45, ha="right")
    ax.set_xlabel(groupby)
    ax.set_ylabel(f"mean({layer})")
    ax.set_title(gene)
    if legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    return _finalize(ax, show=show, save=save)


def isoform_violin(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Sequence[str] | None = None,
    undetected: UndetectedT = "auto",
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> tuple[Figure, list[Axes]] | None:
    """One panel per transcript, one violin per group of per-cell ``layer``.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and a catalog.
    gene
        ``gene_id`` whose transcripts are drawn.
    groupby
        ``mod['gene'].obs`` column defining the groups.
    layer
        Transcript-modality layer supplying the values; ``"proportion"`` is
        written by :func:`sclr.pp.normalize_proportion`.
    transcripts
        Transcript subset and order; ``None`` draws every transcript of
        ``gene`` present in the modality.
    undetected
        ``"auto"`` drops cells that never detected the gene when ``layer`` is
        a composition (their block is all ``0.0``); ``"nan"`` always drops
        them; ``"zero"`` keeps the stored zeros.
    show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :func:`scanpy.pl.violin`.

    Returns
    -------
    tuple of (:class:`~matplotlib.figure.Figure`, list of :class:`~matplotlib.axes.Axes`) or None
        ``None`` when ``show=True``.
    """
    ad = _gene_view(ldata, gene, groupby, layer, transcripts, undetected)
    kwargs.setdefault("rotation", 45)
    axes = sc.pl.violin(ad, list(ad.var_names), groupby=groupby, show=False, **kwargs)
    axes = [axes] if isinstance(axes, Axes) else list(axes)
    fig = axes[0].figure
    fig.suptitle(gene)
    return _finalize(fig, show=show, save=save, ret=(fig, axes))

