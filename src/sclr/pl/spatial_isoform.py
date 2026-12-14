"""Spatial isoform-usage plots: one panel per isoform, or one pie per spot."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge
from scipy.spatial import cKDTree

from sclr._resolvers import dense_subframe, require_layer
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import (
    _finalize,
    prepare_ax,
    resolve_transcripts_for_gene,
    truncate_labels,
)

__all__ = ["spatial_isoform", "spatial_isoform_pie"]


def _gene_transcripts(ldata: LongData, ad, gene: str, transcripts) -> list[str]:
    """Transcripts of ``gene`` that are columns of ``ad``."""
    tx_ids = [t for t in resolve_transcripts_for_gene(ldata, gene, transcripts) if t in ad.var_names]
    if not tx_ids:
        msg = f"gene {gene!r} has no transcripts in mod['transcript']."
        raise ValueError(msg)
    return tx_ids


def _resolve_spatial_coords(ldata: LongData, src, spatial_key: str) -> np.ndarray:
    for owner in (src, ldata, ldata.require("gene")):
        if spatial_key in owner.obsm:
            return np.asarray(owner.obsm[spatial_key], dtype=float)
    msg = f"spatial_key={spatial_key!r} not found in mod['transcript'].obsm, ldata.obsm or mod['gene'].obsm."
    raise KeyError(msg)


def _overlay_image(ax: Axes, spatial_uns, *, alpha: float = 0.5) -> None:
    """Draw the first ``hires`` / ``lowres`` tissue image of ``uns['spatial']`` scaled to fullres coords."""
    for block in (spatial_uns or {}).values():
        if not isinstance(block, dict):
            continue
        images = block.get("images", {})
        scalefactors = block.get("scalefactors", {})
        for res in ("hires", "lowres"):
            img = images.get(res)
            if img is not None:
                arr = np.asarray(img)
                scale = float(scalefactors.get(f"tissue_{res}_scalef", 1.0))
                extent = (0.0, arr.shape[1] / scale, arr.shape[0] / scale, 0.0) if scale > 0 else None
                ax.imshow(arr, alpha=alpha, extent=extent, zorder=0)
                return
    msg = "overlay_image=True but ldata.uns['spatial'] holds no 'hires' or 'lowres' image."
    raise ValueError(msg)


def spatial_isoform(
    ldata: LongData,
    gene: str,
    *,
    transcripts: Sequence[str] | None = None,
    normalize: Literal["counts", "psi"] = "counts",
    spatial_key: str = "spatial",
    ncols: int = 3,
    spot_size: float = 6.0,
    overlay_image: bool = False,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Figure | None:
    """One spatial panel per isoform of ``gene``, on a shared colour scale.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and spatial coordinates.
    gene
        Gene id whose transcripts are drawn.
    transcripts
        Explicit transcript list; ``None`` draws every transcript of ``gene``.
    normalize
        ``"counts"`` colours by raw count; ``"psi"`` colours by
        ``mod['transcript'].layers['proportion']`` from
        :func:`sclr.pp.normalize_proportion` (0 where the gene is undetected).
    spatial_key
        ``obsm`` key holding the coordinates (copied from ``gene`` if absent).
    ncols
        Panels per row.
    spot_size
        Marker size.
    overlay_image
        Draw the tissue image from ``ldata.uns['spatial']`` under each panel.
    show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :func:`scanpy.pl.embedding` (``cmap``, ``vmax``, ...).

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    import scanpy as sc

    src = ldata.require("transcript")
    tx_ids = _gene_transcripts(ldata, src, gene, transcripts)
    ad = src[:, tx_ids].copy()
    if spatial_key not in ad.obsm:
        ad.obsm[spatial_key] = _resolve_spatial_coords(ldata, src, spatial_key)
    if normalize == "psi":
        prop = require_layer(
            src, "proportion", modality="transcript", producer="sclr.pp.normalize_proportion",
        )
        ad.layers["psi"] = dense_subframe(src, prop, tx_ids).fillna(0.0).to_numpy()
        layer, vmax = "psi", 1.0
    elif normalize == "counts":
        counts = dense_subframe(ad, ad.X, tx_ids)
        layer, vmax = None, float(counts.to_numpy().max())
    else:
        msg = f"normalize={normalize!r}; expected 'counts' or 'psi'."
        raise ValueError(msg)
    kwargs.setdefault("vmin", 0.0)
    kwargs.setdefault("vmax", vmax)
    fig = sc.pl.embedding(
        ad, basis=spatial_key, color=tx_ids, layer=layer, ncols=ncols,
        size=spot_size, show=False, return_fig=True, **kwargs,
    )
    if overlay_image:
        for a in fig.axes:
            if a.get_label() != "<colorbar>":
                _overlay_image(a, ldata.uns.get("spatial"))
    fig.suptitle(gene)
    return _finalize(fig, show=show, save=save)


def spatial_isoform_pie(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    *,
    transcripts: Sequence[str] | None = None,
    top_n: int = 4,
    spatial_key: str = "spatial",
    pie_scale: float = 0.45,
    overlay_image: bool = False,
    figsize: tuple[float, float] = (3.6, 3.6),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Axes | None:
    """One pie per spot showing the within-gene proportion of each isoform.

    The ``top_n`` transcripts by total count get their own slice; the rest
    are pooled into ``_other``. Spots without counts for ``gene`` are drawn
    as grey dots.

    Parameters
    ----------
    ldata
        Container with ``mod['transcript'].layers['proportion']`` (from
        :func:`sclr.pp.normalize_proportion`) and spatial coordinates.
    gene
        Gene id whose transcripts are drawn.
    transcripts
        Explicit transcript list; ``None`` draws every transcript of ``gene``.
    top_n
        Number of transcripts kept as separate slices.
    spatial_key
        ``obsm`` key holding the coordinates (read from ``gene`` if absent).
    pie_scale
        Pie diameter relative to the median nearest-neighbour spot distance.
    overlay_image
        Draw the tissue image from ``ldata.uns['spatial']`` under the pies.
    figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    src = ldata.require("transcript")
    tx_ids = _gene_transcripts(ldata, src, gene, transcripts)
    coords = _resolve_spatial_coords(ldata, src, spatial_key)[:, :2]

    prop = require_layer(
        src, "proportion", modality="transcript", producer="sclr.pp.normalize_proportion",
    )
    df = dense_subframe(src, prop, tx_ids)
    order = df.sum(axis=0).sort_values(ascending=False).index
    if top_n < len(order):
        pooled = df[order[top_n:]].sum(axis=1)
        df = df[order[:top_n]].assign(_other=pooled)
    else:
        df = df[order]
    row_sum = df.sum(axis=1)
    props = df.loc[row_sum > 0]
    props = props.div(row_sum.loc[props.index], axis=0)
    labels = list(df.columns)
    colours = resolve_palette(labels, "scLR28")

    ax = prepare_ax(ax, figsize=figsize, frameon=False, title=gene)
    if overlay_image:
        _overlay_image(ax, ldata.uns.get("spatial"))
    ax.scatter(coords[:, 0], coords[:, 1], s=2.0, c="#d9d9d9", edgecolors="none",
               rasterized=True, zorder=0)

    nn = cKDTree(coords).query(coords, k=2)[0][:, 1] if len(coords) > 1 else np.array([2.0])
    radius = float(np.median(nn)) * pie_scale / 2.0
    xy = coords[src.obs_names.get_indexer(props.index)]
    ends = 360.0 * np.cumsum(props.to_numpy(), axis=1)
    starts = np.hstack([np.zeros((len(ends), 1)), ends[:, :-1]])
    for (x, y), row0, row1 in zip(xy, starts, ends, strict=False):
        for a0, a1, lab in zip(row0, row1, labels, strict=False):
            if a1 > a0:
                ax.add_patch(Wedge((x, y), radius, a0, a1, facecolor=colours[lab],
                                   edgecolor="white", linewidth=0.12))
    ax.set_aspect("equal")
    ax.set_xlim(coords[:, 0].min() - 2 * radius, coords[:, 0].max() + 2 * radius)
    ax.set_ylim(coords[:, 1].min() - 2 * radius, coords[:, 1].max() + 2 * radius)
    handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=colours[lab],
               markeredgecolor="black", label=short)
        for lab, short in zip(labels, truncate_labels(labels), strict=False)
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    return _finalize(ax, show=show, save=save)
