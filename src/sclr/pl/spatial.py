"""Spatial scatter of one feature or ``obs`` column over tissue coordinates."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from lrdata import LongData
from matplotlib.axes import Axes

from sclr.pl._utils import _finalize, dispatch_value_to_modality

__all__ = ["spatial"]


def spatial(  # noqa: PLR0913
    ldata: LongData,
    value: str,
    *,
    modality: str | None = None,
    layer: str | None = None,
    spatial_key: str = "spatial",
    title: str | None = None,
    legend: bool = True,
    colorbar_label: str | None = None,
    figsize: tuple[float, float] = (3.5, 3.5),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Spatial overlay of one ``value`` across cells.

    ``value`` is a feature id of any modality or a ``mod['gene'].obs``
    column; coordinates come from ``mod['gene'].obsm[spatial_key]`` and
    the panel is drawn by :func:`scanpy.pl.embedding`.

    Parameters
    ----------
    ldata
        Container with ``mod['gene'].obsm[spatial_key]`` of shape ``(n_cells, 2)``.
    value
        Feature id (gene / transcript / junction / event) or ``obs`` column.
    modality
        Only look ``value`` up in this modality.
    layer
        Layer to read a feature from; ``None`` reads ``.X``.
    spatial_key
        ``obsm`` key holding the coordinates.
    title
        Panel title; ``None`` uses ``value``.
    legend
        Draw the categorical legend.
    colorbar_label
        Label of the continuous colourbar.
    figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :func:`scanpy.pl.embedding` (``size``, ``cmap``,
        ``palette``, ``vmin`` / ``vmax`` / ``vcenter``, ``groups``,
        ``na_color``, ``legend_loc``, ``frameon``, ...).

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    import scanpy as sc

    mod_name, source = dispatch_value_to_modality(ldata, value, modality_override=modality)
    gene = ldata.require("gene")
    coords = gene.obsm[spatial_key] if spatial_key in gene.obsm else ldata.obsm[spatial_key]
    if source == "obs":
        ad = gene if spatial_key in gene.obsm else gene.copy()
        if spatial_key not in ad.obsm:
            ad.obsm[spatial_key] = coords
    else:
        ad = ldata.mod[mod_name][:, [value]].copy()
        ad.obsm[spatial_key] = coords
    if not legend:
        kwargs.setdefault("legend_loc", None)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax = sc.pl.embedding(
        ad, basis=spatial_key, color=value, layer=layer, ax=ax, show=False,
        title=value if title is None else title, **kwargs,
    )
    if colorbar_label is not None:
        cax = [a for a in ax.figure.axes if a.get_label() == "<colorbar>"][-1]
        cax.set_ylabel(colorbar_label)
    return _finalize(ax, show=show, save=save)
