"""Velocity plots: :mod:`scvelo.pl` on one modality of a :class:`LongData`.

Run :func:`sclr.tl.gene_velocity` / :func:`sclr.tl.isoform_velocity` first.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._scvelo import require_scvelo
from sclr.pl._utils import _finalize

__all__ = ["velocity_phase", "velocity_stream"]

_KINDS = {
    "stream": "velocity_embedding_stream",
    "grid": "velocity_embedding_grid",
    "arrow": "velocity_embedding",
}


def velocity_stream(
    ldata: LongData,
    *,
    level: Literal["gene", "transcript"] = "transcript",
    basis: str = "X_umap",
    kind: Literal["stream", "grid", "arrow"] = "stream",
    color: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (3.3, 3.3),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Velocity streamlines, gridded arrows or per-cell arrows on an embedding.

    Parameters
    ----------
    ldata
        Container whose ``mod[level]`` carries a velocity graph.
    level
        Modality to draw: ``"gene"`` or ``"transcript"``.
    basis
        ``obsm`` key of the 2-D embedding.
    kind
        ``"stream"``, ``"grid"`` or ``"arrow"`` — the three scvelo
        embedding plotters.
    color
        ``obs`` column colouring the cells.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to the scvelo plotter (``density``, ``smooth``,
        ``arrow_size``, ``legend_loc``, ``palette``, ...).

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    scv = require_scvelo()
    if kind not in _KINDS:
        msg = f"kind={kind!r}; expected one of {sorted(_KINDS)}."
        raise ValueError(msg)
    ad = ldata.require(level)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    getattr(scv.pl, _KINDS[kind])(
        ad, basis=basis, color=color, title=title, ax=ax, show=False, **kwargs,
    )
    return _finalize(ax, show=show, save=save)


def velocity_phase(
    ldata: LongData,
    feature_id: str | Iterable[str],
    *,
    level: Literal["gene", "transcript"] = "transcript",
    color: str | None = None,
    ncols: int = 2,
    figsize: tuple[float, float] | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Figure | None:
    """Phase portrait (unspliced vs spliced per cell) for one or more features.

    Parameters
    ----------
    ldata
        Container whose ``mod[level]`` carries velocity fits.
    feature_id
        One feature id or an iterable of them (one panel each).
    level
        Modality to draw: ``"gene"`` or ``"transcript"``.
    color
        ``obs`` column colouring the cells.
    ncols
        Panels per row.
    figsize, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :func:`scvelo.pl.velocity`.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    scv = require_scvelo()
    ad = ldata.require(level)
    features = [feature_id] if isinstance(feature_id, str) else list(feature_id)
    missing = [f for f in features if f not in ad.var_names]
    if missing:
        msg = f"feature(s) not in mod[{level!r}].var_names: {missing!r}."
        raise ValueError(msg)
    scv.pl.velocity(
        ad, var_names=features, color=color, ncols=ncols, figsize=figsize,
        show=False, **kwargs,
    )
    return _finalize(plt.gcf(), show=show, save=save)
