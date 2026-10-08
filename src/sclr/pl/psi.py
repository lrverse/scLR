"""ψ heatmap of the most variable splicing events of ``mod['event']``.

Drawn per cell or as per-group means.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

from sclr._resolvers import dense_subframe, gene_modality
from sclr.pl._utils import _finalize, ordered_categories

_PSI_CMAP = LinearSegmentedColormap.from_list(
    "sclr_psi", ["#1F577B", "#F7F7F2", "#C85A42"], N=256,
)
_PSI_CMAP.set_bad("#eeeeee")


def _event_labels(var: pd.DataFrame) -> list[str]:
    """``TYPE:chrom:alt_start-alt_end`` per event."""
    cols = var[["event_type", "chrom", "alt_start", "alt_end"]].astype(str)
    return (cols["event_type"] + ":" + cols["chrom"] + ":" + cols["alt_start"]
            + "-" + cols["alt_end"]).tolist()


def psi_matrix(
    ldata: LongData,
    *,
    event_type: str | None = "SE",
    groupby: str | None = None,
    n_top: int = 50,
    min_cells: int = 10,
    orientation: Literal["events_by_groups", "groups_by_events"] = "events_by_groups",
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Heatmap of ψ for the ``n_top`` most variable events.

    Parameters
    ----------
    ldata
        Container with an ``event`` modality from :func:`sclr.pp.compute_psi`.
    event_type
        Keep only events of this ``var['event_type']``; ``None`` keeps all.
    groupby
        ``mod['gene'].obs`` column; when given, cells are averaged per group.
    n_top
        Number of events kept, ranked by ψ variance across cells.
    min_cells
        Events with a finite ψ in fewer cells are dropped before ranking.
    orientation
        Grouped layout: ``"events_by_groups"`` puts events on the y-axis,
        ``"groups_by_events"`` on the x-axis.
    figsize, ax, show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :func:`seaborn.heatmap`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    ev = ldata.require("event")
    if n_top < 1:
        msg = f"n_top must be >= 1, got {n_top}."
        raise ValueError(msg)
    var = ev.var
    if event_type is not None:
        var = var[var["event_type"] == event_type]
        if var.empty:
            msg = f"no events of type {event_type!r} in mod['event']."
            raise ValueError(msg)
    psi = dense_subframe(ev, ev.X, var.index)
    psi = psi.loc[:, np.isfinite(psi.to_numpy()).sum(axis=0) >= max(int(min_cells), 1)]
    if psi.shape[1] == 0:
        msg = f"no event has a finite ψ in >= {min_cells} cells."
        raise ValueError(msg)
    top = psi.var(axis=0, ddof=0).nlargest(min(n_top, psi.shape[1])).index
    psi = psi[top]
    labels = _event_labels(var.loc[top])

    if groupby is not None:
        groups = gene_modality(ldata).obs[groupby]
        cats = pd.Categorical(groups.astype(str).to_numpy(),
                              categories=[str(c) for c in ordered_categories(groups)])
        df = psi.groupby(cats, observed=True).mean()
        df.columns = labels
        if orientation == "events_by_groups":
            df = df.T
            xlabel, ylabel = groupby, "event"
        elif orientation == "groups_by_events":
            xlabel, ylabel = "event", groupby
        else:
            msg = f"orientation={orientation!r}; expected 'events_by_groups' or 'groups_by_events'."
            raise ValueError(msg)
    else:
        df = psi.set_axis(labels, axis=1)
        xlabel, ylabel = "event", "cell"

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (
            min(max(3.2, 1.0 + 0.3 * df.shape[1]), 9.0),
            min(max(2.6, 0.9 + 0.15 * df.shape[0]), 9.0),
        ))
    kw = {"cmap": _PSI_CMAP, "vmin": 0.0, "vmax": 1.0,
              "cbar_kws": {"label": "ψ", "ticks": [0.0, 0.5, 1.0], "shrink": 0.5},
              "xticklabels": df.shape[1] <= 60, "yticklabels": df.shape[0] <= 60}
    kw.update(kwargs)
    sns.heatmap(df, ax=ax, **kw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"top {len(top)} {event_type or ''} events by ψ variance".replace("  ", " "))
    return _finalize(ax, show=show, save=save)
