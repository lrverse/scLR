"""PSI (ψ) heatmap for splicing events.

Top-N highly-variable events of a given event type, plotted as either
a per-cell heatmap (rows = cells) or a per-group mean heatmap (rows =
group labels). Uses seaborn for NaN-aware rendering of under-covered
events.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from sclr._constants import EVENT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_ax, get_groupby_values


def psi_matrix(
    ldata: LongData,
    *,
    event_type: Optional[str] = "SE",
    group_by: Optional[str] = None,
    n_top: int = 50,
    cmap: str = "vlag",
    figsize: tuple[float, float] = (10, 6),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Heatmap of ψ for the top variable events.

    Parameters
    ----------
    event_type
        Filter ``var['event_type']`` to this type before ranking. ``None``
        keeps all event types. Default ``"SE"``.
    group_by
        ``None`` (default) — rows = cells, columns = top-N events.
        Otherwise — rows = unique values of ``ldata.gene.obs[group_by]``,
        each cell of the heatmap is the mean ψ for that group.
    n_top
        How many events to keep (ranked by per-event variance across
        cells, ignoring NaN). Default 50.
    cmap
        Diverging palette (default ``"vlag"`` from seaborn — red/blue with
        white midpoint, suited to PSI's [0, 1] range centered on 0.5).
    figsize
        Figure size when a new figure is created.

    Raises
    ------
    ModalityMissingError
        Event modality not present.
    ValidationError
        ``event_type`` does not match any rows;
        ``group_by`` is not a column of ``gene.obs``.
    """
    ldata.require(EVENT, _caller="pl.psi_matrix")
    ev = ldata.event

    psi = np.asarray(ev.X)  # cells × events, dense float32 with NaN
    var = ev.var

    if event_type is not None:
        if "event_type" not in var.columns:
            raise ValidationError(
                "pl.psi_matrix: event modality lacks var['event_type']."
            )
        keep = (var["event_type"] == event_type).to_numpy()
        if not keep.any():
            raise ValidationError(
                f"pl.psi_matrix: no events of type {event_type!r}."
            )
        psi = psi[:, keep]
        var = var.loc[keep]

    # Rank events by per-event variance (NaN-aware)
    with np.errstate(invalid="ignore"):
        variances = np.nanvar(psi, axis=0)
    variances = np.nan_to_num(variances, nan=-np.inf)
    n_top = min(n_top, psi.shape[1])
    if n_top == 0:
        raise ValidationError("pl.psi_matrix: no events to plot.")
    top_idx = np.argsort(variances)[::-1][:n_top]
    psi = psi[:, top_idx]
    var = var.iloc[top_idx]

    if group_by is not None:
        groups = get_groupby_values(ldata, group_by)
        group_labels = list(pd.unique(groups))
        matrix = np.full((len(group_labels), psi.shape[1]), np.nan, dtype=np.float64)
        for i, g in enumerate(group_labels):
            mask = (groups == g).to_numpy()
            if mask.any():
                with np.errstate(invalid="ignore"):
                    matrix[i] = np.nanmean(psi[mask], axis=0)
        df = pd.DataFrame(matrix, index=group_labels, columns=var.index)
    else:
        df = pd.DataFrame(psi, index=ev.obs_names, columns=var.index)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        df, ax=ax, cmap=cmap, vmin=0.0, vmax=1.0,
        cbar_kws={"label": "ψ"},
        xticklabels=True, yticklabels=True,
    )
    ax.set_xlabel("event_id")
    ax.set_ylabel(group_by if group_by else "cell")
    ax.set_title(
        f"top {n_top}"
        + (f" {event_type}" if event_type else "")
        + " events by variance"
        + (f", grouped by {group_by}" if group_by else "")
    )
    return _finalize_ax(ax, show=show, save=save)
