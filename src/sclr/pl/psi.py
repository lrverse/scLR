"""PSI (ψ) heatmap for splicing events.

Top-N highly-variable events of a given event type, plotted as either
a per-cell heatmap or a per-group mean heatmap. Grouped plots choose
an event-by-group layout when that keeps the long event labels off the
x-axis. Uses seaborn for NaN-aware rendering of under-covered events.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, LinearSegmentedColormap
import scipy.sparse as sp

from lrdata import LongData
from sclr.pl._utils import _finalize_ax, get_groupby_values, ordered_categories


_PSI_CMAP = LinearSegmentedColormap.from_list(
    "sclr_psi",
    ["#1F577B", "#F7F7F2", "#C85A42"],
    N=256,
)


def _as_dense_float(x) -> np.ndarray:
    if sp.issparse(x):
        arr = x.toarray()
    else:
        arr = np.asarray(x)
    return np.asarray(arr, dtype=np.float64)


def _nanvar_axis0(x: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x)
    n = finite.sum(axis=0)
    sums = np.where(finite, x, 0.0).sum(axis=0)
    means = np.divide(
        sums,
        n,
        out=np.full(x.shape[1], np.nan, dtype=np.float64),
        where=n > 0,
    )
    centered = np.where(finite, x - means, 0.0)
    ss = np.square(centered).sum(axis=0)
    return np.divide(
        ss,
        n,
        out=np.full(x.shape[1], -np.inf, dtype=np.float64),
        where=n > 0,
    )


def _nanmean_axis0(x: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x)
    n = finite.sum(axis=0)
    sums = np.where(finite, x, 0.0).sum(axis=0)
    return np.divide(
        sums,
        n,
        out=np.full(x.shape[1], np.nan, dtype=np.float64),
        where=n > 0,
    )


def _resolve_heatmap_cmap(cmap: Union[str, Colormap], na_color: str) -> Colormap:
    if isinstance(cmap, Colormap):
        resolved = cmap.copy()
    elif cmap == "sclr_psi":
        resolved = _PSI_CMAP.copy()
    elif isinstance(cmap, str) and cmap in mpl.colormaps:
        resolved = mpl.colormaps[cmap].copy()
    elif isinstance(cmap, str):
        try:
            resolved = sns.color_palette(cmap, as_cmap=True)
        except ValueError as exc:
            raise ValueError(
                f"pl.psi_matrix: unknown colormap {cmap!r}. Use a matplotlib "
                "colormap name, a seaborn continuous palette name, 'sclr_psi', "
                "or pass a matplotlib Colormap."
            ) from exc
        if not isinstance(resolved, Colormap):
            raise ValueError(
                f"pl.psi_matrix: seaborn palette {cmap!r} is not continuous; "
                "use a continuous colormap for PSI."
            )
        resolved = resolved.copy()
    else:
        raise ValueError(
            f"pl.psi_matrix: cmap must be a str or matplotlib Colormap, got "
            f"{type(cmap).__name__!r}."
        )
    resolved.set_bad(na_color)
    return resolved


def _shorten_label(label: str, max_len: int) -> str:
    text = str(label)
    if max_len < 8 or len(text) <= max_len:
        return text
    parts = text.split(";")
    if len(parts) >= 2:
        candidate = f"{parts[0]};...;{parts[-1]}"
        if len(candidate) <= max_len:
            return candidate
    left = max(2, (max_len - 3) // 2)
    right = max(2, max_len - 3 - left)
    return f"{text[:left]}...{text[-right:]}"


def _event_labels(
    var: pd.DataFrame,
    *,
    mode: Literal["short", "full", "none"],
    max_len: int,
) -> list[str] | bool:
    if mode == "none":
        return False
    labels = [str(v) for v in var.index]
    if mode == "full":
        return labels
    if mode == "short":
        return [_shorten_label(v, max_len) for v in labels]
    raise ValueError(
        f"pl.psi_matrix: event_labels={mode!r}; expected 'short', 'full', or 'none'."
    )


def _auto_figsize(
    n_rows: int,
    n_cols: int,
    *,
    row_kind: str,
    col_kind: str,
) -> tuple[float, float]:
    row_unit = 0.24 if row_kind == "event" else 0.055
    col_unit = 0.42 if col_kind == "event" else 0.75
    width = min(max(3.2, 1.0 + col_unit * n_cols), 9.0)
    height = min(max(2.6, 0.9 + row_unit * n_rows), 9.0)
    return (width, height)


def psi_matrix(
    ldata: LongData,
    *,
    event_type: Optional[str] = "SE",
    group_by: Optional[str] = None,
    n_top: int = 50,
    cmap: Union[str, Colormap] = "sclr_psi",
    orientation: Literal[
        "auto",
        "cells_by_events",
        "groups_by_events",
        "events_by_groups",
    ] = "auto",
    event_labels: Literal["short", "full", "none"] = "short",
    max_event_label_len: int = 26,
    na_color: str = "#eeeeee",
    figsize: Optional[tuple[float, float]] = None,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Heatmap of ψ for the top variable events.

    Parameters
    ----------
    ldata
        Container with an ``event`` modality from
        :func:`sclr.pp.compute_psi`; ψ is read from its ``.X``.
    event_type
        Filter ``var['event_type']`` to this type before ranking. ``None``
        keeps all event types. Default ``"SE"``.
    group_by
        ``None`` (default) — rows = cells, columns = top-N events.
        Otherwise — plot per-group mean ψ. By default, the grouped view
        chooses the orientation with fewer columns, so long event IDs land
        on the y-axis when there are many more events than groups.
    n_top
        How many events to keep (ranked by per-event variance across
        cells, ignoring NaN). Default 50.
    cmap
        Continuous colormap. Default ``"sclr_psi"`` is a blue-white-rust
        PSI palette centered visually around 0.5.
    orientation
        ``"auto"`` chooses a readable default; ``"cells_by_events"`` is
        valid only when ``group_by=None``; grouped plots accept
        ``"groups_by_events"`` or ``"events_by_groups"``.
    event_labels
        ``"short"`` truncates long SUPPA-style event IDs in the middle,
        ``"full"`` keeps them, and ``"none"`` hides event tick labels.
    max_event_label_len
        Width the ``"short"`` truncation targets; ignored otherwise.
    na_color
        Background color for under-covered / NaN PSI cells.
    figsize
        Figure size when a new figure is created. ``None`` derives size
        from the plotted matrix dimensions.
    ax, show, save
        Standard overrides — ``ax=None`` creates a figure, ``save``
        writes it to that path.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.

    Raises
    ------
    ValueError
        Event modality not present.
    ValueError
        ``event_type`` does not match any rows;
        ``group_by`` is not a column of ``gene.obs``.
    """
    if "event" not in ldata.mod:

        raise ValueError("pl.psi_matrix" + f" requires modality {'event'!r}.")
    ev = ldata.mod["event"]

    if n_top < 1:
        raise ValueError(f"pl.psi_matrix: n_top must be >= 1, got {n_top}.")

    # cells × events, NaN-tolerant.
    psi = _as_dense_float(ev.X)
    var = ev.var

    if event_type is not None:
        if "event_type" not in var.columns:
            raise ValueError(
                "pl.psi_matrix: event modality lacks var['event_type']."
            )
        keep = (var["event_type"] == event_type).to_numpy()
        if not keep.any():
            raise ValueError(
                f"pl.psi_matrix: no events of type {event_type!r}."
            )
        psi = psi[:, keep]
        var = var.loc[keep]

    variances = _nanvar_axis0(psi)
    if not np.isfinite(variances).any():
        raise ValueError(
            "pl.psi_matrix: selected events have no finite PSI values to plot."
        )
    n_top = min(n_top, psi.shape[1])
    if n_top < 1:
        raise ValueError("pl.psi_matrix: no events to plot.")
    top_idx = np.argsort(variances)[::-1][:n_top]
    psi = psi[:, top_idx]
    var = var.iloc[top_idx]

    row_kind = "cell"
    col_kind = "event"
    if group_by is not None:
        groups = get_groupby_values(ldata, group_by)
        group_values = ordered_categories(groups)
        if not group_values:
            raise ValueError(
                f"pl.psi_matrix: group_by={group_by!r} has no non-missing groups."
            )
        group_labels = [str(g) for g in group_values]
        matrix = np.full((len(group_labels), psi.shape[1]), np.nan, dtype=np.float64)
        for i, g in enumerate(group_values):
            mask = (groups == g).to_numpy()
            if mask.any():
                matrix[i] = _nanmean_axis0(psi[mask])

        if orientation == "auto":
            plot_orientation = (
                "events_by_groups"
                if psi.shape[1] > len(group_labels)
                else "groups_by_events"
            )
        elif orientation in {"groups_by_events", "events_by_groups"}:
            plot_orientation = orientation
        else:
            raise ValueError(
                "pl.psi_matrix: grouped plots require orientation='auto', "
                "'groups_by_events', or 'events_by_groups'."
            )

        labels = _event_labels(var, mode=event_labels, max_len=max_event_label_len)
        if plot_orientation == "events_by_groups":
            event_index = labels if labels is not False else [str(v) for v in var.index]
            df = pd.DataFrame(matrix.T, index=event_index, columns=group_labels)
            row_kind, col_kind = "event", "group"
            xlabel, ylabel = group_by, "event"
            xticklabels = True
            yticklabels = labels is not False
        else:
            event_columns = labels if labels is not False else [str(v) for v in var.index]
            df = pd.DataFrame(matrix, index=group_labels, columns=event_columns)
            row_kind, col_kind = "group", "event"
            xlabel, ylabel = "event", group_by
            xticklabels = labels is not False and psi.shape[1] <= 35
            yticklabels = True
    else:
        if orientation not in {"auto", "cells_by_events"}:
            raise ValueError(
                "pl.psi_matrix: per-cell plots require orientation='auto' "
                "or 'cells_by_events'."
            )
        labels = _event_labels(var, mode=event_labels, max_len=max_event_label_len)
        event_columns = labels if labels is not False else [str(v) for v in var.index]
        df = pd.DataFrame(psi, index=ev.obs_names, columns=event_columns)
        xlabel, ylabel = "event", "cell"
        xticklabels = labels is not False and psi.shape[1] <= 60
        yticklabels = psi.shape[0] <= 60

    if ax is None:
        if figsize is None:
            figsize = _auto_figsize(
                df.shape[0],
                df.shape[1],
                row_kind=row_kind,
                col_kind=col_kind,
            )
        _, ax = plt.subplots(figsize=figsize)
    elif figsize is not None:
        ax.figure.set_size_inches(figsize)

    resolved_cmap = _resolve_heatmap_cmap(cmap, na_color)
    ax.set_facecolor(na_color)
    linewidths = 0.18 if df.size <= 600 else 0.0
    sns.heatmap(
        df,
        ax=ax,
        cmap=resolved_cmap,
        vmin=0.0,
        vmax=1.0,
        mask=df.isna(),
        cbar_kws={"label": "PSI (ψ)", "ticks": [0.0, 0.5, 1.0], "shrink": 0.5},
        xticklabels=xticklabels,
        yticklabels=yticklabels,
        linewidths=linewidths,
        linecolor="#ffffff",
    )
    x_label_lengths = [len(str(c)) for c in df.columns]
    rotate_x = (
        col_kind == "event"
        or df.shape[1] > 8
        or (max(x_label_lengths) if x_label_lengths else 0) > 8
    )
    for label in ax.get_xticklabels():
        label.set_rotation(35 if rotate_x else 0)
        label.set_ha("right" if rotate_x else "center")
        label.set_rotation_mode("anchor")
    ax.tick_params(axis="y", labelrotation=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"top {n_top}"
        + (f" {event_type}" if event_type else "")
        + " events by variance"
        + (f", grouped by {group_by}" if group_by else ""),
        pad=8,
    )
    return _finalize_ax(ax, show=show, save=save)
