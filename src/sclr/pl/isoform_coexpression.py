"""Plots for :func:`sclr.tl.isoform_coexpression`.

The co-expression network and the module-eigengene / within-module
adjacency heatmaps.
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

from sclr._resolvers import read_uns_payload
from sclr.pl._utils import _finalize, spring_layout
from sclr.pl.coordination import (
    _EDGE_NEG,
    _EDGE_POS,
    _degree,
    _draw_network,
    _module_colours,
)

__all__ = [
    "isoform_coexpression_heatmap",
    "isoform_coexpression_network",
]


def isoform_coexpression_network(
    ldata: LongData,
    *,
    modality: str = "transcript",
    key: str = "isoform_coexpression",
    label_top_hubs: int = 10,
    random_state: int = 0,
    figsize: tuple[float, float] = (4.0, 4.0),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Axes | None:
    """Spring-layout network of co-expressed isoform pairs.

    Edge colour is the correlation sign (red positive, blue negative) and
    width the edge weight; node colour is the module, node size the degree.

    Parameters
    ----------
    ldata
        Container; reads ``mod[modality].uns[key]`` (``edges`` / ``modules``).
    modality
        Modality holding the result.
    key
        ``key_added`` of the :func:`sclr.tl.isoform_coexpression` run.
    label_top_hubs
        Label this many highest-degree nodes.
    random_state
        Seed of the spring layout.
    figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    payload, edges = read_uns_payload(ldata, key, modality=modality, table="edges", producer="sclr.tl.isoform_coexpression")
    if edges.empty:
        msg = f"mod[{modality!r}].uns[{key!r}] has no edges to plot."
        raise ValueError(msg)
    nodes = sorted(set(edges["feature1"].astype(str)).union(edges["feature2"].astype(str)))
    pos = spring_layout(nodes, edges, seed=random_state)
    deg = _degree(nodes, edges)
    weight = edges["weight"].to_numpy(dtype=float)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    _draw_network(
        ax, pos, edges,
        edge_color=np.where(edges["sign"].to_numpy(dtype=float) >= 0, _EDGE_POS, _EDGE_NEG),
        edge_width=0.2 + 0.4 * weight,
        node_color=_module_colours(nodes, payload["tables"]["modules"]),
        node_size=12.0 * (1.0 + 3.0 * deg.to_numpy() / max(deg.max(), 1)),
        labels=deg.nlargest(max(label_top_hubs, 0)).index, edge_alpha=0.25,
    )
    summary = payload["summary"]
    ax.set_title(
        f"isoform co-expression ({summary['n_edges']} edges, "
        f"{summary['n_modules']} modules)"
    )
    return _finalize(ax, show=show, save=save)


def isoform_coexpression_heatmap(
    ldata: LongData,
    *,
    modality: str = "transcript",
    key: str = "isoform_coexpression",
    kind: Literal["eigengene", "adjacency"] = "eigengene",
    module: int | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Heatmap of module eigengenes (cells × modules) or of one module's adjacency.

    Parameters
    ----------
    ldata
        Container; reads ``mod[modality].uns[key]``.
    modality
        Modality holding the result.
    key
        ``key_added`` of the :func:`sclr.tl.isoform_coexpression` run.
    kind
        ``"eigengene"`` draws the ``module_eigengenes`` table;
        ``"adjacency"`` the ``r_obs`` matrix among the members of ``module``.
    module
        Module id for ``kind="adjacency"``.
    figsize, ax, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the table.
    kwargs
        Forwarded to :func:`seaborn.heatmap`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    payload, edges = read_uns_payload(ldata, key, modality=modality, table="edges", producer="sclr.tl.isoform_coexpression")
    tables = payload["tables"]
    if kind == "eigengene":
        mat = tables["module_eigengenes"]
        if mat.empty:
            msg = f"mod[{modality!r}].uns[{key!r}] has no module eigengenes (no modules detected)."
            raise ValueError(msg)
        auto = (max(3.5, 0.6 * mat.shape[1] + 1.5), max(2.5, 0.15 * mat.shape[0] + 0.8))
        kw = {"cmap": "RdBu_r", "center": 0.0, "cbar_kws": {"label": "module eigengene"},
                  "xticklabels": True, "yticklabels": False}
        xlabel, ylabel, title = "module", "cell", "module eigengenes"
    elif kind == "adjacency":
        if module is None:
            msg = "module= is required for kind='adjacency'."
            raise ValueError(msg)
        modules = tables["modules"]
        members = sorted(modules.loc[modules["module"] == module, "feature_id"].astype(str))
        if not members:
            msg = f"module {module} has no members."
            raise ValueError(msg)
        sub = edges[edges["feature1"].astype(str).isin(members) & edges["feature2"].astype(str).isin(members)]
        half = pd.DataFrame({"a": sub["feature1"].astype(str), "b": sub["feature2"].astype(str), "v": sub["r_obs"]})
        mat = (
            pd.concat([half, half.rename(columns={"a": "b", "b": "a"})])
            .pivot_table(index="a", columns="b", values="v")
            .reindex(index=members, columns=members).fillna(0.0)
        )
        arr = mat.to_numpy(copy=True)
        np.fill_diagonal(arr, 1.0)
        mat = pd.DataFrame(arr, index=mat.index, columns=mat.columns)
        n = len(members)
        auto = (max(3.0, 0.3 * n),) * 2
        kw = {"cmap": "RdBu_r", "center": 0.0, "vmin": -1.0, "vmax": 1.0, "cbar_kws": {"label": "r"},
                  "linewidths": 0.2, "linecolor": "#e0e0e0", "xticklabels": n <= 50, "yticklabels": n <= 50}
        xlabel, ylabel, title = "", "", f"module {module} adjacency ({n} isoforms)"
    else:
        msg = f"kind={kind!r}; expected 'eigengene' or 'adjacency'."
        raise ValueError(msg)

    if ax is None:
        _, ax = plt.subplots(figsize=auto if figsize is None else figsize)
    kw.update(kwargs)
    sns.heatmap(mat, ax=ax, **kw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return _finalize(ax, show=show, save=save)
