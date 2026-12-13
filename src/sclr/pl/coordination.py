"""Plots for :func:`sclr.tl.coordinated_splicing`, and the shared network drawer.

The network drawer is also used by ``differential_coordination_networks`` /
``isoform_coexpression_network``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection

from sclr._resolvers import read_uns_payload
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import _finalize, spring_layout

__all__ = ["coordinated_splicing_network", "module_activity"]

_EDGE_POS, _EDGE_NEG = "#d62728", "#1f77b4"


def _edge_index(nodes: Sequence[str], edges: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Integer endpoints of every edge whose both ends are in ``nodes``."""
    idx = pd.Index(nodes)
    a = idx.get_indexer(edges["feature1"].astype(str))
    b = idx.get_indexer(edges["feature2"].astype(str))
    keep = (a >= 0) & (b >= 0)
    return a[keep], b[keep]


def _degree(nodes: Sequence[str], edges: pd.DataFrame) -> pd.Series:
    a, b = _edge_index(nodes, edges)
    counts = np.bincount(np.concatenate([a, b]), minlength=len(nodes))
    return pd.Series(counts, index=list(nodes))


def _module_colours(nodes: Sequence[str], modules: pd.DataFrame) -> list[str]:
    """One colour per node from its module id; grey for unassigned nodes."""
    if modules.empty:
        return ["#cccccc"] * len(nodes)
    mod_of = pd.Series(modules["module"].to_numpy(), index=modules["feature_id"].astype(str))
    mod_of = mod_of[~mod_of.index.duplicated()].reindex(list(nodes))
    ids = sorted(mod_of.dropna().unique(), key=str)
    palette = resolve_palette([str(m) for m in ids], "default20")
    return ["#cccccc" if pd.isna(m) else palette[str(m)] for m in mod_of]


def _draw_network(
    ax: Axes,
    pos: dict[str, tuple[float, float]],
    edges: pd.DataFrame,
    *,
    edge_color,
    edge_width,
    node_color,
    node_size,
    labels: Sequence[str] = (),
    edge_alpha: float = 0.5,
) -> Axes:
    """Edges as one :class:`LineCollection`, nodes as one scatter, hub labels."""
    nodes = list(pos)
    xy = np.asarray([pos[n] for n in nodes], dtype=float).reshape(-1, 2)
    a, b = _edge_index(nodes, edges)
    if a.size:
        segments = np.stack([xy[a], xy[b]], axis=1)
        ax.add_collection(LineCollection(
            segments, colors=edge_color, linewidths=edge_width, alpha=edge_alpha,
        ))
    ax.scatter(
        xy[:, 0], xy[:, 1], s=node_size, c=node_color,
        edgecolor="black", linewidth=0.3, zorder=3,
    )
    for name in labels:
        ax.text(*pos[name], name, ha="center", va="center", zorder=4)
    ax.set_axis_off()
    return ax


def coordinated_splicing_network(
    ldata: LongData,
    *,
    key: str = "coordinated_splicing",
    label_top_hubs: int = 6,
    random_state: int = 0,
    figsize: tuple[float, float] = (3.5, 3.5),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Axes | None:
    """Spring-layout network of the significant pairs.

    Edge colour is the sign of ``r_obs`` (red positive, blue negative),
    edge width ``|z|`` relative to the strongest edge; node colour is the
    module id, node size the degree.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]`` (``edges`` / ``modules``).
    key
        ``key_added`` of the :func:`sclr.tl.coordinated_splicing` run.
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
    payload, edges = read_uns_payload(ldata, key, table="edges", producer="sclr.tl.coordinated_splicing")
    if edges.empty:
        msg = f"mod['gene'].uns[{key!r}] has no significant edges to plot."
        raise ValueError(msg)
    nodes = sorted(set(edges["feature1"]).union(edges["feature2"]))
    pos = spring_layout(nodes, edges, seed=random_state)
    deg = _degree(nodes, edges)
    weight = edges["weight"].to_numpy(dtype=float)
    width = 0.3 + 1.2 * np.abs(weight) / max(np.abs(weight).max(), 1e-12)
    colour = np.where(edges["r_obs"].to_numpy(dtype=float) >= 0, _EDGE_POS, _EDGE_NEG)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    _draw_network(
        ax, pos, edges, edge_color=colour, edge_width=width,
        node_color=_module_colours(nodes, payload["tables"]["modules"]),
        node_size=12.0 * (1 + deg.to_numpy()),
        labels=deg.nlargest(max(label_top_hubs, 0)).index,
    )
    summary = payload["summary"]
    ax.set_title(
        f"coordinated splicing ({summary['n_significant_pairs']} "
        f"sig pairs, {summary['n_modules']} modules)"
    )
    return _finalize(ax, show=show, save=save)


def module_activity(
    ldata: LongData,
    *,
    key: str = "coordinated_splicing",
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Modules × clusters heatmap of mean module activity.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['module_activity']``.
    key
        ``key_added`` of the :func:`sclr.tl.coordinated_splicing` run.
    figsize, ax, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the table.
    kwargs
        Forwarded to :func:`seaborn.heatmap`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    _, mat = read_uns_payload(ldata, key, table="module_activity", producer="sclr.tl.coordinated_splicing")
    if mat.empty:
        msg = f"mod['gene'].uns[{key!r}] holds no module activity (no modules detected)."
        raise ValueError(msg)
    if ax is None:
        if figsize is None:
            figsize = (max(3.0, 0.55 * mat.shape[1] + 1), max(2.0, 0.4 * mat.shape[0] + 0.6))
        _, ax = plt.subplots(figsize=figsize)
    kw = {"cmap": "viridis", "annot": True, "fmt": ".2f", "cbar_kws": {"label": "mean activity"},
              "linewidths": 0.2, "linecolor": "white"}
    kw.update(kwargs)
    sns.heatmap(mat, ax=ax, **kw)
    ax.set_xlabel("cluster")
    ax.set_ylabel("module")
    return _finalize(ax, show=show, save=save)
