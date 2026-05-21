"""Plots consuming :func:`sclr.tl.coordinated_splicing` results.

- :func:`coordinated_splicing_network` — spring-layout network of
  significant feature pairs; node colour = module id, edge sign =
  red/blue (positive/negative correlation).
- :func:`module_activity` — modules × clusters heatmap of mean module
  activity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_ax, clean_axis


__all__ = ["coordinated_splicing_network", "module_activity"]


_DISTINCT_COLORS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#7f7f7f",
)


def _spring_layout(
    nodes: list[str], edges: pd.DataFrame, *, k: float = 1.0, n_iter: int = 50,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Fruchterman-Reingold layout in pure numpy.

    A tiny implementation — networkx would do this in one line, but
    networkx is not a hard dependency. The behaviour mirrors a default
    ``nx.spring_layout(seed=0)`` qualitatively (forces are not
    normalized identically but the layout is visually reasonable).
    """
    if not nodes:
        return {}
    rng = np.random.default_rng(seed)
    n = len(nodes)
    pos = rng.uniform(-1.0, 1.0, size=(n, 2))
    idx = {g: i for i, g in enumerate(nodes)}
    el = np.array(
        [(idx[a], idx[b]) for a, b in zip(edges["feature1"], edges["feature2"])
         if a in idx and b in idx],
        dtype=np.int64,
    ).reshape(-1, 2) if not edges.empty else np.zeros((0, 2), dtype=np.int64)

    optimal_dist = k / np.sqrt(n)
    temp = 0.1
    for _ in range(n_iter):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=2)) + 1e-9
        repulsion = (optimal_dist ** 2) / dist
        np.fill_diagonal(repulsion, 0.0)
        force = (delta / dist[..., None]) * repulsion[..., None]
        disp = force.sum(axis=1)
        if el.size:
            a, b = el[:, 0], el[:, 1]
            d = pos[a] - pos[b]
            dlen = np.sqrt((d ** 2).sum(axis=1)) + 1e-9
            attr = (dlen ** 2) / optimal_dist
            v = (d / dlen[:, None]) * attr[:, None]
            np.add.at(disp, a, -v)
            np.add.at(disp, b, +v)
        dlen = np.sqrt((disp ** 2).sum(axis=1)) + 1e-9
        pos += (disp / dlen[:, None]) * np.minimum(dlen, temp)[:, None]
        temp *= 0.95
    pos -= pos.mean(axis=0)
    pos /= max(np.abs(pos).max(), 1.0)
    return {nodes[i]: (float(pos[i, 0]), float(pos[i, 1])) for i in range(n)}


def coordinated_splicing_network(
    ldata: LongData,
    *,
    key: str = "coordinated_splicing",
    layout_seed: int = 0,
    node_size_scale: float = 30.0,
    label_top_hubs: int = 10,
    figsize: tuple[float, float] = (6.0, 6.0),
    ax: Optional[Axes] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Force-directed network of significant pairs.

    Edges colour by sign (positive = red, negative = blue); width
    proportional to ``|z_score|``. Nodes colour by module id, size
    proportional to degree.
    """
    if key not in ldata.gene.uns:
        raise ValidationError(
            f"coordinated_splicing_network: gene.uns has no key {key!r}."
        )
    payload = ldata.gene.uns[key]
    edges = payload["tables"]["edges"]
    modules = payload["tables"]["modules"]
    if edges.empty:
        raise ValidationError(
            "coordinated_splicing_network: no significant edges to plot. "
            "Try lowering p_threshold or bumping n_perms."
        )
    nodes = sorted(set(edges["feature1"]).union(set(edges["feature2"])))
    pos = _spring_layout(nodes, edges, seed=layout_seed)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # Edges first so nodes sit on top
    for _, e in edges.iterrows():
        x = (pos[e["feature1"]][0], pos[e["feature2"]][0])
        y = (pos[e["feature1"]][1], pos[e["feature2"]][1])
        col = "#d62728" if float(e["r_obs"]) >= 0 else "#1f77b4"
        ax.plot(
            x, y, color=col, alpha=0.5,
            linewidth=0.3 + 0.5 * float(e["weight"]),
        )

    # Nodes — colour by module, size by degree
    if not modules.empty:
        mod_map = dict(zip(modules["feature_id"], modules["module"]))
    else:
        mod_map = {}
    deg = pd.Series(0, index=nodes, dtype=int)
    for _, e in edges.iterrows():
        deg[e["feature1"]] += 1
        deg[e["feature2"]] += 1
    for g in nodes:
        m = int(mod_map.get(g, -1))
        color = _DISTINCT_COLORS[m % len(_DISTINCT_COLORS)] if m >= 0 else "#cccccc"
        ax.scatter(
            pos[g][0], pos[g][1],
            s=node_size_scale * (1 + deg[g]),
            color=color, edgecolor="black", linewidth=0.3, zorder=3,
        )

    # Label top hubs
    if label_top_hubs > 0:
        top_hubs = deg.sort_values(ascending=False).head(label_top_hubs).index
        for g in top_hubs:
            ax.text(
                pos[g][0], pos[g][1], g, fontsize=7,
                ha="center", va="center", zorder=4,
            )
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(
        f"coordinated splicing ({payload['summary'].get('n_significant_pairs', 0)} "
        f"sig pairs, {payload['summary'].get('n_modules', 0)} modules)"
    )
    return _finalize_ax(ax, show=show, save=save)


def module_activity(
    ldata: LongData,
    *,
    key: str = "coordinated_splicing",
    cmap: str = "viridis",
    figsize: Optional[tuple[float, float]] = None,
    ax: Optional[Axes] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Modules × clusters heatmap of mean module activity (NaN-tolerant)."""
    if key not in ldata.gene.uns:
        raise ValidationError(
            f"module_activity: gene.uns has no key {key!r}."
        )
    mat = ldata.gene.uns[key]["tables"]["module_activity"]
    if mat.empty:
        raise ValidationError(
            "module_activity: no module activity rows — either no modules "
            "were detected or the network is empty."
        )
    if ax is None:
        if figsize is None:
            figsize = (max(4.0, 0.7 * mat.shape[1]), max(2.0, 0.4 * mat.shape[0]))
        _, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        mat, cmap=cmap, ax=ax, annot=True, fmt=".2f",
        cbar_kws={"label": "mean activity"},
        linewidths=0.2, linecolor="white",
    )
    ax.set_xlabel("cluster")
    ax.set_ylabel("module")
    ax.set_title("module activity by cluster")
    return _finalize_ax(ax, show=show, save=save)
