"""Plots consuming :func:`sclr.tl.isoform_coexpression` results.

- :func:`isoform_coexpression_network` — spring-layout network of
  correlated isoform pairs; node colour = module id, node size =
  degree.
- :func:`isoform_coexpression_heatmap` — module × cells eigengene
  heatmap or within-module correlation heatmap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from lrdata import LongData
from sclr.pl._utils import _finalize_ax


__all__ = [
    "isoform_coexpression_network",
    "isoform_coexpression_heatmap",
]


_DISTINCT_COLORS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#7f7f7f",
)


def _spring_layout(
    nodes: list[str],
    edges: pd.DataFrame,
    *,
    k: float = 1.0,
    n_iter: int = 50,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Fruchterman-Reingold layout in pure numpy.

    Mirrors ``nx.spring_layout(seed=0)`` qualitatively without depending
    on networkx.
    """
    if not nodes:
        return {}
    rng = np.random.default_rng(seed)
    n = len(nodes)
    pos = rng.uniform(-1.0, 1.0, size=(n, 2))
    idx = {g: i for i, g in enumerate(nodes)}
    el_rows = [
        (idx[a], idx[b])
        for a, b in zip(edges["feature1"], edges["feature2"])
        if a in idx and b in idx
    ]
    el = np.array(el_rows, dtype=np.int64).reshape(-1, 2) if el_rows else np.zeros((0, 2), dtype=np.int64)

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
            a_ix, b_ix = el[:, 0], el[:, 1]
            d = pos[a_ix] - pos[b_ix]
            dlen = np.sqrt((d ** 2).sum(axis=1)) + 1e-9
            attr = (dlen ** 2) / optimal_dist
            v = (d / dlen[:, None]) * attr[:, None]
            np.add.at(disp, a_ix, -v)
            np.add.at(disp, b_ix, +v)
        dlen = np.sqrt((disp ** 2).sum(axis=1)) + 1e-9
        pos += (disp / dlen[:, None]) * np.minimum(dlen, temp)[:, None]
        temp *= 0.95
    pos -= pos.mean(axis=0)
    pos /= max(np.abs(pos).max(), 1.0)
    return {nodes[i]: (float(pos[i, 0]), float(pos[i, 1])) for i in range(n)}


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------


def isoform_coexpression_network(
    ldata: LongData,
    *,
    modality: str = "transcript",
    key: str = "isoform_coexpression",
    layout_seed: int = 0,
    node_size_scale: float = 12.0,
    label_top_hubs: int = 10,
    edge_alpha: float = 0.25,
    figsize: tuple[float, float] = (4.0, 4.0),
    ax: Optional[Axes] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Force-directed network of co-expressed isoform pairs.

    Nodes = isoforms, edges = significant co-expression.  Node colour
    encodes module membership; node size is proportional to degree.
    Edge colour denotes correlation sign (red = positive, blue =
    negative); width proportional to weight.

    Parameters
    ----------
    ldata
        :class:`LongData` after :func:`sclr.tl.isoform_coexpression`.
    modality
        Modality that holds the result. Default ``"transcript"``.
    key
        ``uns`` key. Default ``"isoform_coexpression"``.
    layout_seed
        Seed for the spring-layout initialisation.
    node_size_scale
        Scaling factor for node sizes.
    label_top_hubs
        Number of top hubs (by degree) to label. Set to 0 to suppress.
    edge_alpha
        Alpha transparency for edges.
    figsize
        Figure size in inches.
    ax
        Pre-existing :class:`~matplotlib.axes.Axes`.
    show
        Call ``plt.show()`` before returning.
    save
        Path to save the figure (``bbox_inches="tight"``, 300 DPI).

    Returns
    -------
    Axes
    """
    _check_payload(ldata, modality, key)
    payload = ldata.mod[modality].uns[key]
    edges = payload["tables"]["edges"]
    modules = payload["tables"]["modules"]

    if edges.empty:
        raise ValueError(
            "isoform_coexpression_network: no edges to plot. Try lowering "
            "soft_power / min_corr or increasing max_isoforms."
        )

    nodes = sorted(set(edges["feature1"]).union(set(edges["feature2"])))
    pos = _spring_layout(nodes, edges, seed=layout_seed)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # ---- edges ----
    for _, e in edges.iterrows():
        f1 = str(e["feature1"])
        f2 = str(e["feature2"])
        if f1 not in pos or f2 not in pos:
            continue
        w = float(e.get("weight", 1.0))
        linewidth = 0.2 + 0.4 * w
        sign = float(e.get("sign", np.sign(float(e.get("r_obs", 1.0)))))
        color = "#d62728" if sign >= 0 else "#1f77b4"
        ax.plot(
            [pos[f1][0], pos[f2][0]], [pos[f1][1], pos[f2][1]],
            color=color, alpha=edge_alpha, linewidth=linewidth,
            zorder=1,
        )

    # ---- nodes ----
    if not modules.empty:
        mod_map = dict(zip(modules["feature_id"], modules["module"]))
    else:
        mod_map = {}

    deg = pd.Series(0, index=nodes, dtype=int)
    for _, e in edges.iterrows():
        f1 = str(e["feature1"])
        f2 = str(e["feature2"])
        if f1 in deg:
            deg[f1] += 1
        if f2 in deg:
            deg[f2] += 1

    max_deg = max(deg.max(), 1)
    for g in nodes:
        m = int(mod_map.get(g, -1))
        color = _DISTINCT_COLORS[m % len(_DISTINCT_COLORS)] if m >= 0 else "#cccccc"
        ax.scatter(
            pos[g][0], pos[g][1],
            s=node_size_scale * (1.0 + 3.0 * deg[g] / max_deg),
            color=color, edgecolor="black", linewidth=0.3, zorder=3,
        )

    # ---- labels ----
    if label_top_hubs > 0 and len(nodes) > 0:
        top_hubs = deg.sort_values(ascending=False).head(label_top_hubs).index
        for g in top_hubs:
            ax.text(
                pos[g][0], pos[g][1], g, fontsize=5.5,
                ha="center", va="center", zorder=4,
            )

    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    n_mod = payload["summary"].get("n_modules", 0)
    ax.set_title(
        f"isoform co-expression "
        f"({payload['summary'].get('n_edges', 0)} edges, {n_mod} modules)"
    )
    ax.figure.tight_layout()
    return _finalize_ax(ax, show=show, save=save)


def isoform_coexpression_heatmap(
    ldata: LongData,
    *,
    modality: str = "transcript",
    key: str = "isoform_coexpression",
    kind: Literal["eigengene", "adjacency"] = "eigengene",
    module: Optional[int] = None,
    cmap: str = "RdBu_r",
    figsize: Optional[tuple[float, float]] = None,
    ax: Optional[Axes] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Heatmap of module eigengenes or module adjacency.

    Parameters
    ----------
    ldata
        :class:`LongData` after :func:`sclr.tl.isoform_coexpression`.
    modality
        Modality that holds the result.
    key
        ``uns`` key.
    kind
        ``"eigengene"`` — cells × modules heatmap of module eigengenes.
        ``"adjacency"`` — within-module isoform adjacency heatmap
        (requires ``module``).
    module
        Module id for ``kind="adjacency"``.
    cmap
        Colormap name. Default ``"RdBu_r"``.
    figsize
        Figure size. Auto-scaled when ``None``.
    ax
        Pre-existing Axes.
    show
        Call ``plt.show()``.
    save
        Path to save.

    Returns
    -------
    Axes
    """
    _check_payload(ldata, modality, key)
    payload = ldata.mod[modality].uns[key]

    if kind == "eigengene":
        me_df = payload["tables"]["module_eigengenes"]
        if me_df.empty:
            raise ValueError(
                "isoform_coexpression_heatmap: no module eigengenes. "
                "No modules were detected."
            )
        if ax is None:
            if figsize is None:
                figsize = (
                    max(3.5, 0.6 * me_df.shape[1] + 1.5),
                    max(2.5, 0.15 * me_df.shape[0] + 0.8),
                )
            _, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            me_df, cmap=cmap, ax=ax, center=0.0,
            cbar_kws={"label": "module eigengene"},
            linewidths=0, xticklabels=True, yticklabels=False,
        )
        ax.set_xlabel("module")
        ax.set_ylabel("cell")
        ax.set_title("module eigengenes")
        ax.figure.tight_layout()
        return _finalize_ax(ax, show=show, save=save)

    # kind == "adjacency"
    if module is None:
        raise ValueError(
            "isoform_coexpression_heatmap: module= is required for "
            "kind='adjacency'."
        )
    modules_df = payload["tables"]["modules"]
    members = sorted(
        modules_df.loc[modules_df["module"] == module, "feature_id"].tolist()
    )
    if not members:
        raise ValueError(
            f"isoform_coexpression_heatmap: module {module} has no members."
        )
    edges = payload["tables"]["edges"]
    sub_edges = edges[
        edges["feature1"].isin(members) & edges["feature2"].isin(members)
    ]
    # Build adjacency matrix
    idx_map = {m: i for i, m in enumerate(members)}
    n = len(members)
    adj_mat = np.zeros((n, n))
    for _, e in sub_edges.iterrows():
        i = idx_map.get(str(e["feature1"]))
        j = idx_map.get(str(e["feature2"]))
        if i is not None and j is not None:
            val = float(e.get("r_obs", e.get("weight", 1.0)))
            adj_mat[i, j] = val
            adj_mat[j, i] = val
    np.fill_diagonal(adj_mat, 1.0)
    adj_df = pd.DataFrame(adj_mat, index=members, columns=members)

    if ax is None:
        if figsize is None:
            sz = max(3.0, 0.3 * n)
            _, ax = plt.subplots(figsize=(sz, sz))
        else:
            _, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        adj_df, cmap=cmap, ax=ax, center=0.0, vmin=-1.0, vmax=1.0,
        cbar_kws={"label": "r"},
        linewidths=0.2, linecolor="#e0e0e0",
        xticklabels=(n <= 50), yticklabels=(n <= 50),
    )
    ax.set_title(f"module {module} adjacency ({n} isoforms)")
    ax.figure.tight_layout()
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_payload(ldata: LongData, modality: str, key: str) -> None:
    if modality not in ldata.mod:
        raise ValueError(
            f"isoform_coexpression: modality {modality!r} not in "
            f"ldata.mod (have: {sorted(ldata.mod.keys())})."
        )
    if key not in ldata.mod[modality].uns:
        raise ValueError(
            f"isoform_coexpression: {modality}.uns has no key {key!r}. "
            f"Run sclr.tl.isoform_coexpression(..., key_added={key!r}) first."
        )
