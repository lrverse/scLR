"""Plots consuming the differential-variability / differential-coordination tools.

- :func:`differential_variability_volcano` — Δρ vs −log10(p_adj) volcano.
- :func:`differential_coordination_networks` — side-by-side per-condition
  networks colored by edge class (conserved / gained / lost / rewired).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    clean_axis,
    place_labels,
    spring_layout,
)


__all__ = [
    "differential_variability_volcano",
    "differential_coordination_networks",
]


def differential_variability_volcano(
    ldata: LongData,
    *,
    key: str = "differential_variability",
    n_label: int = 10,
    fdr_threshold: Optional[float] = None,
    figsize: tuple[float, float] = (3.4, 3.0),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Δρ vs −log10(p_adj) volcano. Significant genes coloured by direction.

    Δρ is the difference in Dirichlet-Multinomial over-dispersion
    between the two conditions, so the x-axis reads as "which condition
    uses this gene's isoforms more variably", not "which expresses it
    more".

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].uns[key]`` holds a
        :func:`sclr.tl.differential_variability` payload. Raises if the
        key is missing or the ``per_feature`` table is empty.
    key
        ``uns`` key written by :func:`sclr.tl.differential_variability`.
    n_label
        Label this many top genes by significance.
    fdr_threshold
        Significance line. ``None`` reuses the threshold the analysis
        ran with, so the plot cannot disagree with the ``significant``
        column it colours by.
    figsize, ax, show, save
        Standard overrides — ``ax=None`` creates a figure, ``save``
        writes it to that path.

    Returns
    -------
    Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    if key not in gene_modality(ldata).uns:
        raise ValueError(
            f"differential_variability_volcano: gene.uns has no key {key!r}."
        )
    payload = gene_modality(ldata).uns[key]
    df = payload["tables"]["per_feature"]
    if df.empty:
        raise ValueError(
            "differential_variability_volcano: empty per_feature table."
        )
    threshold = (
        fdr_threshold
        if fdr_threshold is not None
        else float(payload["params"].get("fdr_threshold", 0.05))
    )
    group_a = payload["summary"].get("group_a", "A")
    group_b = payload["summary"].get("group_b", "B")
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    x = df["delta_rho"].to_numpy(dtype=float)
    y = -np.log10(np.clip(df["p_adj"].to_numpy(dtype=float), 1e-300, 1.0))
    sig = df["significant"].fillna(False).to_numpy(dtype=bool)
    direction = df["direction"].astype(str)
    up_mask = sig & direction.str.startswith(f"{group_b}>").to_numpy()
    down_mask = sig & direction.str.startswith(f"{group_a}>").to_numpy()
    ax.scatter(x[~sig], y[~sig], color="#cccccc", s=8, label="ns")
    ax.scatter(x[up_mask], y[up_mask], color="#d62728", s=14, label=f"{group_b} > {group_a}")
    ax.scatter(x[down_mask], y[down_mask], color="#1f77b4", s=14, label=f"{group_a} > {group_b}")
    ax.axhline(-np.log10(threshold), color="grey", linestyle="--", linewidth=0.6)
    ax.axvline(0.0, color="grey", linestyle="--", linewidth=0.6)
    if n_label > 0:
        top = df.assign(absd=df["delta_rho"].abs()).sort_values("absd", ascending=False).head(n_label)
        place_labels(
            ax, x=top["delta_rho"].values,
            y=-np.log10(np.clip(top["p_adj"].values, 1e-300, 1.0)),
            labels=top.index.astype(str).tolist(), use_adjusttext=False,
        )
    ax.set_xlabel(f"Δρ ({group_b} − {group_a})")
    ax.set_ylabel("−log10 p_adj")
    ax.set_title("differential variability")
    ax.legend(loc="best")
    clean_axis(ax)
    ax.figure.tight_layout()
    return _finalize_ax(ax, show=show, save=save)


_CLASS_EDGE_COLORS = {
    "conserved": "#4daf4a",
    "gained":    "#377eb8",
    "lost":      "#e41a1c",
    "rewired":   "#984ea3",
    "ns_in_both": "#cccccc",
}


def differential_coordination_networks(
    ldata: LongData,
    *,
    key: str = "differential_coordination",
    layout_seed: int = 0,
    label_top_hubs: int = 6,
    figsize: tuple[float, float] = (6.5, 3.3),
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Figure]:
    """Side-by-side per-condition networks coloured by edge class.

    Both panels share node positions (from the union node set) so visual
    comparison is meaningful.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].uns[key]`` holds a
        :func:`sclr.tl.differential_coordination` payload. Raises if the
        key is missing or no edge was classified.
    key
        ``uns`` key written by :func:`sclr.tl.differential_coordination`.
    layout_seed
        Seed for the shared spring layout. Both panels are laid out
        once over the union of nodes, so the same seed keeps the two
        conditions comparable rather than independently arranged.
    label_top_hubs
        Label this many highest-degree nodes per panel.
    figsize, show, save
        Figure size for the pair of panels, whether to display, and an
        optional path to write to.

    Returns
    -------
    Figure or None
        Holding the two condition panels.
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    if key not in gene_modality(ldata).uns:
        raise ValueError(
            f"differential_coordination_networks: gene.uns has no key {key!r}."
        )
    payload = gene_modality(ldata).uns[key]
    edge_class = payload["tables"]["edge_class"]
    if edge_class.empty:
        raise ValueError(
            "differential_coordination_networks: no classified edges."
        )
    group_a = payload["summary"].get("group_a", "A")
    group_b = payload["summary"].get("group_b", "B")

    nodes = sorted(set(edge_class["feature1"]).union(set(edge_class["feature2"])))
    pos = spring_layout(nodes, edge_class, seed=layout_seed)

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True)
    for side, (ax, label, sig_col) in enumerate(zip(
        axes,
        (group_a, group_b),
        ("sig_a", "sig_b"),
    )):
        sub = edge_class[edge_class[sig_col]]
        # Always draw all classified edges (greyed when not significant on this side).
        for _, e in edge_class.iterrows():
            cls = str(e["classification"])
            if not bool(e[sig_col]):
                color = "#eeeeee"
                width = 0.3
            else:
                color = _CLASS_EDGE_COLORS.get(cls, "#999999")
                width = 0.4 + 0.4 * abs(float(e.get(f"z_{label}".lower().split('_')[-1] if False else 'a' if side == 0 else 'b')))
            ax.plot(
                (pos[e["feature1"]][0], pos[e["feature2"]][0]),
                (pos[e["feature1"]][1], pos[e["feature2"]][1]),
                color=color, linewidth=width, alpha=0.7,
            )
        for g in nodes:
            ax.scatter(
                pos[g][0], pos[g][1], s=18, color="#888888",
                edgecolor="black", linewidth=0.3, zorder=3,
            )
        if label_top_hubs > 0:
            deg = pd.Series(0, index=nodes, dtype=int)
            for _, e in sub.iterrows():
                deg[e["feature1"]] += 1
                deg[e["feature2"]] += 1
            top = deg.sort_values(ascending=False).head(label_top_hubs).index
            for g in top:
                ax.text(pos[g][0], pos[g][1], g, fontsize=6, ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ("top", "right", "bottom", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{label}")

    summary = payload["summary"].get("classification_counts", {})
    fig.suptitle(
        "differential coordination — " + ", ".join(
            f"{cls}={summary.get(cls, 0)}"
            for cls in ("conserved", "gained", "lost", "rewired")
            if cls in summary
        ),
        fontsize=9,
    )
    fig.tight_layout()
    return _finalize_fig(fig, show=show, save=save)
