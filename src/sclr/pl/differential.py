"""Plots for the two differential tests: Δρ volcano and side-by-side networks.

:func:`sclr.tl.differential_variability` feeds the volcano,
:func:`sclr.tl.differential_coordination` the networks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import read_uns_payload
from sclr.pl._utils import _finalize, prepare_ax, spring_layout
from sclr.pl._volcano import draw_volcano
from sclr.pl.coordination import _degree, _draw_network

__all__ = [
    "differential_coordination_networks",
    "differential_variability_volcano",
]


def differential_variability_volcano(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "differential_variability",
    pvalue_thresh: float | None = None,
    effect_thresh: float = 0.0,
    label_top: int = 10,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (3.4, 3.0),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Δρ against ``-log10(p_adj)`` for every tested gene.

    Δρ is the difference in Dirichlet-multinomial over-dispersion between
    the two conditions (``group_b`` minus ``group_a``).

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['per_feature']``.
    key
        ``key_added`` of the :func:`sclr.tl.differential_variability` run.
    pvalue_thresh
        Significance cutoff; ``None`` reuses the run's ``fdr_threshold``.
    effect_thresh
        Minimum ``|Δρ|`` for the ``up`` / ``down`` categories.
    label_top
        Number of ``up`` / ``down`` points to label; ``0`` disables.
    legend
        Draw the category legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    payload, df = read_uns_payload(ldata, key, table="per_feature", producer="sclr.tl.differential_variability")
    if df.empty:
        msg = f"mod['gene'].uns[{key!r}]['per_feature'] is empty; nothing to plot."
        raise ValueError(msg)
    if pvalue_thresh is None:
        pvalue_thresh = float(payload["params"]["fdr_threshold"])
    ga, gb = payload["summary"]["group_a"], payload["summary"]["group_b"]
    ax = prepare_ax(ax, figsize=figsize)
    draw_volcano(
        ax, df["delta_rho"].to_numpy(), df["p_adj"].to_numpy(), df.index.astype(str).tolist(),
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
        label_top=label_top, legend=legend,
        xlabel=f"Δρ ({gb} − {ga})", ylabel="−log10(p_adj)",
        title=title if title is not None else "differential variability",
        **kwargs,
    )
    return _finalize(ax, show=show, save=save)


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
    label_top_hubs: int = 6,
    random_state: int = 0,
    figsize: tuple[float, float] = (6.5, 3.3),
    show: bool = True,
    save: str | Path | None = None,
) -> Figure | None:
    """Per-condition networks side by side, edges coloured by class.

    Both panels share one spring layout over the union node set. An edge
    is drawn in its class colour (conserved / gained / lost / rewired)
    where it is significant in that condition and in light grey elsewhere.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['edge_class']``.
    key
        ``key_added`` of the :func:`sclr.tl.differential_coordination` run.
    label_top_hubs
        Label this many highest-degree nodes per panel.
    random_state
        Seed of the shared spring layout.
    figsize, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    payload, edge_class = read_uns_payload(ldata, key, table="edge_class", producer="sclr.tl.differential_coordination")
    if edge_class.empty:
        msg = f"mod['gene'].uns[{key!r}] holds no classified edges."
        raise ValueError(msg)
    summary = payload["summary"]
    nodes = sorted(set(edge_class["feature1"]).union(edge_class["feature2"]))
    pos = spring_layout(nodes, edge_class, seed=random_state)
    cls_colour = edge_class["classification"].astype(str).map(_CLASS_EDGE_COLORS).fillna("#999999")

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True)
    for ax, label, side in zip(axes, (summary["group_a"], summary["group_b"]), "ab", strict=False):
        sig = edge_class[f"sig_{side}"].fillna(value=False).to_numpy(dtype=bool)
        z = np.nan_to_num(edge_class[f"z_{side}"].to_numpy(dtype=float))
        deg = _degree(nodes, edge_class[sig])
        _draw_network(
            ax, pos, edge_class,
            edge_color=np.where(sig, cls_colour, "#eeeeee"),
            edge_width=np.where(sig, 0.4 + 0.4 * np.abs(z), 0.3),
            node_color="#888888", node_size=18.0,
            labels=deg.nlargest(max(label_top_hubs, 0)).index, edge_alpha=0.7,
        )
        ax.set_title(str(label))
    counts = summary["classification_counts"]
    fig.suptitle("differential coordination — " + ", ".join(
        f"{cls}={counts[cls]}" for cls in ("conserved", "gained", "lost", "rewired") if cls in counts
    ))
    return _finalize(fig, show=show, save=save)
