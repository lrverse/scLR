"""Dot plot of :func:`sclr.tl.rbp_association` results.

Top RBPs per target, dot size by significance and colour by correlation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from lrdata import LongData
from matplotlib.figure import Figure

from sclr._resolvers import read_uns_payload
from sclr.pl._utils import _finalize, clean_axis

__all__ = ["rbp_association_dotplot"]


def rbp_association_dotplot(
    ldata: LongData,
    *,
    key: str = "rbp_association",
    target_id: str | None = None,
    top_n: int = 20,
    figsize: tuple[float, float] | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Figure | None:
    """Top-N RBPs per target, ranked by ``|r|``.

    Dot size is ``-log10(p_adj)`` (capped at 6), colour the correlation
    (``spearman_r``).

    Parameters
    ----------
    ldata
        Container; reads ``ldata.uns[key]['tables']['per_target_rbp']``.
    key
        ``key_added`` of the :func:`sclr.tl.rbp_association` run.
    target_id
        Restrict to one target (a module name or gene id); ``None`` draws
        one column per target.
    top_n
        RBPs kept per target.
    figsize, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the grid.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    _, df = read_uns_payload(ldata, key, modality=None, table="per_target_rbp", producer="sclr.tl.rbp_association")
    if target_id is not None:
        df = df[df["target_id"].astype(str) == str(target_id)]
    if df.empty:
        msg = f"uns[{key!r}]['per_target_rbp'] has no rows for target_id={target_id!r}."
        raise ValueError(msg)

    top = (
        df.assign(abs_r=df["spearman_r"].abs())
        .sort_values("abs_r", ascending=False)
        .groupby("target_id", sort=False).head(top_n)
    )
    rbp_order = top.groupby("rbp")["abs_r"].max().sort_values(ascending=False).index
    target_order = sorted(top["target_id"].unique())
    xs = [target_order.index(t) for t in top["target_id"]]
    ys = rbp_order.get_indexer(top["rbp"])
    r = top["spearman_r"].to_numpy(dtype=float)
    p = np.clip(top["p_adj"].to_numpy(dtype=float), 1e-300, 1.0)
    vlim = max(np.abs(r).max(), 0.5)

    if figsize is None:
        figsize = (max(3.2, 0.6 * len(target_order) + 1.2), max(3.0, 0.22 * len(rbp_order) + 0.8))
    fig, ax = plt.subplots(figsize=figsize)
    kw = {"cmap": "RdBu_r", "vmin": -vlim, "vmax": vlim, "edgecolor": "black", "linewidth": 0.3}
    kw.update(kwargs)
    sc = ax.scatter(xs, ys, s=20 + 80 * np.clip(-np.log10(p) / 6.0, 0.0, 1.0), c=r, **kw)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="spearman_r")
    ax.set_xticks(range(len(target_order)))
    ax.set_xticklabels(target_order, rotation=45, ha="right")
    ax.set_yticks(range(len(rbp_order)))
    ax.set_yticklabels(rbp_order)
    ax.set_xlabel("target")
    ax.set_ylabel("RBP")
    ax.set_title("RBP–target association (correlational)")
    clean_axis(ax)
    return _finalize(fig, show=show, save=save)
