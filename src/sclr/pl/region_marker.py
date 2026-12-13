"""Region × top-isoform dotplot of a :func:`sclr.tl.die` result."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from sclr._resolvers import read_uns_payload
from sclr.pl._utils import _finalize, truncate_labels

__all__ = ["region_marker_grid"]

_DOT_MIN, _DOT_MAX = 8.0, 240.0


def region_marker_grid(
    ldata: LongData,
    *,
    key: str = "die",
    top_n: int = 5,
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Dotplot of each region's top marker isoforms from a :func:`sclr.tl.die` run.

    Rows are regions, columns the union of every region's ``top_n``
    ``top_isoform_id`` markers; for a region and isoform the most
    significant partner comparison is drawn. Dot size is ``-log10(p_adj)``,
    dot colour the isoform's ``delta_pi`` in that region versus the partner,
    and a thick outline marks ``p_adj < pvalue_thresh`` with
    ``|delta_pi| >= effect_thresh``.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['results']``.
    key
        ``key_added`` of the :func:`sclr.tl.die` run.
    top_n
        Markers kept per region (ranked by ``p_adj``, then ``|delta_pi|``).
    pvalue_thresh, effect_thresh
        Significance outline cutoffs.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the grid.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    _, df = read_uns_payload(ldata, key, producer="sclr.tl.die")
    df = df.reset_index().dropna(subset=["top_isoform_id"])
    if df.empty:
        msg = f"mod['gene'].uns[{key!r}] has no rows with a top_isoform_id to draw."
        raise ValueError(msg)
    # delta_pi is signed group_b − group_a: +δ belongs to group_b, −δ to group_a.
    sub = pd.concat([
        pd.DataFrame({"region": df["group_b"], "effect": df["delta_pi"]}),
        pd.DataFrame({"region": df["group_a"], "effect": -df["delta_pi"]}),
    ], ignore_index=True)
    sub["isoform"] = np.tile(df["top_isoform_id"].astype(str).to_numpy(), 2)
    sub["pvalue"] = np.tile(df["p_adj"].to_numpy(dtype=float), 2)
    sub["region"] = sub["region"].astype(str)
    best = sub.sort_values("pvalue").drop_duplicates(["region", "isoform"])
    ranked = best.assign(abs_eff=best["effect"].abs()).sort_values(
        ["pvalue", "abs_eff"], ascending=[True, False],
    )
    top = ranked.groupby("region", sort=False).head(top_n)
    regions = sorted(set(sub["region"]))
    isoforms = list(pd.unique(top["isoform"]))
    eff = best.pivot(index="region", columns="isoform", values="effect")
    pval = best.pivot(index="region", columns="isoform", values="pvalue")
    eff = eff.reindex(index=regions, columns=isoforms).to_numpy(dtype=float)
    pval = pval.reindex(index=regions, columns=isoforms).to_numpy(dtype=float)

    visible = np.isfinite(eff) & np.isfinite(pval) & (pval > 0)
    neglog = np.clip(-np.log10(np.where(visible, pval, 1.0)), 0.0, 200.0)
    lo, hi = neglog[visible].min(), neglog[visible].max()
    frac = (neglog - lo) / (hi - lo) if hi > lo else np.ones_like(neglog)
    size = _DOT_MIN + frac * (_DOT_MAX - _DOT_MIN)
    sig = visible & (pval < pvalue_thresh) & (np.abs(eff) >= effect_thresh)

    bound = max(float(np.nanmax(np.abs(eff[visible]))), 1e-12)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    cmap = plt.get_cmap("RdBu_r")

    if ax is None:
        if figsize is None:
            figsize = (max(4.0, 0.4 * len(isoforms) + 2.2), max(2.6, 0.4 * len(regions) + 1.3))
        _, ax = plt.subplots(figsize=figsize)
    ys, xs = np.indices(eff.shape)
    ax.scatter(
        xs[visible], ys[visible], s=size[visible], c=cmap(norm(eff[visible])),
        edgecolor="black", linewidths=np.where(sig[visible], 0.7, 0.25), **kwargs,
    )
    ax.set_xticks(range(len(isoforms)))
    ax.set_xticklabels(truncate_labels(isoforms), rotation=45, ha="right")
    ax.set_yticks(range(len(regions)))
    ax.set_yticklabels(truncate_labels(regions))
    ax.set_xlim(-0.5, len(isoforms) - 0.5)
    ax.set_ylim(len(regions) - 0.5, -0.5)
    ax.set_xlabel("isoform")
    ax.set_ylabel("region")
    ax.set_title(title if title is not None else "region marker isoforms (DIE)")

    cbar = ax.figure.colorbar(ScalarMappable(cmap=cmap, norm=norm), ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Δπ")
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="lightgray",
               markeredgecolor="black", markersize=np.sqrt(s), label=f"{v:.1f}")
        for s, v in zip(np.quantile(size[visible], (0.25, 0.5, 0.9)),
                        np.quantile(neglog[visible], (0.25, 0.5, 0.9)), strict=False)
    ]
    ax.legend(handles=handles, title="−log10(p_adj)", loc="upper left",
              bbox_to_anchor=(1.25, 1.0), frameon=False)
    return _finalize(ax, show=show, save=save)

