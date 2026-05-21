"""Plots consuming :func:`sclr.tl.rbp_association` results.

:func:`rbp_association_dotplot` — top-N RBP associations per target,
dot size = −log10(p_adj), dot colour = correlation. Works for both
the per-module / per-feature modes and the differential mode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_fig, clean_axis


__all__ = ["rbp_association_dotplot"]


def rbp_association_dotplot(
    ldata: LongData,
    *,
    key: str = "rbp_association",
    target_id: Optional[str] = None,
    top_n: int = 20,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Figure:
    """Top-N RBPs per target ranked by significance.

    Parameters
    ----------
    key
        ``ldata.uns[key]`` payload key.
    target_id
        If given, restrict to one target (e.g. ``"module_0"`` or a
        gene_id). Otherwise show the union of top-N RBPs across all
        targets — one column per target.
    top_n
        Number of RBPs (per target) to rank.
    """
    if key not in ldata.uns:
        raise ValidationError(
            f"rbp_association_dotplot: ldata.uns has no key {key!r}."
        )
    df = ldata.uns[key]["tables"]["per_target_rbp"]
    if df.empty:
        raise ValidationError(
            "rbp_association_dotplot: empty per_target_rbp table."
        )
    if target_id is not None:
        df = df[df["target_id"].astype(str) == str(target_id)]
        if df.empty:
            raise ValidationError(
                f"rbp_association_dotplot: target_id={target_id!r} has no rows."
            )

    is_diff = "r_diff" in df.columns
    r_col = "r_diff" if is_diff else "spearman_r"
    p_col = "p_adj" if "p_adj" in df.columns else ("screen_p" if "screen_p" in df.columns else "p_value")

    # Pick top-N per target by |r|.
    pieces = []
    for tg, sub in df.groupby("target_id"):
        sub_sorted = sub.assign(abs_r=sub[r_col].abs()).sort_values("abs_r", ascending=False)
        pieces.append(sub_sorted.head(top_n))
    top = pd.concat(pieces, ignore_index=True)
    rbp_order = (
        top.assign(abs_r=top[r_col].abs())
        .groupby("rbp")["abs_r"].max()
        .sort_values(ascending=False).index.tolist()
    )
    target_order = sorted(top["target_id"].unique().tolist())

    rbp_to_y = {g: i for i, g in enumerate(rbp_order)}
    tgt_to_x = {g: i for i, g in enumerate(target_order)}

    if figsize is None:
        figsize = (max(3.5, 0.8 * len(target_order)), max(4.0, 0.25 * len(rbp_order)))
    fig, ax = plt.subplots(figsize=figsize)
    xs = [tgt_to_x[t] for t in top["target_id"]]
    ys = [rbp_to_y[r] for r in top["rbp"]]
    r_values = top[r_col].astype(float).to_numpy()
    p_values = np.clip(top[p_col].astype(float).to_numpy(), 1e-300, 1.0)
    sizes = 20 + 80 * np.clip(-np.log10(p_values) / 6.0, 0.0, 1.0)
    colors = r_values
    sc = ax.scatter(
        xs, ys, s=sizes, c=colors, cmap="RdBu_r",
        vmin=-max(abs(colors).max(), 0.5), vmax=max(abs(colors).max(), 0.5),
        edgecolor="black", linewidth=0.3,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6)
    cbar.set_label(r_col)
    ax.set_xticks(list(tgt_to_x.values()))
    ax.set_xticklabels(target_order, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(list(rbp_to_y.values()))
    ax.set_yticklabels(rbp_order, fontsize=8)
    ax.set_xlabel("target")
    ax.set_ylabel("RBP")
    ax.set_title("RBP–target association (NOT causal driver inference)")
    clean_axis(ax)
    fig.tight_layout()
    return _finalize_fig(fig, show=show, save=save)
