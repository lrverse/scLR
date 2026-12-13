"""Per-gene intron-pair arrows, the companion of :func:`sclr.bam.splicing_order`."""

from __future__ import annotations

from pathlib import Path

import ggplot2_py as gg
import numpy as np
import pandas as pd
from ggtracks import PUB_BASE_SIZE, finalize_gg, natural_height, pack_rows, theme_tracks
from grid_py import Unit, arrow
from lrdata import LongData

from sclr._resolvers import read_uns_payload

__all__ = ["splicing_order_arrows"]

_LANE_HEIGHT = 0.12


def splicing_order_arrows(
    ldata: LongData,
    gene_id: str,
    *,
    key: str = "splicing_order",
    p_threshold: float = 0.05,
    min_asymmetry: float = 0.1,
    arrow_color: str = "steelblue",
    arrow_linewidth: float = 1.0,
    show_insignificant: bool = False,
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Draw the introns of one gene as nodes 5′→3′ with arrows for every ordered pair.

    Each arrow points from the intron that is excised to the one that stays
    retained on the same molecules (on nascent RNA: from the intron spliced
    first to the one spliced later).

    Parameters
    ----------
    ldata
        Container whose ``uns[key]`` holds a :func:`sclr.bam.splicing_order` payload.
    gene_id
        Gene whose introns are drawn.
    key
        ``uns`` key written by :func:`sclr.bam.splicing_order`.
    p_threshold, min_asymmetry
        A pair is drawn as ordered when ``p_adj < p_threshold`` and
        ``|order_asymmetry| >= min_asymmetry``.
    arrow_color
        Colour of the ordered pairs.
    show_insignificant
        Also draw the remaining pairs, faint.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    _, df = read_uns_payload(ldata, key, modality=None, producer="sclr.bam.splicing_order")
    if gene_id not in df.index.get_level_values("gene_id"):
        msg = f"gene_id={gene_id!r} not in results."
        raise ValueError(msg)
    g = df.xs(gene_id, level="gene_id")
    i = g["intron_i_order"].astype(int).to_numpy()
    j = g["intron_j_order"].astype(int).to_numpy()
    asy = g["order_asymmetry"].astype(float).to_numpy()
    p_adj = g["p_adj"].astype(float).to_numpy()
    orders = np.unique(np.concatenate([i, j]))
    if len(orders) < 2:
        msg = f"only {len(orders)} intron with an order for {gene_id!r}; need >= 2."
        raise ValueError(msg)
    x_of = pd.Series(np.arange(len(orders), dtype=float), index=orders)

    finite = np.isfinite(asy)
    sig = finite & np.isfinite(p_adj) & (p_adj < p_threshold) & (np.abs(asy) >= min_asymmetry)
    keep = sig | (finite & show_insignificant)
    src = np.where(asy >= 0, i, j)[keep]
    dst = np.where(asy >= 0, j, i)[keep]
    arrows = pd.DataFrame({"x": x_of[src].to_numpy(), "xend": x_of[dst].to_numpy(),
                           "sig": sig[keep]})
    lane = pack_rows(np.minimum(arrows["x"], arrows["xend"]),
                     np.maximum(arrows["x"], arrows["xend"]))
    arrows["y"] = arrows["yend"] = _LANE_HEIGHT * (lane + 1)
    n_lanes = int(lane.max()) + 1 if len(lane) else 1

    nodes = pd.DataFrame({"x": x_of.to_numpy(), "y": 0.0, "ylab": -0.22,
                          "label": [f"i{o + 1}" for o in orders]})
    head = pd.DataFrame({"x": [0.0, 0.0], "y": [-0.4, _LANE_HEIGHT * (n_lanes + 1) + 0.15]})
    head_style = arrow(ends="last", length=Unit(0.10, "inches"), angle=25)
    aes = gg.aes(x="x", y="y", xend="xend", yend="yend")
    p = (
        gg.ggplot()
        + gg.geom_blank(gg.aes(x="x", y="y"), data=head)
        + gg.geom_path(gg.aes(x="x", y="y"), data=nodes, colour="black", linewidth=0.8)
    )
    for mask, colour, lw in ((~arrows["sig"], "lightgray", 0.6 * arrow_linewidth), (arrows["sig"], arrow_color, arrow_linewidth)):
        if mask.any():
            p = p + gg.geom_segment(aes, data=arrows[mask], colour=colour, linewidth=lw,
                                    arrow=head_style)
    p = (
        p
        + gg.geom_point(gg.aes(x="x", y="y"), data=nodes, size=2.4, colour="black")
        + gg.geom_text(gg.aes(x="x", y="ylab", label="label"), data=nodes, size=2.4)
        + gg.labs(title=f"{gene_id} — splicing order (5'→3')", x="", y="")
        + theme_tracks(base_size)
        + gg.theme(axis_text_y=gg.element_blank(), axis_ticks_y=gg.element_blank(),
                   axis_text_x=gg.element_blank(), axis_ticks_x=gg.element_blank())
    )
    return finalize_gg(p, save=save,
                       height=natural_height(p) + max(1.1, 0.2 * n_lanes + 0.3))
