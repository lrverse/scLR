"""Per-gene splicing-order arrow diagram.

Companion plot for :func:`sclr.bam.splicing_order`. For one gene,
draws each intron as a node along an x-axis ordered 5'→3', and a
**directed arrow** between any significantly-ordered pair (i, j)
pointing from the intron that splices **first** to the one that
splices **later**. Arrow width / opacity scale with the absolute
asymmetry; arrows below the significance threshold are suppressed.

The intent is the kind of plot you put in figure 4 of a splicing-
kinetics paper: an at-a-glance summary of "which introns of this
gene are spliced first?".
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

import ggplot2_py as gg
from grid_py import arrow as _arrow, Unit as _Unit

from lrdata import LongData
from ggtracks import finalize_gg, natural_height
from ggtracks import theme_tracks, PUB_BASE_SIZE


__all__ = ["splicing_order_arrows"]


def _pack_lanes(sig, insig):
    """Greedy interval partitioning of arrows onto the fewest lanes.

    Each arrow is placed in the lowest lane whose previous arrow's x-span ends
    before this one's begins, so only arrows that genuinely overlap in x get
    stacked. Significant and non-significant arrows share one lane pool, so
    they never overprint each other. Mutates each record's ``y``/``yend`` in
    place; returns ``(sig_df, insig_df, n_lanes)``.
    """
    items = list(sig) + list(insig)
    items.sort(key=lambda r: min(r["x"], r["xend"]))
    lanes_right: list = []
    for r in items:
        a, b = min(r["x"], r["xend"]), max(r["x"], r["xend"])
        lane = None
        for li in range(len(lanes_right)):
            if lanes_right[li] < a - 1e-9:
                lanes_right[li] = b
                lane = li
                break
        if lane is None:
            lanes_right.append(b)
            lane = len(lanes_right) - 1
        r["y"] = r["yend"] = 0.12 * (lane + 1)
    return pd.DataFrame(sig), pd.DataFrame(insig), max(len(lanes_right), 1)


def splicing_order_arrows(
    ldata: LongData,
    gene_id: str,
    *,
    key: str = "splicing_order",
    p_threshold: float = 0.05,
    min_asymmetry: float = 0.1,
    arrow_color: str = "steelblue",
    insignificant_color: str = "lightgray",
    arrow_linewidth: float = 1.0,
    arrow_alpha: float = 1.0,
    show_insignificant: bool = False,
    annotate_pvals: bool = False,
    base_size: float = PUB_BASE_SIZE,
    show: bool = True,
    save: Union[str, Path, None] = None,
):
    """Co-transcriptional splicing-order arrow diagram (Biobabel grammar).

    Introns are nodes along a 5'→3' order axis; a directed curved arrow
    (``geom_curve``) i→j means intron i tends to be spliced before j (from
    :func:`sclr.bam.splicing_order`). Significant pairs (``p_adj <
    p_threshold`` and ``|order_asymmetry| >= min_asymmetry``) are drawn in
    ``arrow_color``; below-threshold pairs are optionally shown faint.
    Returns a composable ``ggplot``.
    """
    if not (0.0 < p_threshold <= 1.0):
        raise ValueError(f"splicing_order_arrows: p_threshold={p_threshold!r}; expected (0, 1].")
    if not (0.0 <= min_asymmetry <= 1.0):
        raise ValueError(f"splicing_order_arrows: min_asymmetry={min_asymmetry!r}; expected [0, 1].")
    payload = ldata.uns.get(key)
    if payload is None:
        raise ValueError(
            f"splicing_order_arrows: ldata.uns[{key!r}] not found. Run "
            "`sclr.bam.splicing_order(ldata)` first."
        )
    df = _extract_results(payload)
    if "gene_id" not in (df.index.names or []):
        raise ValueError(
            f"splicing_order_arrows: results index names {df.index.names!r}; "
            "expected a 'gene_id' level."
        )
    try:
        gene_block = df.xs(gene_id, level="gene_id", drop_level=False)
    except KeyError:
        sample = list(dict.fromkeys(df.index.get_level_values("gene_id")))[:5]
        raise ValueError(
            f"splicing_order_arrows: gene_id={gene_id!r} not in results "
            f"(sample available: {sample!r})."
        )
    if "intron_i_order" not in gene_block.columns:
        raise ValueError(
            "splicing_order_arrows: results missing 'intron_i_order' column."
        )

    orders = sorted(set(
        gene_block["intron_i_order"].astype(int).tolist()
        + gene_block["intron_j_order"].astype(int).tolist()
    ))
    n = len(orders)
    if n < 2:
        raise ValueError(
            f"splicing_order_arrows: only {n} intron with an order for "
            f"{gene_id!r}; need >= 2 to draw arrows."
        )
    order_to_x = {o: float(i) for i, o in enumerate(orders)}

    nodes = pd.DataFrame({
        "x": [order_to_x[o] for o in orders],
        "y": [0.0] * n,
        "label": [f"i{o + 1}" for o in orders],
        "ylab": [-0.22] * n,
    })

    sig, insig = [], []
    for (_, _, _), row in gene_block.iterrows():
        i, j = int(row["intron_i_order"]), int(row["intron_j_order"])
        asy = float(row.get("order_asymmetry", float("nan")))
        p_adj = float(row.get("p_adj", float("nan")))
        if not np.isfinite(asy):
            continue
        is_sig = np.isfinite(p_adj) and p_adj < p_threshold and abs(asy) >= min_asymmetry
        if not is_sig and not show_insignificant:
            continue
        src, dst = (i, j) if asy >= 0 else (j, i)
        rec = {"x": order_to_x[src], "y": 0.0, "xend": order_to_x[dst], "yend": 0.0,
               "asy": abs(asy)}
        (sig if is_sig else insig).append(rec)
    sig_df, insig_df = pd.DataFrame(sig), pd.DataFrame(insig)

    arrow_obj = _arrow(ends="last", length=_Unit(0.10, "inches"), angle=25)
    # Pack arrows onto the fewest lanes above the baseline (only genuinely
    # overlapping arrows stack); the arrowhead at the destination node encodes
    # which intron splices first.
    sig_df, insig_df, n_lanes = _pack_lanes(sig, insig)
    top = 0.12 * (n_lanes + 1)
    head = pd.DataFrame({"x": [0.0, 0.0], "y": [-0.4, top + 0.15]})

    p = (
        gg.ggplot()
        + gg.geom_blank(gg.aes(x="x", y="y"), data=head)
        + gg.geom_path(gg.aes(x="x", y="y"), data=nodes, colour="black", linewidth=0.8)
    )
    if not insig_df.empty:
        p = p + gg.geom_segment(
            gg.aes(x="x", y="y", xend="xend", yend="yend"), data=insig_df,
            colour=insignificant_color, linewidth=arrow_linewidth * 0.6,
            alpha=arrow_alpha, arrow=arrow_obj)
    if not sig_df.empty:
        p = p + gg.geom_segment(
            gg.aes(x="x", y="y", xend="xend", yend="yend"), data=sig_df,
            colour=arrow_color, linewidth=arrow_linewidth,
            alpha=arrow_alpha, arrow=arrow_obj)
    p = (
        p
        + gg.geom_point(gg.aes(x="x", y="y"), data=nodes, size=2.4, colour="black")
        + gg.geom_text(gg.aes(x="x", y="ylab", label="label"), data=nodes, size=2.4)
        + gg.labs(title=f"{gene_id} — splicing order (5'→3')", x="", y="")
        + theme_tracks(base_size)
        + gg.theme(axis_text_y=gg.element_blank(), axis_ticks_y=gg.element_blank(),
                   axis_text_x=gg.element_blank(), axis_ticks_x=gg.element_blank())
    )
    return finalize_gg(p, show=show, save=save, height=natural_height(p) + max(1.1, 0.2 * n_lanes + 0.3))


def _extract_results(payload) -> pd.DataFrame:
    if isinstance(payload, pd.DataFrame):
        return payload
    if not isinstance(payload, dict):
        raise ValueError(
            f"splicing_order_arrows: ldata.uns payload type "
            f"{type(payload).__name__}; expected dict or DataFrame."
        )
    if "results" in payload and isinstance(payload["results"], pd.DataFrame):
        return payload["results"]
    tables = payload.get("tables", {})
    if isinstance(tables, dict) and isinstance(
        tables.get("results"), pd.DataFrame,
    ):
        return tables["results"]
    raise ValueError(
        "splicing_order_arrows: payload has no 'results' DataFrame."
    )
