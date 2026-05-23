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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_ax


__all__ = ["splicing_order_arrows"]


def splicing_order_arrows(
    ldata: LongData,
    gene_id: str,
    *,
    key: str = "splicing_order",
    p_threshold: float = 0.05,
    min_asymmetry: float = 0.1,
    arrow_color: str = "steelblue",
    insignificant_color: str = "lightgray",
    show_insignificant: bool = False,
    annotate_pvals: bool = False,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Per-gene arrow diagram of co-transcriptional splicing order.

    Parameters
    ----------
    ldata
        :class:`LongData` whose ``uns[key]`` carries the payload from
        :func:`sclr.bam.splicing_order`.
    gene_id
        Gene whose intron-pair order to render. Must appear in the
        results table.
    key
        ``ldata.uns`` key under which the splicing-order payload sits.
    p_threshold
        Pairs with ``p_adj >= p_threshold`` are skipped (or grayed
        out when ``show_insignificant=True``). Default 0.05.
    min_asymmetry
        Pairs with ``|order_asymmetry| < min_asymmetry`` are also
        skipped — the test can be significant on huge cohorts even
        when the effect is tiny. Default 0.1.
    arrow_color
        Colour for significant arrows.
    insignificant_color
        Colour when ``show_insignificant=True`` for sub-threshold
        pairs.
    show_insignificant
        When True, render below-threshold pairs as thin gray arrows
        so the user can see them too.
    annotate_pvals
        When True, write the ``p_adj`` next to each significant arrow.
    ax
        Existing axes; ``None`` makes a new figure.
    show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValidationError
        ``key`` not in ``ldata.uns``; ``gene_id`` not in the results;
        thresholds out of range; payload malformed.
    """
    if not (0.0 < p_threshold <= 1.0):
        raise ValidationError(
            f"splicing_order_arrows: p_threshold={p_threshold!r}; "
            "expected (0, 1]."
        )
    if not (0.0 <= min_asymmetry <= 1.0):
        raise ValidationError(
            f"splicing_order_arrows: min_asymmetry={min_asymmetry!r}; "
            "expected [0, 1]."
        )

    payload = ldata.uns.get(key)
    if payload is None:
        raise ValidationError(
            f"splicing_order_arrows: ldata.uns[{key!r}] not found. Run "
            "`sclr.bam.splicing_order(ldata, bam_paths=...)` first."
        )
    df = _extract_results(payload)
    if "gene_id" not in (df.index.names or []):
        raise ValidationError(
            f"splicing_order_arrows: results index has names "
            f"{df.index.names!r}; expected at least a 'gene_id' level."
        )
    try:
        gene_block = df.xs(gene_id, level="gene_id", drop_level=False)
    except KeyError:
        sample = list(dict.fromkeys(df.index.get_level_values("gene_id")))[:5]
        raise ValidationError(
            f"splicing_order_arrows: gene_id={gene_id!r} not in results "
            f"(sample available: {sample!r})."
        )
    if "intron_i_order" not in gene_block.columns:
        raise ValidationError(
            "splicing_order_arrows: results missing 'intron_i_order' "
            "column — payload looks malformed."
        )

    # Collect unique intron order indices for this gene.
    orders = sorted(set(
        gene_block["intron_i_order"].astype(int).tolist()
        + gene_block["intron_j_order"].astype(int).tolist()
    ))
    n = len(orders)
    if n < 2:
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 1.5))
        ax.text(0.5, 0.5, f"(only {n} intron with order for {gene_id})",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_axis_off()
        return _finalize_ax(ax, show=show, save=save)

    order_to_x = {o: float(i) for i, o in enumerate(orders)}

    if ax is None:
        _, ax = plt.subplots(figsize=(max(4.0, 0.7 * n + 2), 2.6))

    # Baseline nodes.
    ys = np.zeros(n)
    xs = np.asarray([order_to_x[o] for o in orders])
    ax.plot(xs, ys, "o-", color="black", markersize=8, linewidth=0.8, zorder=2)
    for o, x in zip(orders, xs):
        ax.text(x, -0.20, f"i{o + 1}", ha="center", va="top", fontsize=8)

    # Arrows.
    n_drawn_sig = 0
    n_drawn_insig = 0
    for (_, _, _), row in gene_block.iterrows():
        i = int(row["intron_i_order"])
        j = int(row["intron_j_order"])
        asy = float(row.get("order_asymmetry", float("nan")))
        p_adj = float(row.get("p_adj", float("nan")))
        if not np.isfinite(asy):
            continue
        is_sig = (
            np.isfinite(p_adj) and p_adj < p_threshold
            and abs(asy) >= min_asymmetry
        )
        if not is_sig and not show_insignificant:
            continue
        # Direction: positive asymmetry → i spliced first → arrow i → j.
        if asy >= 0:
            src, dst = i, j
        else:
            src, dst = j, i
        x_src = order_to_x[src]
        x_dst = order_to_x[dst]
        # Arc above the line; height scales with |asy|.
        rad = 0.4 * abs(asy)
        color = arrow_color if is_sig else insignificant_color
        linewidth = (0.8 + 2.5 * abs(asy)) if is_sig else 0.5
        alpha = (0.4 + 0.6 * abs(asy)) if is_sig else 0.4
        ax.add_patch(FancyArrowPatch(
            (x_src, 0), (x_dst, 0),
            connectionstyle=f"arc3,rad={-rad}",
            arrowstyle="-|>", mutation_scale=10 if is_sig else 6,
            color=color, linewidth=linewidth, alpha=alpha, zorder=3,
        ))
        if is_sig:
            n_drawn_sig += 1
            if annotate_pvals:
                mid_x = 0.5 * (x_src + x_dst)
                mid_y = -rad * 0.9
                ax.text(mid_x, mid_y, f"p={p_adj:.2g}",
                        ha="center", va="top", fontsize=6.5, color=color)
        else:
            n_drawn_insig += 1

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-1.0, 0.6)
    ax.set_title(
        f"{gene_id} — co-transcriptional splicing order  "
        f"(sig: {n_drawn_sig}; nonsig shown: {n_drawn_insig})",
        fontsize=9,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    return _finalize_ax(ax, show=show, save=save)


def _extract_results(payload) -> pd.DataFrame:
    if isinstance(payload, pd.DataFrame):
        return payload
    if not isinstance(payload, dict):
        raise ValidationError(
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
    raise ValidationError(
        "splicing_order_arrows: payload has no 'results' DataFrame."
    )
