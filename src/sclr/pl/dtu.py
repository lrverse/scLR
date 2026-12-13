"""Volcano plot for :func:`sclr.tl.dtu`."""

from __future__ import annotations

from pathlib import Path

from lrdata import LongData
from matplotlib.axes import Axes

from sclr.pl._utils import _finalize, prepare_ax, resolve_label_text
from sclr.pl._volcano import draw_volcano, pair_table

__all__ = ["dtu_volcano"]


def dtu_volcano(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "dtu",
    group_a: str | None = None,
    group_b: str | None = None,
    pvalue_col: str = "p_adj",
    effect_col: str = "effect_size",
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 10,
    label_col: str | None = None,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (3.4, 3.2),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Volcano plot of :func:`sclr.tl.dtu` results for one group pair.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['results']``.
    key
        ``key_added`` of the :func:`sclr.tl.dtu` run.
    group_a, group_b
        Pair to plot; both ``None`` auto-selects when the table holds one pair.
    pvalue_col, effect_col
        Result columns for the y- and x-axis.
    pvalue_thresh, effect_thresh
        Cutoffs for the five categories (``up`` / ``down`` / ``p_only`` /
        ``effect_only`` / ``NS``); ``effect_thresh`` applies to ``|effect|``.
    label_top
        Number of ``up`` / ``down`` points to label (ranked by
        ``|effect| * -log10(p)``); ``0`` disables.
    label_col
        ``mod['gene'].var`` column used as label text; ``None`` uses the id.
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
    sub, ga, gb = pair_table(
        ldata, key, modality="gene", group_a=group_a, group_b=group_b,
        pvalue_col=pvalue_col, effect_col=effect_col, producer="sclr.tl.dtu",
    )
    labels = resolve_label_text(ldata, sub.index.get_level_values("gene_id"), label_col)
    ax = prepare_ax(ax, figsize=figsize)
    draw_volcano(
        ax, sub[effect_col].to_numpy(), sub[pvalue_col].to_numpy(), labels,
        pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
        label_top=label_top, legend=legend,
        xlabel=f"{effect_col} ({gb} − {ga})", ylabel=f"−log10({pvalue_col})",
        title=title if title is not None else f"DTU: {ga} vs {gb}",
        **kwargs,
    )
    return _finalize(ax, show=show, save=save)
