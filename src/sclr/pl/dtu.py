"""Volcano plot for differential transcript usage results.

Consumes ``ldata.mod['gene'].uns[key]['results']`` written by :func:`sclr.tl.dtu`.
The result table is multi-indexed by ``(gene_id, group_a, group_b)``;
this function plots **one pair** at a time. When the table contains
exactly one pair, ``group_a`` / ``group_b`` are auto-detected.

The volcano drawing primitives (categorization, scatter, legend,
threshold lines, label selection) live in :mod:`sclr.pl._volcano` and
are shared with :func:`sclr.pl.apa_volcano`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Optional, Sequence, Union

from matplotlib.axes import Axes

from lrdata import LongData
from sclr._resolvers import read_uns_payload
from sclr.pl._palettes import PaletteSpec
from sclr.pl._utils import (
    _finalize_ax,
    place_labels,
    prepare_ax,
    resolve_label_text,
)
from sclr.pl._volcano import (
    DEFAULT_CATEGORY_ORDER,
    LabelBy,
    attach_volcano_legend,
    categorize,
    draw_scatter_by_category,
    draw_threshold_overlay,
    neg_log10_safe,
    select_pair,
    select_top_for_labels,
    validate_category_order,
    validate_columns,
)


def dtu_volcano(
    ldata: LongData,
    *,
    key: str = "dtu",
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    pvalue_col: str = "p_adj",
    effect_col: str = "effect_size",
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 10,
    label_by: LabelBy = "combined",
    label_col: Optional[str] = None,
    label_kwargs: Optional[Mapping] = None,
    arrow_kwargs: Optional[Mapping] = None,
    use_adjusttext: Optional[bool] = True,
    palette: PaletteSpec = "volcano5",
    category_order: Sequence[str] = DEFAULT_CATEGORY_ORDER,
    point_size: float = 6.0,
    point_alpha: float = 0.7,
    point_edge_color: str = "none",
    point_edge_width: float = 0.0,
    scatter_kwargs: Optional[Mapping] = None,
    threshold_lines: bool = True,
    threshold_line_kwargs: Optional[Mapping] = None,
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (3.4, 3.2),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Volcano plot of DTU results for one ``(group_a, group_b)`` pair.

    Parameters
    ----------
    ldata
        Container; reads ``ldata.mod['gene'].uns[key]['results']``.
    key
        Key under ``ldata.mod['gene'].uns`` (default ``"dtu"``; matches the
        ``key_added`` default of :func:`sclr.tl.dtu`).
    group_a, group_b
        The pairwise comparison to plot. If both are ``None`` and the
        result table contains exactly one pair, that pair is used.
        Otherwise both must be supplied.
    pvalue_col, effect_col
        Result-table columns used for the y- and x-axis. Defaults
        match :func:`sclr.tl.dtu`'s output (``"p_adj"`` and
        ``"effect_size"``).
    pvalue_thresh, effect_thresh
        Cutoffs used for categorization (``up`` / ``down`` /
        ``effect_only`` / ``p_only`` / ``NS``). ``effect_thresh`` is
        evaluated as ``|effect|``.
    label_top
        Number of points to annotate with text labels (0 disables).
    label_by
        Ranking metric for label selection:

        - ``"combined"`` → ``|effect| * -log10(p)`` (EnhancedVolcano
          convention; balances effect-size and significance).
        - ``"p"`` → smallest p first.
        - ``"effect"`` → largest ``|effect|`` first.

        Labels are drawn only for points categorized as ``up`` or ``down``.
    label_col
        Column in ``ldata.mod['gene'].var`` used as the label text. ``None``
        (default) labels with the raw gene_id. Typical use:
        ``label_col="gene_name"``.
    label_kwargs, arrow_kwargs, use_adjusttext
        Forwarded to :func:`sclr.pl._utils.place_labels`.
    palette
        Anything :func:`sclr.pl._palettes.resolve_palette` accepts.
        Default ``"volcano5"`` is a 5-color colorblind-conscious set.
    category_order
        Order of the 5 categories. Determines z-order (later = on top)
        and legend order (legend reverses; see ``legend_kwargs`` to
        override). Must be a permutation of
        :data:`~sclr.pl._volcano.DEFAULT_CATEGORY_ORDER`.
    point_size, point_alpha, point_edge_color, point_edge_width,
    scatter_kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.
    threshold_lines, threshold_line_kwargs
        Draw dashed cutoff lines at ``±effect_thresh`` (vertical) and
        ``-log10(pvalue_thresh)`` (horizontal). ``threshold_line_kwargs``
        forwarded to :func:`sclr.pl._utils.draw_threshold_lines`.
    legend, legend_kwargs
        Show/customize the category legend.
    xlabel, ylabel, title
        Auto-derived sensibly when ``None``; override freely.
    xlim, ylim
        Hard axis bounds; ``None`` defers to matplotlib autoscale.
    figsize, ax, show, save
        Standard scanpy-style finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.

    Raises
    ------
    ValueError
        DTU results missing, columns missing, group pair ambiguous /
        not found, ``category_order`` invalid.
    """
    _, df = read_uns_payload(
        ldata, key, caller="pl.dtu_volcano", modality="gene",
        hint="Run sclr.tl.dtu(...) first.",
    )
    if df.empty:
        raise ValueError(
            f"pl.dtu_volcano: mod['gene'].uns[{key!r}]['results'] is empty — "
            "nothing to plot. tl.dtu may have rejected every gene "
            "(check min_gene_total / min_isoforms_per_gene)."
        )
    sub, ga, gb = select_pair(df, group_a, group_b, caller="pl.dtu_volcano")
    validate_columns(sub, pvalue_col, effect_col, caller="pl.dtu_volcano")
    validate_category_order(category_order, caller="pl.dtu_volcano")

    eff = sub[effect_col].to_numpy(dtype=float)
    p = sub[pvalue_col].to_numpy(dtype=float)
    neglog_p = neg_log10_safe(p)
    categories = categorize(
        eff, p, pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
    )

    ax = prepare_ax(
        ax,
        figsize=figsize,
        frameon=True,
        title=title if title is not None else f"DTU: {ga} vs {gb}",
        xlabel=xlabel if xlabel is not None else f"{effect_col} ({gb} − {ga})",
        ylabel=ylabel if ylabel is not None else f"−log10({pvalue_col})",
    )

    handles, _ = draw_scatter_by_category(
        ax=ax,
        eff=eff, neglog_p=neglog_p, categories=categories,
        palette=palette, category_order=category_order,
        point_size=point_size, point_alpha=point_alpha,
        point_edge_color=point_edge_color, point_edge_width=point_edge_width,
        scatter_kwargs=scatter_kwargs,
    )

    if threshold_lines:
        draw_threshold_overlay(
            ax=ax,
            pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
            threshold_line_kwargs=threshold_line_kwargs,
        )

    if label_top > 0:
        order = select_top_for_labels(
            eff=eff, p=p, neglog_p=neglog_p, categories=categories,
            label_top=label_top, label_by=label_by,
            caller="pl.dtu_volcano",
        )
        if order.size:
            gene_ids = (
                sub.index.get_level_values("gene_id").to_numpy()
                if "gene_id" in sub.index.names
                else sub["gene_id"].to_numpy()
            )
            labels = resolve_label_text(
                ldata, gene_ids[order], label_col, caller="pl.dtu_volcano"
            )
            place_labels(
                ax,
                eff[order], neglog_p[order], labels,
                fontsize=6,
                text_kwargs=label_kwargs,
                arrow_kwargs=arrow_kwargs,
                use_adjusttext=use_adjusttext,
            )

    if legend:
        attach_volcano_legend(ax=ax, handles=handles, legend_kwargs=legend_kwargs)

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    return _finalize_ax(ax, show=show, save=save)


