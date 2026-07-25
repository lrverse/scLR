"""Alternative-polyadenylation plots — ``apa_volcano`` and ``apa_pie``.

Two complementary views of polyA-site usage stored in ``mod['apa']``:

- :func:`apa_volcano` — per-gene volcano of :func:`sclr.tl.apa_test`
  results. Each point is one gene's compositional shift across a
  ``(group_a, group_b)`` pair (``delta_pi`` on x, ``-log10(p_adj)`` on
  y); points are categorised on the standard 5-bucket scheme shared
  with :func:`sclr.pl.dtu_volcano`.

- :func:`apa_pie` — for a single gene, draws one pie (or donut) per
  group showing the within-gene proportion of each polyA site. Mirrors
  :func:`sclr.pl.spatial_isoform_pie` in spirit but the partition axis
  is a categorical ``groupby`` column rather than spatial coordinates.

These two functions intentionally do not duplicate volcano internals
(categorisation, colour mapping, threshold lines, label selection) —
those live in :mod:`sclr.pl._volcano` and are shared with
:func:`sclr.pl.dtu_volcano`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    get_obs_column,
    ordered_categories,
    place_labels,
    prepare_ax,
    truncate_labels,
)
from sclr.pl._volcano import (
    DEFAULT_CATEGORY_ORDER,
    LabelBy,
    attach_volcano_legend,
    categorize,
    draw_scatter_by_category,
    draw_threshold_overlay,
    neg_log10_safe,
    select_top_for_labels,
    validate_category_order,
)

__all__ = ["apa_pie", "apa_volcano"]


# ---------------------------------------------------------------------------
# apa_volcano
# ---------------------------------------------------------------------------


def apa_volcano(
    ldata: LongData,
    *,
    key: str = "apa_test",
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    pvalue_col: str = "p_adj",
    effect_col: str = "delta_pi",
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    label_top: int = 10,
    label_by: LabelBy = "combined",
    label_col: Optional[str] = None,
    label_with_site: bool = False,
    label_kwargs: Optional[Mapping] = None,
    arrow_kwargs: Optional[Mapping] = None,
    use_adjusttext: Optional[bool] = None,
    palette: PaletteSpec = "volcano5",
    category_order: Sequence[str] = DEFAULT_CATEGORY_ORDER,
    point_size: float = 12.0,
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
    figsize: tuple[float, float] = (3.4, 3.0),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Volcano plot of :func:`sclr.tl.apa_test` results for one group pair.

    The result table at ``ldata.mod['apa'].uns[key]['results']`` carries one
    row per ``(gene_id, group_a, group_b)``. Each row's ``delta_pi``
    measures the magnitude of the dominant-site shift between groups
    (signed by which group the dominant site is up in); ``top_site_id``
    records which polyA site that dominant shift is at. The volcano
    therefore plots **genes** (not sites), and labelling can optionally
    decorate each gene's label with its dominant ``top_site_id``.

    Parameters
    ----------
    ldata
        Container; reads ``ldata.mod['apa'].uns[key]['results']``.
    key
        Key under ``ldata.mod['apa'].uns`` (default ``"apa_test"``; matches the
        ``key_added`` default of :func:`sclr.tl.apa_test`).
    group_a, group_b
        The pairwise comparison to plot. If both are ``None`` and the
        result table contains exactly one pair, that pair is used.
        Otherwise both must be supplied.
    pvalue_col, effect_col
        Result-table columns used for the y- and x-axis. Defaults match
        :func:`sclr.tl.apa_test`'s output (``"p_adj"`` and
        ``"delta_pi"``).
    pvalue_thresh, effect_thresh
        Cutoffs used for categorisation. ``effect_thresh`` is evaluated
        as ``|delta_pi|``; a value of ``0.1`` corresponds to a 10
        percentage-point shift in the dominant polyA-site usage.
    label_top
        Number of genes to annotate with text labels (0 disables).
    label_by
        Ranking metric for label selection (``"combined"`` /
        ``"p"`` / ``"effect"`` — see :func:`sclr.pl.dtu_volcano`).
        Eligible points are those categorised as ``up`` or ``down``.
    label_col
        Column on ``ldata.mod['gene'].var`` used as the gene-label text. ``None``
        labels with the raw ``gene_id``; ``"gene_name"`` is typical.
    label_with_site
        When True, append the row's ``top_site_id`` to each gene label
        in parentheses (e.g. ``"Sox10 (polya_2)"``). Helpful for
        deciding which gene/site to drill into with :func:`apa_pie`.
        Default False.
    label_kwargs, arrow_kwargs, use_adjusttext
        Forwarded to :func:`sclr.pl._utils.place_labels`.
    palette
        Anything :func:`sclr.pl._palettes.resolve_palette` accepts.
        Default ``"volcano5"``.
    category_order
        Permutation of ``("NS", "p_only", "effect_only", "down", "up")``;
        determines z-order and legend order.
    point_size, point_alpha, point_edge_color, point_edge_width,
    scatter_kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.scatter`.
    threshold_lines, threshold_line_kwargs
        Draw dashed cutoff lines at ``±effect_thresh`` (vertical) and
        ``-log10(pvalue_thresh)`` (horizontal).
    legend, legend_kwargs
        Show/customise the category legend.
    xlabel, ylabel, title
        Auto-derived sensibly when ``None``; override freely.
    xlim, ylim
        Hard axis bounds; ``None`` defers to matplotlib autoscale.
    figsize, ax, show, save
        Standard scanpy-style finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValueError
        "apa" results missing, columns missing, group pair ambiguous /
        not found, ``category_order`` invalid, ``label_with_site=True``
        but the result table lacks ``top_site_id``.
    """
    df = _fetch_apa_results(ldata, key)
    sub, ga, gb = _select_pair(df, group_a, group_b)
    _validate_columns(sub, pvalue_col, effect_col)
    validate_category_order(category_order, caller="pl.apa_volcano")
    if label_with_site and "top_site_id" not in sub.columns:
        raise ValueError(
            "pl.apa_volcano: label_with_site=True but result table has no "
            "'top_site_id' column. Re-run tl.apa_test with a recent scLR "
            "version, or pass label_with_site=False."
        )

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
        title=title if title is not None else f"apa: {ga} vs {gb}",
        xlabel=(
            xlabel if xlabel is not None
            else f"{effect_col} ({gb} − {ga}, dominant polyA site)"
        ),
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
            caller="pl.apa_volcano",
        )
        if order.size:
            gene_ids = _row_gene_ids(sub)
            site_ids = (
                sub["top_site_id"].to_numpy() if label_with_site else None
            )
            labels = _build_labels(
                ldata,
                gene_ids[order],
                top_sites=(site_ids[order] if site_ids is not None else None),
                label_col=label_col,
            )
            place_labels(
                ax,
                eff[order], neglog_p[order], labels,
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

    ax.figure.tight_layout()
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# apa_pie
# ---------------------------------------------------------------------------


PieAggregate = Literal["sum", "mean_proportion"]


def apa_pie(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    sites: Optional[Sequence[str]] = None,
    layer: Optional[str] = None,
    top_n: int = 6,
    aggregate: PieAggregate = "sum",
    donut: bool = False,
    donut_width: float = 0.35,
    palette: PaletteSpec = "omicverse28",
    ncols: int = 3,
    annotate: bool = True,
    annotate_threshold: float = 0.05,
    annotate_format: str = "{label}\n{pct:.0%}",
    legend: bool = True,
    legend_max_label_len: int = 24,
    figsize: Optional[tuple[float, float]] = None,
    fig: Optional[Figure] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Figure:
    """Per-group pie/donut of polyA-site usage for a single gene.

    For each unique value of ``ldata.mod['gene'].obs[groupby]``, one pie is
    drawn whose slices are the gene's polyA sites — sorted by overall
    usage, with the long tail (anything beyond ``top_n`` sites) collapsed
    into an ``"_other"`` slice. Colours are stable across panels so the
    same site reads the same colour in every group.

    Parameters
    ----------
    ldata
        Container; ``mod["apa"]`` must be present.
    gene
        Gene ID; selects polyA sites via ``ldata.mod['apa'].var["gene_id"]``.
    groupby
        Column on ``ldata.mod['gene'].obs`` carrying the categorical
        partitioning (cluster, region, condition, …).
    sites
        Optional explicit list of site IDs to keep (must all live in
        ``ldata.mod['apa'].var_names`` and belong to ``gene``). Overrides the
        automatic ``top_n`` selection — when given, all listed sites
        are kept and ``_other`` collapses the residual.
    layer
        Layer on ``mod['apa']`` to read counts from. ``None`` (default)
        reads ``.X``. ``"counts"`` is identical to ``None`` after the
        sicelore / SCALPEL reader. ``"proportion"`` is a per-gene
        normalised layer — useful when paired with
        ``aggregate="mean_proportion"`` (which then averages per-cell
        proportions instead of summing raw counts).
    top_n
        Cap on the number of slice colours shown. Default 6 — pies
        with more than ~8 slices become illegible. Sites beyond top-N
        are pooled into ``"_other"``. Ignored when ``sites`` is given.
    aggregate
        ``"sum"`` (default) — sum the (cell × site) counts within each
        group, then normalise to proportions. This is the "what fraction
        of reads in this group came from each site" reading.
        ``"mean_proportion"`` — per-cell within-gene proportions
        (cell-level :math:`\\pi`), then mean across cells in the group.
        Equal-weights every cell, which is the more robust answer when
        cells have wildly different total counts.
    donut
        When True, render donuts instead of pies (a centre hole of width
        ``donut_width`` × radius).
    donut_width
        Fraction of the radius the donut hole occupies. Ignored when
        ``donut=False``. Must be in ``(0, 1)``.
    palette
        Slice palette. Mapping mode (``{site_id: color}``) is honoured;
        missing keys are filled from the named default.
    ncols
        Grid width for the per-group facets.
    annotate
        When True, write each slice's percentage (and short label) on
        slices above ``annotate_threshold``.
    annotate_threshold
        Minimum slice fraction (0–1) to annotate. Default 0.05.
    annotate_format
        Format string applied per slice. Available substitutions:
        ``{label}`` (slice ID), ``{pct}`` (proportion 0–1, format with
        a ``%`` specifier), ``{count}`` (raw count under ``"sum"``;
        empty under ``"mean_proportion"``).
    legend
        Draw a single shared figure-level legend at the right.
    legend_max_label_len
        Truncate long site IDs in the legend to this many characters.
    figsize
        Override the auto-computed figure size.
    fig
        Existing :class:`~matplotlib.figure.Figure` to draw into;
        ``None`` (default) creates one.
    show, save
        Standard finalize.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        "apa" modality missing, ``groupby`` not in ``gene.obs``, ``gene``
        has no polyA sites, ``layer`` unknown, ``aggregate`` /
        ``donut_width`` invalid.
    """
    if "apa" not in ldata.mod:

        raise ValueError("pl.apa_pie requires modality 'apa'.")
    apa_ad = ldata.mod['apa']
    if "gene_id" not in apa_ad.var.columns:
        raise ValueError(
            "pl.apa_pie: mod['apa'].var has no 'gene_id' column. The "
            "SCALPEL and bam.recover_apa_from_bam readers populate it."
        )
    groups = get_obs_column(ldata, groupby, kwarg_name="groupby")
    if aggregate not in ("sum", "mean_proportion"):
        raise ValueError(
            f"pl.apa_pie: aggregate={aggregate!r}; expected 'sum' or "
            "'mean_proportion'."
        )
    if donut and not (0.0 < donut_width < 1.0):
        raise ValueError(
            f"pl.apa_pie: donut_width={donut_width!r}; expected a value in (0, 1)."
        )

    site_ids = _resolve_apa_sites(apa_ad, gene, sites)
    if not site_ids:
        raise ValueError(
            f"pl.apa_pie: gene {gene!r} has no polyA sites in mod['apa']."
        )

    counts = _dense_subset(apa_ad, site_ids, layer=layer)
    site_ids_kept, slice_labels, all_values = _collapse_to_top(
        counts=counts, site_ids=site_ids, top_n=top_n, explicit=(sites is not None),
    )

    group_labels = [str(g) for g in ordered_categories(groups)]
    per_group, per_group_counts = _aggregate_by_group(
        values=all_values, counts_block=counts, site_ids_kept=site_ids_kept,
        groups=groups.to_numpy(), group_labels=group_labels,
        aggregate=aggregate,
    )
    # `per_group_counts` mirrors `per_group` but stores integer counts when
    # aggregate=='sum' (None otherwise) — used by annotate_format's {count}.
    color_map = resolve_palette(slice_labels, palette)
    colors = [color_map[label] for label in slice_labels]

    n = len(group_labels)
    nrows = (n + ncols - 1) // ncols
    if fig is None:
        if figsize is None:
            figsize = (2.1 * ncols, 2.1 * nrows + (0.5 if legend else 0))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=figsize, squeeze=False,
        )
    else:
        axes = fig.subplots(nrows, ncols, squeeze=False)
    axes_flat = axes.ravel()

    for i, group_name in enumerate(group_labels):
        ax = axes_flat[i]
        _draw_pie(
            ax=ax,
            proportions=per_group[i],
            counts=(per_group_counts[i] if per_group_counts is not None else None),
            labels=slice_labels,
            colors=colors,
            donut=donut,
            donut_width=donut_width,
            annotate=annotate,
            annotate_threshold=annotate_threshold,
            annotate_format=annotate_format,
            title=group_name,
        )
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_axis_off()

    if legend:
        handles = [
            plt.Line2D(
                [], [], marker="o", linestyle="",
                markerfacecolor=c, markeredgecolor="white",
                markersize=6,
                label=_label_for_legend(name, legend_max_label_len),
            )
            for name, c in zip(slice_labels, colors)
        ]
        fig.legend(
            handles=handles,
            loc="center left", bbox_to_anchor=(1.0, 0.5),
            frameon=False, title="polyA site",
        )

    agg_pretty = "Σ counts" if aggregate == "sum" else "mean π̄"
    fig.suptitle(f"{gene} — apa usage by {groupby} ({agg_pretty})", fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.97 if legend else 1.0, 0.96))
    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# apa_volcano internals
# ---------------------------------------------------------------------------


def _fetch_apa_results(ldata: LongData, key: str) -> pd.DataFrame:
    """Fetch and validate ``ldata.mod['apa'].uns[key]['results']`` for plotting."""
    if "apa" not in ldata.mod:
        raise ValueError(
            "pl.apa_volcano: ldata has no mod['apa']. Build it with "
            "sclr.read_scalpel or sclr.bam.recover_apa_from_bam, then run "
            "sclr.tl.apa_test."
        )
    apa_ad = ldata.mod['apa']
    if key not in apa_ad.uns:
        raise ValueError(
            f"pl.apa_volcano: ldata.mod['apa'].uns has no key {key!r}; available: "
            f"{sorted(apa_ad.uns)}. Run sclr.tl.apa_test(...) first."
        )
    payload = apa_ad.uns[key]
    if not isinstance(payload, Mapping) or "results" not in payload:
        raise ValueError(
            f"pl.apa_volcano: ldata.mod['apa'].uns[{key!r}] does not contain a "
            f"'results' DataFrame (got {type(payload).__name__})."
        )
    df = payload["results"]
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            f"pl.apa_volcano: ldata.mod['apa'].uns[{key!r}]['results'] must be a "
            f"DataFrame, got {type(df).__name__}."
        )
    if df.empty:
        raise ValueError(
            f"pl.apa_volcano: ldata.mod['apa'].uns[{key!r}]['results'] is empty — "
            "nothing to plot. tl.apa_test may have rejected every gene "
            "(check min_reads / min_sites_per_gene)."
        )
    return df


def _select_pair(
    df: pd.DataFrame,
    group_a: Optional[str],
    group_b: Optional[str],
) -> tuple[pd.DataFrame, str, str]:
    """Return ``(subset, group_a, group_b)`` for the requested pair."""
    pair_levels = ("group_a", "group_b")
    if not all(lvl in df.index.names for lvl in pair_levels):
        raise ValueError(
            f"pl.apa_volcano: results index must have levels {pair_levels}; "
            f"got {df.index.names}."
        )
    drop_level = "gene_id" if "gene_id" in df.index.names else None
    available_pairs = (
        df.index.droplevel(drop_level).unique().tolist()
        if drop_level is not None
        else df.index.unique().tolist()
    )

    if group_a is None and group_b is None:
        if len(available_pairs) == 1:
            ga, gb = available_pairs[0]
        else:
            raise ValueError(
                f"pl.apa_volcano: multiple group pairs in results "
                f"({len(available_pairs)}); pass group_a= and group_b= "
                f"to disambiguate. Available pairs: {available_pairs[:6]}..."
            )
    elif group_a is None or group_b is None:
        raise ValueError(
            "pl.apa_volcano: pass BOTH group_a and group_b, or neither "
            "(in which case the pair is auto-detected when unique)."
        )
    else:
        ga, gb = group_a, group_b
        if (ga, gb) not in available_pairs:
            raise ValueError(
                f"pl.apa_volcano: pair ({ga!r}, {gb!r}) not in results. "
                f"Available pairs: {available_pairs[:6]}..."
            )

    sub = df.xs((ga, gb), level=("group_a", "group_b"))
    return sub, ga, gb


def _validate_columns(sub: pd.DataFrame, pvalue_col: str, effect_col: str) -> None:
    """Raise if the per-pair sub-table lacks ``pvalue_col`` or ``effect_col``."""
    missing = [c for c in (pvalue_col, effect_col) if c not in sub.columns]
    if missing:
        raise ValueError(
            f"pl.apa_volcano: result columns missing: {missing!r}; "
            f"available: {sorted(sub.columns)}."
        )


def _row_gene_ids(sub: pd.DataFrame) -> np.ndarray:
    """Return the per-row gene_id array from the per-pair "apa" sub-table."""
    if "gene_id" in sub.index.names:
        return sub.index.get_level_values("gene_id").to_numpy()
    if "gene_id" in sub.columns:
        return sub["gene_id"].to_numpy()
    raise ValueError(
        "pl.apa_volcano: result table has no gene_id column nor index level."
    )


def _build_labels(
    ldata: LongData,
    gene_ids: np.ndarray,
    *,
    top_sites: Optional[np.ndarray],
    label_col: Optional[str],
) -> list[str]:
    """Resolve gene-name text for each label, optionally appending the top site."""
    if label_col is None:
        names: list[str] = [str(g) for g in gene_ids]
    else:
        var = gene_modality(ldata).var
        if label_col not in var.columns:
            raise ValueError(
                f"pl.apa_volcano: label_col={label_col!r} not in "
                f"ldata.mod['gene'].var.columns; available: "
                f"{list(var.columns)[:8]}..."
            )
        series = var[label_col]
        names = []
        for gid in gene_ids:
            gid_s = str(gid)
            if gid_s in series.index and pd.notna(series.loc[gid_s]):
                names.append(str(series.loc[gid_s]))
            else:
                names.append(gid_s)
    if top_sites is None:
        return names
    out: list[str] = []
    for name, site in zip(names, top_sites):
        if pd.isna(site):
            out.append(name)
        else:
            out.append(f"{name} ({site})")
    return out


# ---------------------------------------------------------------------------
# apa_pie internals
# ---------------------------------------------------------------------------


def _resolve_apa_sites(
    apa_ad, gene: str, sites: Optional[Sequence[str]],
) -> list[str]:
    """Resolve which polyA-site IDs to include for ``gene``."""
    gene_col = apa_ad.var["gene_id"].astype(str)
    gene_site_ids = list(apa_ad.var_names[gene_col == str(gene)])
    if sites is None:
        return gene_site_ids
    if not gene_site_ids:
        raise ValueError(
            f"pl.apa_pie: gene {gene!r} has no polyA sites in mod['apa']."
        )
    bad = [s for s in sites if s not in apa_ad.var_names]
    if bad:
        raise ValueError(
            f"pl.apa_pie: sites not in mod['apa'].var_names: {bad!r}."
        )
    gene_set = set(gene_site_ids)
    wrong_gene = [s for s in sites if s not in gene_set]
    if wrong_gene:
        raise ValueError(
            f"pl.apa_pie: sites {wrong_gene!r} are not assigned to "
            f"gene {gene!r}."
        )
    return list(sites)


def _dense_subset(apa_ad, site_ids: list[str], *, layer: Optional[str]) -> np.ndarray:
    """``cells × len(site_ids)`` dense float64 from .X or a named layer."""
    if layer is None:
        X = apa_ad[:, site_ids].X
    else:
        if layer not in apa_ad.layers:
            raise ValueError(
                f"pl.apa_pie: layer {layer!r} not found on mod['apa']; "
                f"available: {sorted(apa_ad.layers)}."
            )
        idx = [apa_ad.var_names.get_loc(s) for s in site_ids]
        L = apa_ad.layers[layer]
        X = L[:, idx]
    arr = X.toarray() if sp.issparse(X) else np.asarray(X)
    return arr.astype(np.float64, copy=False)


def _collapse_to_top(
    *,
    counts: np.ndarray,
    site_ids: list[str],
    top_n: int,
    explicit: bool,
) -> tuple[list[str], list[str], np.ndarray]:
    """Cap to top-N sites by overall count; pool the remainder into ``_other``.

    Returns ``(site_ids_kept, slice_labels, values)`` where ``values`` has
    shape ``(n_cells, len(slice_labels))``. When ``explicit`` is True the
    user gave a sites list and we honour it exactly — only the residual
    (sites of the gene not in the list) is pooled into ``_other``.
    """
    if explicit:
        # When the user passed `sites=` we already restricted `counts` to
        # those sites. Pool nothing — the slice set equals the input.
        return list(site_ids), list(site_ids), counts

    pooled = counts.sum(axis=0)
    if top_n <= 0 or top_n >= len(site_ids):
        return list(site_ids), list(site_ids), counts

    order = np.argsort(-pooled, kind="stable")
    top_idx = order[: int(top_n)]
    rest_idx = order[int(top_n):]
    if rest_idx.size == 0:
        return list(site_ids), list(site_ids), counts
    top_counts = counts[:, top_idx]
    other_sum = counts[:, rest_idx].sum(axis=1, keepdims=True)
    all_counts = np.concatenate([top_counts, other_sum], axis=1)
    site_ids_kept = [site_ids[int(i)] for i in top_idx]
    slice_labels = site_ids_kept + ["_other"]
    return site_ids_kept, slice_labels, all_counts


def _aggregate_by_group(
    *,
    values: np.ndarray,
    counts_block: np.ndarray,
    site_ids_kept: list[str],
    groups: np.ndarray,
    group_labels: list[str],
    aggregate: PieAggregate,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Per-group proportion vector; optionally also raw count vector.

    For ``aggregate="sum"`` we return ``(proportions, counts)`` where
    counts mirrors the per-group integer-ish sums shown in annotations.
    For ``aggregate="mean_proportion"`` we return ``(proportions, None)``
    because per-cell proportions don't have a meaningful integer
    counterpart.
    """
    n_slices = values.shape[1]
    proportions = np.zeros((len(group_labels), n_slices), dtype=np.float64)
    raw_counts: Optional[np.ndarray]
    if aggregate == "sum":
        raw_counts = np.zeros((len(group_labels), n_slices), dtype=np.float64)
        for i, g in enumerate(group_labels):
            mask = (groups == g)
            if not mask.any():
                continue
            s = values[mask].sum(axis=0)
            total = float(s.sum())
            raw_counts[i] = s
            if total > 0:
                proportions[i] = s / total
    else:
        raw_counts = None
        for i, g in enumerate(group_labels):
            mask = (groups == g)
            if not mask.any():
                continue
            per_cell = values[mask]
            cell_totals = per_cell.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                cell_props = np.where(
                    cell_totals > 0, per_cell / cell_totals, np.nan,
                )
            with np.errstate(invalid="ignore"):
                mean = np.nanmean(cell_props, axis=0)
            # Re-normalise after nanmean: NaN-skipping by column can leave
            # a row that doesn't sum to 1 (different cells contribute to
            # different columns when sums are zero). We renormalise so the
            # pie always sums to 1.
            mean = np.where(np.isfinite(mean), mean, 0.0)
            s = float(mean.sum())
            if s > 0:
                proportions[i] = mean / s
    return proportions, raw_counts


def _draw_pie(
    *,
    ax: Axes,
    proportions: np.ndarray,
    counts: Optional[np.ndarray],
    labels: Sequence[str],
    colors: Sequence[str],
    donut: bool,
    donut_width: float,
    annotate: bool,
    annotate_threshold: float,
    annotate_format: str,
    title: str,
) -> None:
    """Draw one group's pie/donut panel; renders a ``"no data"`` placeholder when empty."""
    radius = 1.0
    width = (radius * donut_width) if donut else None
    # `wedgeprops` carries the donut hole; matplotlib treats width=None
    # as a full pie.
    wedge_kw: dict = {"edgecolor": "white", "linewidth": 0.6}
    if width is not None:
        wedge_kw["width"] = width
    total = float(proportions.sum())
    if total <= 0:
        ax.text(
            0.5, 0.5, "no data", ha="center", va="center",
            transform=ax.transAxes, fontsize=7, color="gray",
        )
        ax.set_axis_off()
        ax.set_title(title)
        return
    wedges, _texts = ax.pie(
        proportions,
        radius=radius,
        colors=list(colors),
        startangle=90,
        counterclock=False,
        wedgeprops=wedge_kw,
        textprops={"fontsize": 7, "color": "black"},
    )
    if annotate:
        for i, wedge in enumerate(wedges):
            frac = float(proportions[i])
            if frac < annotate_threshold:
                continue
            theta = 0.5 * (wedge.theta1 + wedge.theta2)
            r = 0.7 * radius if donut else 0.62 * radius
            x = r * np.cos(np.deg2rad(theta))
            y = r * np.sin(np.deg2rad(theta))
            ctxt = ""
            if counts is not None:
                ctxt = f"{int(round(float(counts[i])))}"
            text = annotate_format.format(
                label=str(labels[i]), pct=frac, count=ctxt,
            )
            ax.text(
                x, y, text, ha="center", va="center",
                fontsize=7, color="black",
            )
    ax.set_title(title)


def _label_for_legend(label: str, max_len: int) -> str:
    """Pretty-format ``label`` for the polyA-site legend, truncating long IDs."""
    if label == "_other":
        return "other"
    return truncate_labels([label], max_len=max_len)[0]
