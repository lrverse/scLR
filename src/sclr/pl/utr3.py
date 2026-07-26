"""Plots consuming :func:`sclr.tl.differential_utr3_length` results.

- :func:`utr3_volcano` — volcano plot of UTR3 length differences
- :func:`utr3_distribution` — per-gene UTR3 length distribution by group
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._palettes import PaletteSpec
from sclr.pl._utils import _finalize_ax, place_labels, prepare_ax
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


__all__ = ["utr3_volcano", "utr3_distribution"]


# ---------------------------------------------------------------------------
# Volcano plot
# ---------------------------------------------------------------------------


def utr3_volcano(
    ldata: LongData,
    *,
    key: str = "differential_utr3",
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    pvalue_thresh: float = 0.05,
    effect_thresh: float = 50.0,
    label_top: int = 10,
    label_by: LabelBy = "combined",
    label_col: Optional[str] = None,
    label_kwargs: Optional[Mapping] = None,
    palette: PaletteSpec = "volcano5",
    category_order: Sequence[str] = DEFAULT_CATEGORY_ORDER,
    point_size: float = 6.0,
    point_alpha: float = 0.7,
    threshold_lines: bool = True,
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    figsize: tuple[float, float] = (3.4, 3.2),
    ax: Optional[Axes] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Volcano plot of differential 3' UTR length results.

    x = median UTR3 difference (nt), y = −log10(p_adj).

    Parameters
    ----------
    ldata
        :class:`LongData` after :func:`sclr.tl.differential_utr3_length`.
    key
        ``uns`` key on ``mod["gene"].uns``.
    group_a, group_b
        Which comparison to plot. Auto-detected when unique; required
        when multiple comparisons exist.
    pvalue_thresh
        Horizontal threshold for adjusted *p*-value.
    effect_thresh
        Minimum absolute UTR3 length difference (nt) to colour as
        ``up`` / ``down``.
    label_top
        Number of top-ranking genes to label. 0 disables.
    label_by
        ``"combined"`` — ``|effect| × −log10(p)``; ``"p"`` — smallest
        *p* first; ``"effect"`` — largest ``|effect|`` first.
    label_col
        Column in ``ldata.mod['gene'].var`` to use as label text
        (e.g. ``"gene_name"``). ``None`` uses the gene_id.
    palette
        Any spec accepted by :func:`sclr.pl._palettes.resolve_palette`.
        Default ``"volcano5"`` (colorblind-friendly).
    category_order
        Z-order of categories (later = on top). Must be a permutation of
        ``["NS", "p_only", "effect_only", "down", "up"]``.
    point_size, point_alpha
        Forwarded to :meth:`Axes.scatter`.
    threshold_lines
        Draw dashed cutoff lines at ``±effect_thresh`` (vertical) and
        ``−log10(pvalue_thresh)`` (horizontal).
    label_kwargs
        Forwarded to the per-point text labels
        (:meth:`matplotlib.axes.Axes.annotate`).
    legend
        Show the category legend.
    legend_kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.legend`; ignored when
        ``legend=False``.
    xlabel, ylabel, title
        Auto-derived when ``None``.
    figsize, ax, show, save
        Standard plot hooks.

    Returns
    -------
    Axes
    """
    results = _get_results(ldata, key, group_a, group_b)
    if results.empty:
        raise ValueError(
            "utr3_volcano: no results to plot. The differential test "
            "may have produced no testable genes."
        )
    validate_category_order(category_order, caller="pl.utr3_volcano")

    ga, gb = _resolve_pair(results)

    p = results["p_adj"].to_numpy(dtype=float)
    eff = results["delta_utr3"].to_numpy(dtype=float)
    neglog_p = neg_log10_safe(p)
    categories = categorize(
        eff, p, pvalue_thresh=pvalue_thresh, effect_thresh=effect_thresh,
    )

    ax = prepare_ax(
        ax, figsize=figsize, frameon=True,
        title=title if title is not None else f"3′ UTR length: {ga} vs {gb}",
        xlabel=xlabel if xlabel is not None else f"Δ median UTR3 (nt)  [{ga} − {gb}]",
        ylabel=ylabel if ylabel is not None else "−log₁₀(p_adj)",
    )

    handles, _ = draw_scatter_by_category(
        ax=ax, eff=eff, neglog_p=neglog_p, categories=categories,
        palette=palette, category_order=category_order,
        point_size=point_size, point_alpha=point_alpha,
        point_edge_color="none", point_edge_width=0.0,
        scatter_kwargs=None,
    )

    if threshold_lines:
        draw_threshold_overlay(
            ax=ax, pvalue_thresh=pvalue_thresh,
            effect_thresh=effect_thresh,
            threshold_line_kwargs=None,
        )

    if label_top > 0:
        order = select_top_for_labels(
            eff=eff, p=p, neglog_p=neglog_p, categories=categories,
            label_top=label_top, label_by=label_by, caller="pl.utr3_volcano",
        )
        if order.size:
            gene_ids = results.index.get_level_values("gene_id").to_numpy()
            labels = _resolve_label_text(ldata, gene_ids[order], label_col)
            place_labels(
                ax, eff[order], neglog_p[order], labels,
                fontsize=6, text_kwargs=label_kwargs,
            )

    if legend:
        attach_volcano_legend(ax=ax, handles=handles, legend_kwargs=legend_kwargs)

    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Distribution plot
# ---------------------------------------------------------------------------


def utr3_distribution(
    ldata: LongData,
    gene_id: str,
    *,
    groupby: Optional[str] = None,
    layer: str = "utr3_length",
    bins: int = 20,
    kde: bool = True,
    rug: bool = False,
    figsize: tuple[float, float] = (3.5, 2.5),
    ax: Optional[Axes] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Per-group distribution of 3' UTR lengths for a single gene.

    Parameters
    ----------
    ldata
        :class:`LongData` after :func:`sclr.pp.utr3_length_matrix`.
    gene_id
        Gene to plot.
    groupby
        Column in ``ldata.obs`` defining groups. When ``None``, plots
        a single distribution.
    layer
        UTR3 length layer. Default ``"utr3_length"``.
    bins
        Number of histogram bins.
    kde
        Overlay a Gaussian KDE curve per group.
    rug
        Add per-group rug ticks along the bottom.
    figsize
        Figure size in inches.
    ax
        Pre-existing Axes.
    show
        Call ``plt.show()``.
    save
        Path to save.

    Returns
    -------
    Axes
    """
    from scipy.stats import gaussian_kde

    from sclr._resolvers import resolve_obs_groups

    gene_ad = gene_modality(ldata)
    if layer not in gene_ad.layers:
        raise ValueError(
            f"utr3_distribution: layer {layer!r} not in gene.layers. "
            f"Run sclr.pp.utr3_length_matrix() first."
        )
    if gene_id not in gene_ad.var_names:
        raise ValueError(
            f"utr3_distribution: gene_id {gene_id!r} not in gene.var_names."
        )

    utr3_mat = gene_ad.layers[layer]
    col_idx = list(gene_ad.var_names).index(gene_id)
    vals = utr3_mat[:, col_idx]
    valid = np.isfinite(vals)

    if groupby is not None:
        # Stringify so the labels compare correctly against the string
        # group names below (int / categorical-int columns otherwise
        # yield an all-False mask).
        labels = resolve_obs_groups(ldata, groupby, modality="gene").astype(str)
        groups = sorted(labels.unique())
    else:
        labels = pd.Series("all", index=gene_ad.obs_names)
        groups = ["all"]

    # Shared color palette from pl._palettes
    from sclr.pl._palettes import NAMED_PALETTES
    colors = NAMED_PALETTES.get("default20", (
        "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
        "#e377c2", "#bcbd22", "#17becf", "#7f7f7f",
    ))

    ax = prepare_ax(ax, figsize=figsize, frameon=True)
    x_min, x_max = np.inf, -np.inf

    for gi, grp in enumerate(groups):
        mask = valid & (labels == grp).values
        if mask.sum() < 2:
            continue
        grp_vals = vals[mask]
        color = colors[gi % len(colors)]

        # Histogram
        ax.hist(
            grp_vals, bins=bins, alpha=0.35, color=color,
            label=f"{grp} (n={mask.sum()})", density=True,
        )

        # KDE
        if kde and grp_vals.std() > 0:
            x_grid = np.linspace(grp_vals.min(), grp_vals.max(), 200)
            try:
                kde_curve = gaussian_kde(grp_vals)(x_grid)
                ax.plot(x_grid, kde_curve, color=color, linewidth=1.2)
            except (np.linalg.LinAlgError, ValueError):
                pass

        # Median line
        med = np.median(grp_vals)
        ax.axvline(med, color=color, linestyle="--", linewidth=1.0, alpha=0.6)

        # Rug
        if rug:
            ax.plot(
                grp_vals, np.zeros_like(grp_vals) - ax.get_ylim()[1] * 0.02,
                "|", color=color, alpha=0.4,
            )

        x_min = min(x_min, grp_vals.min())
        x_max = max(x_max, grp_vals.max())

    # Pad x-axis
    pad = max(1, (x_max - x_min) * 0.05) if np.isfinite(x_min) else 10.0
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_xlabel("3′ UTR length (nt)")
    ax.set_ylabel("density")

    # Use gene_name from var if available
    title = gene_id
    var = gene_ad.var
    if gene_id in var.index and "gene_name" in var.columns:
        gn = var.loc[gene_id, "gene_name"]
        if pd.notna(gn):
            title = str(gn)
    ax.set_title(title, fontsize=8)

    if len(groups) > 1:
        ax.legend(fontsize=5.5, frameon=False, loc="upper right")
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_results(
    ldata: LongData,
    key: str,
    group_a: Optional[str],
    group_b: Optional[str],
) -> pd.DataFrame:
    """Extract results DataFrame for the requested comparison pair."""
    if "gene" not in ldata.mod:
        raise ValueError("utr3_volcano: LongData has no 'gene' modality.")
    uns = gene_modality(ldata).uns
    if key not in uns:
        raise ValueError(
            f"utr3_volcano: gene.uns has no key {key!r}. "
            f"Run sclr.tl.differential_utr3_length() first."
        )
    results = uns[key]["tables"]["results"]
    if results.empty:
        return results
    return results


def _resolve_pair(results: pd.DataFrame) -> tuple[str, str]:
    """Return (group_a, group_b) from a results table with one pair."""
    idx = results.index
    if "group_a" not in idx.names or "group_b" not in idx.names:
        raise ValueError("utr3_volcano: results must be indexed by (gene_id, group_a, group_b).")
    pairs = sorted(set(
        (str(a), str(b))
        for a, b in zip(
            idx.get_level_values("group_a"),
            idx.get_level_values("group_b"),
        )
    ))
    if len(pairs) > 1:
        raise ValueError(
            f"utr3_volcano: multiple comparisons found ({pairs}). "
            f"Specify group_a= and group_b=."
        )
    return pairs[0]


def _resolve_label_text(
    ldata: LongData,
    gene_ids: np.ndarray,
    label_col: Optional[str],
) -> list[str]:
    """Map gene IDs to label strings."""
    if label_col is None:
        return [str(g) for g in gene_ids]
    var = gene_modality(ldata).var
    if label_col not in var.columns:
        raise ValueError(
            f"utr3_volcano: label_col={label_col!r} not in "
            f"gene.var columns."
        )
    series = var[label_col]
    out: list[str] = []
    for gid in gene_ids:
        gid_s = str(gid)
        if gid_s in series.index and pd.notna(series.loc[gid_s]):
            out.append(str(series.loc[gid_s]))
        else:
            out.append(gid_s)
    return out
