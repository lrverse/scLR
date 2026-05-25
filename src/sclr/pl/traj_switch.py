"""Trajectory isoform-switch visualisation.

Two complementary views of :func:`sclr.tl.traj_switch` output:

- :func:`traj_switch_curves` — per-(gene, lineage) line plot. One curve
  per transcript showing its mean within-gene proportion across
  pseudotime bins. Incumbent / challenger curves get highlighted
  styling; the inferred ``switch_point_pseudotime`` is drawn as a
  vertical dashed line. Title surfaces the BH-adjusted p-value.

- :func:`traj_switch_heatmap` — multi-gene per-lineage overview. Rows
  are top-N switched genes (by ``p_adj``); columns are pseudotime
  bins. Cell colour encodes the *challenger*'s mean within-pair
  proportion (``π_chal = challenger / (incumbent + challenger)``).
  Each row carries a tick at its ``switch_point_pseudotime``.

Both functions re-bin cells using the same quantile scheme as
:func:`sclr.tl.traj_switch` (``n_pseudotime_bins`` read from the
result payload's ``params``), so any plotted vertical marker lines up
with the cells that drove the test.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from scipy.signal import savgol_filter

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_cmap, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    truncate_labels,
)

SmoothingMethod = Literal["savgol", "none"]
LabelWith = Literal["gene_id", "gene_name"]

__all__ = ["traj_switch_curves", "traj_switch_heatmap"]


# ---------------------------------------------------------------------------
# traj_switch_curves
# ---------------------------------------------------------------------------


def traj_switch_curves(
    ldata: LongData,
    gene: str,
    *,
    key: str = "traj_switch",
    lineage: str = "all",
    n_bins: Optional[int] = None,
    smoothing: Optional[SmoothingMethod] = None,
    smoothing_window: Optional[int] = None,
    smoothing_polyorder: Optional[int] = None,
    show_scatter: bool = True,
    scatter_size: float = 6.0,
    scatter_alpha: float = 0.18,
    line_width_other: float = 1.0,
    line_width_dominant: float = 2.6,
    show_switch_point: bool = True,
    switch_point_kwargs: Optional[Mapping] = None,
    palette: PaletteSpec = "omicverse28",
    dim_other_alpha: float = 0.45,
    annotate_significance: bool = True,
    significance_thresh: float = 0.05,
    legend: bool = True,
    legend_kwargs: Optional[Mapping] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    figsize: tuple[float, float] = (6.5, 4.0),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Per-(gene, lineage) isoform-proportion curves along pseudotime.

    Parameters
    ----------
    ldata
        Container; reads ``ldata.gene.uns[key]`` (the
        :func:`sclr.tl.traj_switch` payload) for ``pseudotime_key``,
        ``lineage_key``, ``modality``, ``layer``, and the binning /
        smoothing config — and ``ldata.gene.uns[key]['results']`` for
        the per-row ``incumbent_isoform_id`` /
        ``challenger_isoform_id`` / ``switch_point_pseudotime`` /
        ``p_adj``.
    gene
        Gene ID. Must be in the results table (i.e. the gene survived
        the per-lineage filter and was tested).
    key
        Key under ``ldata.gene.uns`` (default ``"traj_switch"``).
    lineage
        Lineage label. ``"all"`` selects the single-lineage row in
        single-lineage mode. Pass the actual lineage name in
        multi-lineage mode.
    n_bins
        Override the binning resolution. ``None`` (default) inherits
        ``params['n_pseudotime_bins']`` from the result payload —
        this is the recommended setting because it guarantees the
        plotted curve uses the same cell partitioning as the
        :func:`sclr.tl.traj_switch` test, so the
        ``switch_point_pseudotime`` overlay aligns exactly.
    smoothing
        Override the smoothing method; ``None`` (default) inherits
        ``params['smoothing']`` (typically ``"savgol"``). Set
        ``"none"`` to draw raw bin means without any Savitzky-Golay
        smoothing.
    smoothing_window
        Odd integer window length for the Savitzky-Golay filter; ``None``
        inherits ``params['smoothing_window']`` (default 7). At the
        per-transcript column level the effective window is silently
        clamped down to the number of non-NaN bins available — when a
        column has fewer finite bins than the smoothing window requires,
        that column is drawn raw. This is a *best-effort* policy so
        sparsely-expressed transcripts still render; if you need
        guaranteed smoothing pick a smaller ``smoothing_window``.
    smoothing_polyorder
        Polynomial order for Savitzky-Golay; must be ``<
        smoothing_window``. ``None`` inherits
        ``params['smoothing_polyorder']`` (default 2).
    show_scatter
        Overlay per-cell raw proportions as small translucent dots
        underneath the smoothed lines.
    scatter_size, scatter_alpha
        Per-cell-dot styling.
    line_width_other, line_width_dominant
        Dominant pair (incumbent + challenger) is drawn thicker; the
        other transcripts are dimmed.
    show_switch_point, switch_point_kwargs
        Draw a vertical dashed line at
        ``switch_point_pseudotime``. ``switch_point_kwargs`` overrides
        the line style.
    palette
        Anything :func:`sclr.pl._palettes.resolve_palette` accepts.
        Default ``"omicverse28"`` gives plenty of contrast for the
        few-isoforms-per-gene case.
    dim_other_alpha
        Alpha applied to non-dominant transcript curves so the
        incumbent / challenger pair pops.
    annotate_significance
        When True and the row has ``p_adj < significance_thresh``,
        append a ``*`` to the title.
    significance_thresh
        Threshold for the ``*`` suffix.
    legend, legend_kwargs
        Show/customise the transcript legend.
    title, xlabel, ylabel
        Auto-derived when ``None``.
    figsize, ax, show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValidationError
        Payload missing; gene not in results; lineage not in results;
        gene's transcript modality view is empty; n_bins request is
        invalid.
    """
    params, results = _fetch_payload(ldata, key=key, caller="traj_switch_curves")
    row = _select_gene_lineage_row(results, gene=gene, lineage=lineage,
                                   caller="traj_switch_curves")

    modality = params.get("modality", TRANSCRIPT)
    if modality != TRANSCRIPT:
        raise ValidationError(
            f"pl.traj_switch_curves: payload says modality={modality!r}; "
            "this plotter only supports modality='transcript'."
        )
    pseudotime_key = params["pseudotime_key"]
    lineage_key = params.get("lineage_key")
    layer = params.get("layer")
    n_bins_use = _resolve_int_override(
        "n_bins", n_bins, params.get("n_pseudotime_bins"), minimum=3,
        caller="traj_switch_curves",
    )
    smoothing_use, smoothing_window_use, smoothing_polyorder_use = (
        _resolve_smoothing_overrides(
            smoothing=smoothing,
            smoothing_window=smoothing_window,
            smoothing_polyorder=smoothing_polyorder,
            params=params,
            caller="traj_switch_curves",
        )
    )

    cell_mask = _resolve_lineage_cells(
        ldata, lineage_key=lineage_key, lineage=lineage,
        pseudotime_key=pseudotime_key,
    )
    if not cell_mask.any():
        raise ValidationError(
            f"pl.traj_switch_curves: lineage={lineage!r} resolved to zero "
            "cells. Check the lineage label spelling against "
            f"ldata.gene.obs[{lineage_key!r}]."
        )

    tx_ad = ldata.tx
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "pl.traj_switch_curves: transcript modality lacks var['gene_id']."
        )
    tx_in_gene = list(
        tx_ad.var_names[tx_ad.var["gene_id"].astype(str) == str(gene)]
    )
    if not tx_in_gene:
        raise ValidationError(
            f"pl.traj_switch_curves: no transcripts in mod['transcript'] "
            f"reference gene {gene!r}."
        )

    pt_all = ldata.gene.obs[pseudotime_key].to_numpy(dtype=np.float64)
    counts_block = _dense_block(tx_ad, tx_in_gene, layer=layer)

    pt_cells = pt_all[cell_mask]
    counts_cells = counts_block[cell_mask]

    # Sort cells in this lineage by pseudotime (the test did the same).
    order = np.argsort(pt_cells, kind="stable")
    pt_sorted = pt_cells[order]
    counts_sorted = counts_cells[order]

    # Per-cell within-gene proportions (NaN where the cell has zero gene total).
    gene_totals = counts_sorted.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_cell_pi = np.where(
            gene_totals[:, None] > 0,
            counts_sorted / gene_totals[:, None],
            np.nan,
        )

    # Per-bin mean proportion (cells × transcripts).
    bin_centers, bin_means = _compute_bin_means(
        pt_sorted=pt_sorted, per_cell_pi=per_cell_pi, n_bins=n_bins_use,
    )
    bin_means_smoothed = _smooth_per_column(
        bin_means,
        smoothing=smoothing_use,
        window=smoothing_window_use,
        polyorder=smoothing_polyorder_use,
    )

    # Figure
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    color_map = resolve_palette(tx_in_gene, palette)
    incumbent = str(row.get("incumbent_isoform_id"))
    challenger = str(row.get("challenger_isoform_id"))
    dominant_set = {incumbent, challenger} if row.get("is_switched", False) else {incumbent}

    # Raw per-cell scatter (drawn first so lines overlay).
    if show_scatter:
        for j, tx_id in enumerate(tx_in_gene):
            col = per_cell_pi[:, j]
            mask = np.isfinite(col)
            if not mask.any():
                continue
            ax.scatter(
                pt_sorted[mask], col[mask],
                s=scatter_size, alpha=scatter_alpha,
                color=color_map[tx_id],
                edgecolors="none", rasterized=True,
                zorder=1,
            )

    # Smoothed per-bin curves.
    for j, tx_id in enumerate(tx_in_gene):
        is_dominant = tx_id in dominant_set
        ax.plot(
            bin_centers, bin_means_smoothed[:, j],
            color=color_map[tx_id],
            linewidth=line_width_dominant if is_dominant else line_width_other,
            alpha=1.0 if is_dominant else dim_other_alpha,
            label=tx_id,
            zorder=3 if is_dominant else 2,
        )

    # Switch-point vertical line.
    if show_switch_point and row.get("is_switched", False):
        t_star = row.get("switch_point_pseudotime", np.nan)
        if isinstance(t_star, float) and np.isfinite(t_star):
            sp_kw: dict = {
                "color": "#444444", "linestyle": "--",
                "linewidth": 1.1, "alpha": 0.8, "zorder": 4,
            }
            if switch_point_kwargs:
                sp_kw.update(switch_point_kwargs)
            ax.axvline(t_star, **sp_kw)
            ymax = float(np.nanmax(bin_means_smoothed)) if np.isfinite(
                bin_means_smoothed
            ).any() else 1.0
            ax.text(
                t_star, min(0.98, ymax + 0.03),
                f"  t* ≈ {t_star:.3f}",
                fontsize=7, color="#444444",
                ha="left", va="bottom",
            )

    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(
        xlabel if xlabel is not None else f"{pseudotime_key} (pseudotime)",
        fontsize=9,
    )
    ax.set_ylabel(
        ylabel if ylabel is not None else "π (within-gene proportion)",
        fontsize=9,
    )
    ax.set_title(
        _compose_title(
            row=row, gene=gene, lineage=lineage,
            title_override=title,
            annotate_significance=annotate_significance,
            significance_thresh=significance_thresh,
        ),
        fontsize=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

    if legend:
        lkw: dict = {
            "loc": "center left", "bbox_to_anchor": (1.0, 0.5),
            "fontsize": 7, "frameon": False,
            "title": f"transcript ({len(tx_in_gene)})",
            "title_fontsize": 7,
        }
        if legend_kwargs:
            lkw.update(legend_kwargs)
        ax.legend(**lkw)

    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# traj_switch_heatmap
# ---------------------------------------------------------------------------


def traj_switch_heatmap(
    ldata: LongData,
    *,
    key: str = "traj_switch",
    lineage: str = "all",
    top_n: int = 30,
    rank_by: str = "p_adj",
    significant_only: bool = True,
    n_bins: Optional[int] = None,
    cmap: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
    label_with: LabelWith = "gene_id",
    show_switch_point: bool = True,
    switch_point_color: str = "#ffffff",
    switch_point_lw: float = 1.5,
    colorbar: bool = True,
    show_arrows: bool = True,
    arrow_fontsize: float = 6.5,
    figsize: Optional[tuple[float, float]] = None,
    fig: Optional[Figure] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Figure:
    """Multi-gene heatmap of challenger-π across pseudotime bins, per lineage.

    For each surviving (gene, lineage) row, computes the per-bin mean
    :math:`\\pi_\\mathrm{chal} = c_\\mathrm{challenger} / (c_\\mathrm{incumbent} +
    c_\\mathrm{challenger})` across all cells in the lineage, then renders
    the (genes × bins) matrix as a heatmap. Rows are the top-N switched
    genes (by ``rank_by``); a tick marks each row's ``switch_point``.

    Parameters
    ----------
    ldata
        Container with the :func:`sclr.tl.traj_switch` payload.
    key
        Key under ``ldata.gene.uns``.
    lineage
        Which lineage to render. ``"all"`` selects the single-lineage
        row in single-lineage mode; pass the actual label otherwise.
    top_n
        Number of genes to show.
    rank_by
        Column on the results table used for top-N selection. Ascending
        for ``"p_adj"`` / ``"p_value"``, descending for any other
        column (e.g. ``"delta_pi"`` to rank by effect size).
    significant_only
        When True (default), restrict to rows with ``significant ==
        True`` before ranking.
    n_bins
        Override the binning resolution; ``None`` inherits from the
        result payload's ``params``.
    cmap
        Diverging or sequential colormap. Default ``"viridis"``.
    vmin, vmax
        Colour bounds. Defaults ``(0, 1)`` — challenger π is bounded.
    label_with
        ``"gene_id"`` uses the raw gene ID; ``"gene_name"`` looks up
        ``ldata.gene.var['gene_name']`` (falling back to gene_id when
        unavailable per row).
    show_switch_point
        Draw a vertical tick at each row's ``switch_point_pseudotime``.
    switch_point_color, switch_point_lw
        Tick styling.
    colorbar
        Attach a colorbar.
    show_arrows
        Right-side annotation: ``incumbent → challenger`` per row.
    arrow_fontsize
        Font size for the right-side annotation.
    figsize, fig, show, save
        Standard finalize.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValidationError
        Payload missing; lineage absent; ``rank_by`` column absent;
        no surviving rows after filtering.
    """
    params, results = _fetch_payload(ldata, key=key, caller="traj_switch_heatmap")
    modality = params.get("modality", TRANSCRIPT)
    if modality != TRANSCRIPT:
        raise ValidationError(
            f"pl.traj_switch_heatmap: payload says modality={modality!r}; "
            "this plotter only supports modality='transcript'."
        )
    if "lineage" not in results.index.names:
        raise ValidationError(
            "pl.traj_switch_heatmap: results index has no 'lineage' level."
        )
    available_lineages = list(results.index.get_level_values("lineage").unique())
    if lineage not in available_lineages:
        raise ValidationError(
            f"pl.traj_switch_heatmap: lineage={lineage!r} not in results. "
            f"Available: {available_lineages!r}."
        )

    sub = results.xs(lineage, level="lineage", drop_level=True)
    if significant_only:
        if "significant" not in sub.columns:
            raise ValidationError(
                "pl.traj_switch_heatmap: significant_only=True but the "
                "results table lacks a 'significant' column."
            )
        sub = sub[sub["significant"].astype(bool)]
    if sub.empty:
        raise ValidationError(
            "pl.traj_switch_heatmap: no rows survive the filter "
            "(lineage selection + significant_only). Try setting "
            "significant_only=False or check that tl.traj_switch produced "
            "switched genes."
        )

    if rank_by not in sub.columns:
        raise ValidationError(
            f"pl.traj_switch_heatmap: rank_by={rank_by!r} not in results "
            f"columns; available: {list(sub.columns)[:8]}..."
        )
    if rank_by in ("p_adj", "p_value"):
        sub = sub.sort_values(rank_by, ascending=True)
    else:
        sub = sub.sort_values(rank_by, ascending=False, key=lambda s: s.abs())
    top_sub = sub.head(int(top_n))

    pseudotime_key = params["pseudotime_key"]
    lineage_key = params.get("lineage_key")
    layer = params.get("layer")
    n_bins_use = _resolve_int_override(
        "n_bins", n_bins, params.get("n_pseudotime_bins"), minimum=3,
        caller="traj_switch_heatmap",
    )
    cell_mask = _resolve_lineage_cells(
        ldata, lineage_key=lineage_key, lineage=lineage,
        pseudotime_key=pseudotime_key,
    )
    tx_ad = ldata.tx
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "pl.traj_switch_heatmap: transcript modality lacks var['gene_id']."
        )
    var_gene = tx_ad.var["gene_id"].astype(str).to_numpy()
    pt_all = ldata.gene.obs[pseudotime_key].to_numpy(dtype=np.float64)

    pt_cells = pt_all[cell_mask]
    order = np.argsort(pt_cells, kind="stable")
    pt_sorted = pt_cells[order]
    cell_indices_in_lineage = np.flatnonzero(cell_mask)[order]

    # Bin edges shared across genes — using the lineage's full pseudotime.
    bin_centers, bin_assignment = _bin_assign(
        pt_sorted=pt_sorted, n_bins=n_bins_use,
    )
    n_actual_bins = len(bin_centers)

    matrix = np.full((len(top_sub), n_actual_bins), np.nan, dtype=np.float64)
    row_labels: list[str] = []
    incumbent_ids: list[str] = []
    challenger_ids: list[str] = []
    switch_points: list[float] = []
    for r, (gene_id, row) in enumerate(top_sub.iterrows()):
        incumbent = str(row["incumbent_isoform_id"])
        challenger = str(row["challenger_isoform_id"])
        if incumbent not in tx_ad.var_names or challenger not in tx_ad.var_names:
            # Catalog drift between test and plot — skip with NaN row.
            row_labels.append(str(gene_id))
            incumbent_ids.append(incumbent)
            challenger_ids.append(challenger)
            switch_points.append(float(row.get("switch_point_pseudotime", np.nan)))
            continue
        inc_idx = int(tx_ad.var_names.get_loc(incumbent))
        chal_idx = int(tx_ad.var_names.get_loc(challenger))
        inc_block = _dense_one_column(tx_ad, inc_idx, layer=layer)
        chal_block = _dense_one_column(tx_ad, chal_idx, layer=layer)
        inc_cells = inc_block[cell_indices_in_lineage]
        chal_cells = chal_block[cell_indices_in_lineage]
        # Per-bin sums (so the test's BB intuition shows up).
        for b in range(n_actual_bins):
            mask = (bin_assignment == b)
            if not mask.any():
                continue
            inc_sum = float(inc_cells[mask].sum())
            chal_sum = float(chal_cells[mask].sum())
            denom = inc_sum + chal_sum
            if denom > 0:
                matrix[r, b] = chal_sum / denom
        row_labels.append(str(gene_id))
        incumbent_ids.append(incumbent)
        challenger_ids.append(challenger)
        switch_points.append(float(row.get("switch_point_pseudotime", np.nan)))

    display_labels = _resolve_row_labels(
        ldata, gene_ids=row_labels, label_with=label_with,
    )

    if fig is None:
        if figsize is None:
            figsize = (
                max(6.0, 0.22 * n_actual_bins + 3.5),
                max(2.8, 0.32 * len(top_sub) + 1.5),
            )
        fig, ax = plt.subplots(figsize=figsize)
    else:
        ax = fig.add_subplot(111)

    norm = Normalize(vmin=vmin, vmax=vmax)
    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap=resolve_cmap(cmap),
        norm=norm,
        interpolation="nearest",
    )

    if show_switch_point:
        # Map switch_point t* back onto the bin x-axis (linear interpolation
        # over bin_centers).
        for r, tstar in enumerate(switch_points):
            if not np.isfinite(tstar):
                continue
            x_pos = _interp_to_bin_axis(tstar, bin_centers)
            if x_pos is None:
                continue
            ax.plot(
                [x_pos, x_pos], [r - 0.4, r + 0.4],
                color=switch_point_color, linewidth=switch_point_lw,
                solid_capstyle="butt", zorder=5,
            )

    ax.set_xticks(_pick_bin_ticks(n_actual_bins))
    ax.set_xticklabels(
        [f"{bin_centers[i]:.2f}" for i in _pick_bin_ticks(n_actual_bins)],
        fontsize=7,
    )
    ax.set_yticks(range(len(top_sub)))
    ax.set_yticklabels(
        truncate_labels(display_labels, max_len=32),
        fontsize=8,
    )
    ax.set_xlabel(f"{pseudotime_key} (binned, {n_actual_bins} bins)", fontsize=8)
    ax.set_title(
        f"traj_switch — lineage={lineage!r}, top {len(top_sub)} by {rank_by}",
        fontsize=10,
    )
    ax.tick_params(axis="x", labelsize=7)

    if colorbar:
        sm = ScalarMappable(cmap=resolve_cmap(cmap), norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("π challenger", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    if show_arrows:
        # Right-side text: incumbent → challenger per row.
        right_x = n_actual_bins - 0.5
        for r, (inc, chal) in enumerate(zip(incumbent_ids, challenger_ids)):
            inc_short = truncate_labels([inc], max_len=12)[0]
            chal_short = truncate_labels([chal], max_len=12)[0]
            ax.text(
                right_x + 0.4 * max(1, n_actual_bins / 20), r,
                f"{inc_short} → {chal_short}",
                fontsize=arrow_fontsize, va="center", ha="left",
                clip_on=False,
            )

    fig.tight_layout()
    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _fetch_payload(
    ldata: LongData, *, key: str, caller: str,
) -> tuple[Mapping, pd.DataFrame]:
    """Pull ``(params, results)`` from ``ldata.gene.uns[key]``."""
    if key not in ldata.gene.uns:
        raise ValidationError(
            f"pl.{caller}: ldata.gene.uns has no key {key!r}; available: "
            f"{sorted(ldata.gene.uns)}. Run sclr.tl.traj_switch(...) first."
        )
    payload = ldata.gene.uns[key]
    if not isinstance(payload, Mapping):
        raise ValidationError(
            f"pl.{caller}: ldata.gene.uns[{key!r}] is "
            f"{type(payload).__name__}, expected dict-like."
        )
    params = payload.get("params", {})
    if "results" not in payload:
        raise ValidationError(
            f"pl.{caller}: ldata.gene.uns[{key!r}] has no 'results' table."
        )
    results = payload["results"]
    if not isinstance(results, pd.DataFrame):
        raise ValidationError(
            f"pl.{caller}: results must be a DataFrame, got "
            f"{type(results).__name__}."
        )
    return params, results


def _select_gene_lineage_row(
    results: pd.DataFrame, *, gene: str, lineage: str, caller: str,
) -> pd.Series:
    """Resolve the (gene_id, lineage) row, raising with actionable hints."""
    if "lineage" not in results.index.names:
        raise ValidationError(
            f"pl.{caller}: results index has no 'lineage' level."
        )
    available_genes = list(results.index.get_level_values("gene_id").unique())
    if gene not in available_genes:
        raise ValidationError(
            f"pl.{caller}: gene={gene!r} not in results. The gene was "
            "either skipped by tl.traj_switch (too few cells / single "
            "transcript / BB-LRT degenerate) or the gene ID is misspelt. "
            f"Available (first 8): {available_genes[:8]!r}..."
        )
    gene_slice = results.xs(gene, level="gene_id")
    available_lineages = list(gene_slice.index.unique())
    if lineage not in available_lineages:
        raise ValidationError(
            f"pl.{caller}: lineage={lineage!r} not in results. Available: "
            f"{available_lineages!r}."
        )
    row = results.loc[(gene, lineage)]
    if isinstance(row, pd.DataFrame):
        # tl.traj_switch sets (gene_id, lineage) as a unique MultiIndex,
        # so duplicates here indicate upstream corruption — fail loudly
        # rather than silently picking the first row.
        raise ValidationError(
            f"pl.{caller}: ({gene!r}, {lineage!r}) resolves to "
            f"{len(row)} rows; the results table's (gene_id, lineage) "
            "index is supposed to be unique. Did downstream code "
            "duplicate rows?"
        )
    return row


def _resolve_int_override(
    name: str, override: Optional[int], from_params: Any, *,
    minimum: int, caller: str,
) -> int:
    """Resolve ``name`` from explicit override or payload params, with floor."""
    if override is not None:
        if int(override) < minimum:
            raise ValidationError(
                f"pl.{caller}: {name}={override!r} must be ≥ {minimum}."
            )
        return int(override)
    if from_params is None:
        raise ValidationError(
            f"pl.{caller}: {name} is None and the payload's "
            f"params block has no n_pseudotime_bins entry — pass {name}= "
            "explicitly or re-run tl.traj_switch with a current version."
        )
    return int(from_params)


def _resolve_smoothing_overrides(
    *,
    smoothing: Optional[SmoothingMethod],
    smoothing_window: Optional[int],
    smoothing_polyorder: Optional[int],
    params: Mapping,
    caller: str,
) -> tuple[SmoothingMethod, int, int]:
    """Return ``(method, window, polyorder)`` honoring per-call overrides."""
    method = smoothing if smoothing is not None else params.get("smoothing", "savgol")
    window = (
        int(smoothing_window) if smoothing_window is not None
        else int(params.get("smoothing_window", 7))
    )
    polyorder = (
        int(smoothing_polyorder) if smoothing_polyorder is not None
        else int(params.get("smoothing_polyorder", 2))
    )
    if method not in ("savgol", "none"):
        raise ValidationError(
            f"pl.{caller}: smoothing={method!r}; expected 'savgol' or 'none'."
        )
    if method == "savgol":
        if window % 2 == 0:
            raise ValidationError(
                f"pl.{caller}: smoothing_window={window} must be odd."
            )
        if window <= polyorder:
            raise ValidationError(
                f"pl.{caller}: smoothing_window={window} must be > "
                f"smoothing_polyorder={polyorder}."
            )
    return method, window, polyorder


def _resolve_lineage_cells(
    ldata: LongData, *,
    lineage_key: Optional[str], lineage: str,
    pseudotime_key: str,
) -> np.ndarray:
    """Boolean mask of cells in the requested lineage with finite pseudotime."""
    pt = ldata.gene.obs[pseudotime_key].to_numpy(dtype=np.float64)
    pt_ok = np.isfinite(pt)
    if lineage_key is None:
        if lineage != "all":
            raise ValidationError(
                f"pl.traj_switch_*: payload has no lineage_key (single-lineage "
                f"mode); lineage must be 'all', got {lineage!r}."
            )
        return pt_ok
    if lineage_key not in ldata.gene.obs.columns:
        raise ValidationError(
            f"pl.traj_switch_*: lineage_key={lineage_key!r} from payload not "
            "in current ldata.gene.obs. Did you mutate obs after running "
            "tl.traj_switch?"
        )
    lin_col = ldata.gene.obs[lineage_key].astype(object)
    lin_str = np.where(
        lin_col.isna().to_numpy(), "", lin_col.astype(str).to_numpy(),
    )
    return (lin_str == lineage) & pt_ok


def _dense_block(tx_ad, tx_in_gene: list[str], *, layer: Optional[str]) -> np.ndarray:
    """``cells × len(tx_in_gene)`` dense float64 from .X or named layer."""
    if layer is None:
        X = tx_ad[:, tx_in_gene].X
    else:
        idx = [tx_ad.var_names.get_loc(t) for t in tx_in_gene]
        L = tx_ad.layers[layer]
        X = L[:, idx]
    arr = X.toarray() if sp.issparse(X) else np.asarray(X)
    return arr.astype(np.float64, copy=False)


def _dense_one_column(tx_ad, j: int, *, layer: Optional[str]) -> np.ndarray:
    """Return one transcript column as a dense float64 1D array."""
    if layer is None:
        col = tx_ad.X[:, j]
    else:
        col = tx_ad.layers[layer][:, j]
    arr = col.toarray().ravel() if sp.issparse(col) else np.asarray(col).ravel()
    return arr.astype(np.float64, copy=False)


def _compute_bin_means(
    *,
    pt_sorted: np.ndarray, per_cell_pi: np.ndarray, n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantile-binned per-transcript mean proportions.

    Returns
    -------
    bin_centers : ``(n_actual_bins,)`` mean pseudotime per non-empty bin.
    bin_means   : ``(n_actual_bins, n_transcripts)`` column-wise NaN-mean.
    """
    bin_centers_full, bin_assignment = _bin_assign(
        pt_sorted=pt_sorted, n_bins=n_bins,
    )
    n_actual_bins = len(bin_centers_full)
    n_tx = per_cell_pi.shape[1]
    bin_means = np.full((n_actual_bins, n_tx), np.nan, dtype=np.float64)
    keep_bins = np.zeros(n_actual_bins, dtype=bool)
    for b in range(n_actual_bins):
        mask = (bin_assignment == b)
        if not mask.any():
            continue
        with np.errstate(invalid="ignore"):
            bin_means[b] = np.nanmean(per_cell_pi[mask], axis=0)
        keep_bins[b] = True
    return bin_centers_full[keep_bins], bin_means[keep_bins]


def _bin_assign(
    *, pt_sorted: np.ndarray, n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantile-bin assignment shared by curves & heatmap.

    Returns
    -------
    bin_centers
        ``(n_actual_bins,)`` mean pseudotime per non-empty bin (after
        deduplicating collapsed quantile edges).
    bin_assignment
        ``(n_cells,)`` bin index per cell, in the order of ``pt_sorted``.
    """
    edges = np.quantile(pt_sorted, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    n_actual_bins = len(edges) - 1
    if n_actual_bins < 1:
        # Pseudotime is degenerate (all the same value). Single bin.
        return (
            np.asarray([float(pt_sorted[0])], dtype=np.float64),
            np.zeros_like(pt_sorted, dtype=np.int64),
        )
    bin_assignment = np.searchsorted(edges[1:-1], pt_sorted, side="right")
    centers = np.empty(n_actual_bins, dtype=np.float64)
    for b in range(n_actual_bins):
        mask = (bin_assignment == b)
        if mask.any():
            centers[b] = float(pt_sorted[mask].mean())
        else:
            centers[b] = 0.5 * (edges[b] + edges[b + 1])
    return centers, bin_assignment


def _smooth_per_column(
    bin_means: np.ndarray,
    *,
    smoothing: SmoothingMethod,
    window: int,
    polyorder: int,
) -> np.ndarray:
    """Savitzky-Golay-smooth each transcript column, NaN-aware.

    When ``smoothing != "savgol"`` the input is returned unchanged.
    Otherwise the smoothing window is silently clamped to the number of
    rows (and forced odd); when the per-column count of finite values is
    still below the effective window, that column is returned raw —
    documented best-effort behaviour for sparsely-expressed transcripts
    (see :func:`traj_switch_curves` docstring).
    """
    if smoothing != "savgol":
        return bin_means
    n_bins = bin_means.shape[0]
    effective_window = min(window, n_bins)
    if effective_window % 2 == 0:
        effective_window -= 1
    if effective_window <= polyorder or effective_window < 3:
        return bin_means
    out = np.empty_like(bin_means)
    for j in range(bin_means.shape[1]):
        col = bin_means[:, j]
        finite_mask = np.isfinite(col)
        if int(finite_mask.sum()) < effective_window:
            out[:, j] = col
            continue
        # Smooth in-place on the finite subset; leave NaNs alone.
        smoothed = col.copy()
        smoothed[finite_mask] = savgol_filter(
            col[finite_mask],
            window_length=effective_window,
            polyorder=polyorder,
        )
        out[:, j] = smoothed
    return out


def _interp_to_bin_axis(
    t: float, bin_centers: np.ndarray,
) -> Optional[float]:
    """Linear-interp pseudotime ``t`` into the heatmap x-axis index.

    Heatmap x-axis is 0..n_bins-1 (column index). Returns the
    continuous x where ``t`` falls. Returns None when t is outside
    [bin_centers[0], bin_centers[-1]] (clamp would mis-position).
    """
    if t < bin_centers[0] or t > bin_centers[-1]:
        return None
    right = int(np.searchsorted(bin_centers, t, side="right"))
    if right == 0:
        return 0.0
    if right >= len(bin_centers):
        return float(len(bin_centers) - 1)
    left = right - 1
    span = bin_centers[right] - bin_centers[left]
    if span <= 0:
        return float(left)
    frac = (t - bin_centers[left]) / span
    return float(left + frac)


def _pick_bin_ticks(n_bins: int, max_ticks: int = 8) -> list[int]:
    """Pick at most ``max_ticks`` evenly-spaced bin indices for axis ticks."""
    if n_bins <= max_ticks:
        return list(range(n_bins))
    return [int(round(x)) for x in np.linspace(0, n_bins - 1, max_ticks)]


def _resolve_row_labels(
    ldata: LongData, *, gene_ids: list[str], label_with: LabelWith,
) -> list[str]:
    """Map gene IDs to display labels per ``label_with`` (id or name)."""
    if label_with == "gene_id":
        return list(gene_ids)
    if label_with != "gene_name":
        raise ValidationError(
            f"pl.traj_switch_heatmap: label_with={label_with!r}; expected "
            "'gene_id' or 'gene_name'."
        )
    var = ldata.gene.var
    if "gene_name" not in var.columns:
        return list(gene_ids)
    out: list[str] = []
    for gid in gene_ids:
        if gid in var.index and pd.notna(var.loc[gid, "gene_name"]):
            out.append(str(var.loc[gid, "gene_name"]))
        else:
            out.append(gid)
    return out


def _compose_title(
    *,
    row: pd.Series, gene: str, lineage: str,
    title_override: Optional[str],
    annotate_significance: bool,
    significance_thresh: float,
) -> str:
    """Build the per-(gene, lineage) curve title with optional ``*`` marker."""
    if title_override is not None:
        return title_override
    inc = row.get("incumbent_isoform_id", "?")
    chal = row.get("challenger_isoform_id", "?")
    p_adj = row.get("p_adj", float("nan"))
    base = f"{gene} | {lineage}"
    if isinstance(row.get("is_switched"), (bool, np.bool_)) and row["is_switched"]:
        sig_mark = ""
        if (
            annotate_significance
            and isinstance(p_adj, float)
            and np.isfinite(p_adj)
            and p_adj < significance_thresh
        ):
            sig_mark = " *"
        if isinstance(p_adj, float) and np.isfinite(p_adj):
            return f"{base}  ·  {inc} → {chal}  ·  p_adj = {p_adj:.2e}{sig_mark}"
        return f"{base}  ·  {inc} → {chal}{sig_mark}"
    return f"{base}  ·  no dominance flip (dominant: {inc})"
