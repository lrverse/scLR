"""Per-cell isoform PSI / proportion heatmap.

DESIGN §9.4. For a gene, render a heatmap where:

  - **Rows** are isoforms (top-N by total counts across cells).
  - **Columns** are cells ordered by an obs-column ``groupby``, with
    hierarchical clustering WITHIN each group.
  - **Cell values** are within-gene PSI (default) or raw counts.
  - **Top color band** carries the group label.

Optionally, only ``max_cells`` cells are shown per group (capped at the
column axis to keep the figure tractable).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import leaves_list, linkage

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import _finalize_fig, ordered_categories, truncate_labels


def isoform_heatmap_percell(
    ldata: LongData,
    gene: str,
    *,
    groupby: str,
    modality: str = TRANSCRIPT,
    transcripts: Optional[Sequence[str]] = None,
    top_n: int = 8,
    normalize: Literal["psi", "counts"] = "psi",
    cluster_within_groups: bool = True,
    max_cells_per_group: int = 200,
    cmap: str = "viridis",
    palette: PaletteSpec = "omicverse28",
    group_color_band: bool = True,
    random_state: int = 0,
    show: bool = True,
    save: str | Path | None = None,
    fig: Optional[Figure] = None,
) -> Figure:
    """Per-cell × per-isoform heatmap for a single gene.

    Parameters
    ----------
    ldata
        :class:`LongData`.
    gene
        Gene ID (used to pick isoforms via ``var["gene_id"]`` or the
        catalog).
    groupby
        Column in ``ldata.gene.obs`` partitioning the columns. Cells
        are sorted by group then (when ``cluster_within_groups``)
        hierarchically clustered within each group.
    modality
        Default ``"transcript"``.
    transcripts
        Explicit isoform list; otherwise top-N by total count.
    top_n
        Cap on isoforms shown. Default 8 — more rows produce
        unreadable tile sizes.
    normalize
        ``"psi"`` (default): per-cell within-gene proportion.
        ``"counts"`` (raw counts).
    cluster_within_groups
        Whether to hierarchically cluster cells within each group.
        Default True. Set False to keep obs order.
    max_cells_per_group
        Sample at most N cells per group to keep the column axis
        tractable. Default 200; sampling is deterministic
        (``rng.choice(..., replace=False, ...)``).
    cmap
        Colormap.
    palette
        Palette for the group color band and legend.
    group_color_band
        Top strip with one color per group.
    random_state
        Seed used only when downsampling cells within large groups.
    show, save, fig
        Standard finalize.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValidationError
        Gene has no isoforms / groupby missing / modality missing.
    """
    if modality not in ldata.mod:
        raise ValidationError(
            f"pl.isoform_heatmap_percell: modality {modality!r} not in ldata.mod."
        )
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"pl.isoform_heatmap_percell: gene.obs has no column {groupby!r}."
        )
    ad = ldata.mod[modality]
    tx_ids = _pick_isoforms(ldata, ad, gene, transcripts, top_n)
    if not tx_ids:
        raise ValidationError(
            f"pl.isoform_heatmap_percell: gene {gene!r} has no transcripts "
            f"in mod[{modality!r}]."
        )

    X = ad[:, tx_ids].X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    X = X.astype(np.float64)
    if normalize == "psi":
        rsum = X.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            M = np.where(rsum > 0, X / rsum, np.nan)
        vmin, vmax = 0.0, 1.0
        cbar_label = "Π within gene"
    elif normalize == "counts":
        M = X
        vmin = vmax = None
        cbar_label = "counts"
    else:
        raise ValidationError(
            f"pl.isoform_heatmap_percell: normalize={normalize!r}; "
            f"expected 'psi' or 'counts'."
        )

    group_series = ldata.gene.obs[groupby]
    group_order = [str(g) for g in ordered_categories(group_series)]
    labels = group_series.astype(object).astype(str).to_numpy()
    cells = np.asarray(ldata.gene.obs_names)
    ordered_col_idx, ordered_group_labels = _order_columns(
        M=M, labels=labels,
        group_order=group_order,
        cluster=cluster_within_groups,
        max_per_group=max_cells_per_group,
        random_state=random_state,
    )

    M_ordered = M[ordered_col_idx]  # rows = cells (ordered), cols = isoforms
    # Transpose so rows = isoforms, cols = cells.
    M_ordered = M_ordered.T

    if fig is None:
        height = max(2.5, 0.4 * len(tx_ids) + 1.4)
        fig = plt.figure(figsize=(10, height))
    if group_color_band:
        gs = fig.add_gridspec(
            2, 2, height_ratios=[1, 14], width_ratios=[40, 1],
            hspace=0.04, wspace=0.04,
        )
        ax_band = fig.add_subplot(gs[0, 0])
        ax_heat = fig.add_subplot(gs[1, 0], sharex=ax_band)
        ax_cb = fig.add_subplot(gs[1, 1])
        _draw_group_band(
            ax_band, ordered_group_labels,
            group_order=group_order, palette=palette,
        )
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[40, 1], wspace=0.04)
        ax_band = None
        ax_heat = fig.add_subplot(gs[0, 0])
        ax_cb = fig.add_subplot(gs[0, 1])

    im = ax_heat.imshow(
        M_ordered, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
        interpolation="nearest",
    )
    ax_heat.set_yticks(range(len(tx_ids)))
    ax_heat.set_yticklabels(tx_ids, fontsize=7)
    ax_heat.set_xticks([])
    ax_heat.set_xlabel(
        f"{len(ordered_col_idx)} cells, grouped by {groupby!r}",
        fontsize=8,
    )
    cbar = fig.colorbar(im, cax=ax_cb)
    cbar.set_label(cbar_label, fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    fig.suptitle(f"{gene} — per-cell isoform usage")
    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _pick_isoforms(
    ldata: LongData,
    ad,
    gene: str,
    transcripts: Optional[Sequence[str]],
    top_n: int,
) -> list[str]:
    """Resolve which isoforms to show: explicit > by gene_id > catalog."""
    if transcripts is not None:
        return [t for t in transcripts if t in ad.var_names][:top_n]
    if "gene_id" in ad.var.columns:
        tx_ids = list(ad.var_names[ad.var["gene_id"].astype(str) == gene])
        if not tx_ids and "catalog" in ldata.uns:
            cat = ldata.uns["catalog"]
            if gene in cat.genes.index:
                tx_ids = list(
                    cat.transcripts.index[cat.transcripts["gene_id"] == gene]
                )
                tx_ids = [t for t in tx_ids if t in ad.var_names]
        if not tx_ids:
            return []
        if len(tx_ids) <= top_n:
            return tx_ids
        # Rank by pooled count, take top-N.
        X_sub = ad[:, tx_ids].X
        X_sub = X_sub.toarray() if sp.issparse(X_sub) else np.asarray(X_sub)
        totals = X_sub.sum(axis=0)
        order = np.argsort(-totals, kind="stable")
        return [tx_ids[int(i)] for i in order[:top_n]]
    return []


def _order_columns(
    *,
    M: np.ndarray,
    labels: np.ndarray,
    group_order: list[str],
    cluster: bool,
    max_per_group: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort cells by group; cluster within each group; cap per-group size."""
    rng = np.random.default_rng(random_state)
    observed = set(pd.unique(labels))
    groups = [g for g in group_order if g in observed]
    sel_idx_all: list[np.ndarray] = []
    sel_labels_all: list[str] = []
    for g in groups:
        idx_in_group = np.flatnonzero(labels == g)
        if len(idx_in_group) > max_per_group:
            idx_in_group = rng.choice(
                idx_in_group, size=max_per_group, replace=False,
            )
        block = M[idx_in_group]
        # Replace NaN with column mean for clustering (otherwise linkage fails).
        block_clean = block.copy()
        col_mean = np.nanmean(block_clean, axis=0)
        col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
        for j in range(block_clean.shape[1]):
            mask = np.isnan(block_clean[:, j])
            block_clean[mask, j] = col_mean[j]
        row_variable = np.nanstd(block_clean, axis=1) > 0
        if cluster and len(idx_in_group) > 1 and bool(row_variable.all()):
            Z = linkage(block_clean, method="average", metric="correlation")
            order = leaves_list(Z)
        else:
            order = np.arange(len(idx_in_group))
        sel_idx_all.append(idx_in_group[order])
        sel_labels_all.extend([g] * len(idx_in_group))
    return np.concatenate(sel_idx_all), np.asarray(sel_labels_all)


def _draw_group_band(
    ax: Axes,
    labels: np.ndarray,
    *,
    group_order: list[str],
    palette: PaletteSpec,
) -> None:
    """Single-row horizontal strip colored by group label."""
    observed = set(pd.unique(labels))
    unique = [g for g in group_order if g in observed]
    color_map = resolve_palette(unique, palette)
    colors = np.asarray(
        [mcolors.to_rgba(color_map[g]) for g in labels], dtype=float,
    ).reshape(1, len(labels), 4)
    ax.imshow(colors, aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    handles = [
        Line2D(
            [0], [0], marker="s", linestyle="none",
            markerfacecolor=color_map[g], markeredgecolor="none",
            markersize=6, label=lab,
        )
        for g, lab in zip(unique, truncate_labels(unique, max_len=24))
    ]
    if handles:
        ax.legend(
            handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
            fontsize=6, frameon=False, ncol=1,
        )
