"""Composed transcript-structure + per-group summary plots.

All four ``composed_*`` functions share the same layout:

  top panel:    pl.tracks(...) — transcript gene-model rows
  bottom panel: a per-group summary, columns aligned to transcripts

Group axis is whatever ``groupby`` resolves to on ``ldata.gene.obs``
(typically a cluster label). Value axis depends on the summary type:

- ``composed_heatmap``     — mean(layer) per (group, transcript)
- ``composed_dotplot``     — size = prevalence, color = mean(layer)
- ``composed_violin``      — per-transcript violins, hue = group
- ``composed_stacked_bar`` — per-group mean composition stacked across tx
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_fig,
    get_groupby_values,
    require_transcript_modality,
    resolve_transcripts_for_gene,
    truncate_labels,
)
from sclr.pl.tracks import tracks


# ---------------------------------------------------------------------------
# common building block
# ---------------------------------------------------------------------------


def _gather_per_group(
    ldata: LongData,
    gene: str,
    groupby: str,
    layer: str,
    transcripts: Optional[Sequence[str]],
) -> tuple[list[str], list, np.ndarray]:
    """Return ``(tx_ids, group_labels, M)`` where ``M`` has shape
    ``(n_groups, n_transcripts)`` and entries are per-group means of the
    chosen layer.

    The catalog often knows about more transcripts than the post-filter
    modality contains; we intersect with ``mod['transcript'].var_names``
    so the heatmap columns line up with what actually has data.
    """
    require_transcript_modality(ldata, "composed_*")
    tx_ad = ldata.tx
    catalog_tx = resolve_transcripts_for_gene(ldata, gene, transcripts)
    tx_ids = [t for t in catalog_tx if t in tx_ad.var_names]
    if not tx_ids:
        raise ValidationError(
            f"composed_*: gene {gene!r} has transcripts in the catalog but "
            f"none of them are present in the transcript modality (likely "
            f"filtered out by pp.filter_transcripts). Loosen the filter or "
            f"pass an explicit `transcripts=` list."
        )

    if layer not in tx_ad.layers:
        raise ValidationError(
            f"composed_*: layer {layer!r} not found on transcript modality; "
            f"available: {sorted(tx_ad.layers.keys())}. Run "
            f"pp.normalize_proportion(...) first."
        )
    L = tx_ad.layers[layer]
    L_dense = L.toarray() if sp.issparse(L) else np.asarray(L)

    tx_idx = [tx_ad.var_names.get_loc(t) for t in tx_ids]
    sub = L_dense[:, tx_idx]  # (n_cells, n_tx)

    groups = get_groupby_values(ldata, groupby)
    group_labels = list(pd.unique(groups))
    out = np.full((len(group_labels), len(tx_ids)), np.nan, dtype=np.float64)
    for i, g in enumerate(group_labels):
        mask = (groups == g).to_numpy()
        if mask.any():
            out[i] = sub[mask].mean(axis=0)
    return tx_ids, group_labels, out


def _gather_long(
    ldata: LongData,
    gene: str,
    groupby: str,
    layer: str,
    transcripts: Optional[Sequence[str]],
) -> tuple[list[str], pd.DataFrame]:
    """Per-cell long-form table: columns = ['transcript', 'group', 'value'].

    Used by violin / stacked-bar where we keep cell-level granularity
    rather than collapsing to group means.
    """
    require_transcript_modality(ldata, "composed_*")
    tx_ad = ldata.tx
    catalog_tx = resolve_transcripts_for_gene(ldata, gene, transcripts)
    tx_ids = [t for t in catalog_tx if t in tx_ad.var_names]
    if not tx_ids:
        raise ValidationError(
            f"composed_*: gene {gene!r} has transcripts in the catalog but "
            f"none of them are in the transcript modality."
        )
    if layer not in tx_ad.layers:
        raise ValidationError(
            f"composed_*: layer {layer!r} not found on transcript modality."
        )
    L = tx_ad.layers[layer]
    L_dense = L.toarray() if sp.issparse(L) else np.asarray(L)
    tx_idx = [tx_ad.var_names.get_loc(t) for t in tx_ids]
    sub = L_dense[:, tx_idx]
    groups = get_groupby_values(ldata, groupby).to_numpy()

    n_cells, n_tx = sub.shape
    df = pd.DataFrame({
        "transcript": np.repeat(tx_ids, n_cells),
        "group": np.tile(groups, n_tx),
        "value": sub.T.ravel(),
    })
    return tx_ids, df


# ---------------------------------------------------------------------------
# composed_heatmap (flagship)
# ---------------------------------------------------------------------------


def composed_heatmap(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    cmap: str = "viridis",
    figsize: tuple[float, float] = (8, 5),
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Transcript tracks + per-group mean-layer heatmap, vertically stacked.

    Top: :func:`pl.tracks` for ``gene``.
    Bottom: heatmap with rows = group labels, columns = transcripts;
    cell value = mean of ``ldata.tx.layers[layer]`` over the cells in
    each group.

    Returns
    -------
    fig, axes : Figure, dict
        ``axes`` keys: ``"tracks"`` and ``"heatmap"``. ``"cbar"`` if a
        colorbar was attached.
    """
    tx_ids, group_labels, M = _gather_per_group(
        ldata, gene, groupby, layer, transcripts
    )

    fig, (ax_track, ax_heat) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [max(1, len(tx_ids) * 0.3), len(group_labels) * 0.5 + 0.5]},
    )
    tracks(ldata, gene, transcripts=tx_ids, ax=ax_track, show=False)

    im = ax_heat.imshow(M, aspect="auto", cmap=cmap)
    ax_heat.set_xticks(range(len(tx_ids)))
    ax_heat.set_xticklabels(tx_ids, rotation=45, ha="right", fontsize=8)
    ax_heat.set_yticks(range(len(group_labels)))
    ax_heat.set_yticklabels(group_labels)
    ax_heat.set_xlabel("transcript")
    ax_heat.set_ylabel(groupby)
    cbar = fig.colorbar(im, ax=ax_heat, label=f"mean({layer})", fraction=0.04, pad=0.02)

    fig.tight_layout()
    _finalize_fig(fig, show=show, save=save)
    return fig, {"tracks": ax_track, "heatmap": ax_heat, "cbar": cbar.ax}


# ---------------------------------------------------------------------------
# composed_dotplot
# ---------------------------------------------------------------------------


def composed_dotplot(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    cmap: str = "viridis",
    max_dot_size: float = 200.0,
    figsize: tuple[float, float] = (8, 5),
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Tracks + dotplot. Dot size = prevalence, color = mean layer.

    Prevalence = fraction of cells in the group with ``layer > 0`` for
    that transcript.
    """
    tx_ids, group_labels, M_mean = _gather_per_group(
        ldata, gene, groupby, layer, transcripts
    )
    # also need prevalence — compute alongside
    tx_ad = ldata.tx
    L = tx_ad.layers[layer]
    L_dense = L.toarray() if sp.issparse(L) else np.asarray(L)
    tx_idx = [tx_ad.var_names.get_loc(t) for t in tx_ids]
    sub = L_dense[:, tx_idx]
    groups = get_groupby_values(ldata, groupby)
    prev = np.zeros((len(group_labels), len(tx_ids)), dtype=np.float64)
    for i, g in enumerate(group_labels):
        mask = (groups == g).to_numpy()
        if mask.any():
            prev[i] = (sub[mask] > 0).mean(axis=0)

    fig, (ax_track, ax_dot) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [max(1, len(tx_ids) * 0.3), len(group_labels) * 0.5 + 0.5]},
    )
    tracks(ldata, gene, transcripts=tx_ids, ax=ax_track, show=False)

    ys, xs = np.indices(M_mean.shape)
    sizes = (prev * max_dot_size).ravel()
    colors = M_mean.ravel()
    sc = ax_dot.scatter(
        xs.ravel(), ys.ravel(),
        s=sizes, c=colors, cmap=cmap, edgecolor="black", linewidths=0.3,
    )
    ax_dot.set_xticks(range(len(tx_ids)))
    ax_dot.set_xticklabels(tx_ids, rotation=45, ha="right", fontsize=8)
    ax_dot.set_yticks(range(len(group_labels)))
    ax_dot.set_yticklabels(group_labels)
    ax_dot.invert_yaxis()
    ax_dot.set_xlim(-0.5, len(tx_ids) - 0.5)
    ax_dot.set_ylim(len(group_labels) - 0.5, -0.5)
    ax_dot.set_xlabel("transcript")
    ax_dot.set_ylabel(groupby)
    cbar = fig.colorbar(sc, ax=ax_dot, label=f"mean({layer})", fraction=0.04, pad=0.02)

    fig.tight_layout()
    _finalize_fig(fig, show=show, save=save)
    return fig, {"tracks": ax_track, "dotplot": ax_dot, "cbar": cbar.ax}


# ---------------------------------------------------------------------------
# composed_violin
# ---------------------------------------------------------------------------


def composed_violin(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    palette: PaletteSpec = "omicverse28",
    figsize: tuple[float, float] = (10, 5),
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Tracks + side-by-side per-transcript violin (cells split by group).

    One sub-axes per transcript; within each, one violin per group label.
    """
    tx_ids, df = _gather_long(ldata, gene, groupby, layer, transcripts)
    group_labels = list(pd.unique(df["group"]))
    group_labels_str = [str(g) for g in group_labels]
    group_colors = resolve_palette(group_labels_str, palette)

    n_tx = len(tx_ids)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, n_tx, height_ratios=[1, 2])
    ax_track = fig.add_subplot(gs[0, :])
    tracks(ldata, gene, transcripts=tx_ids, ax=ax_track, show=False)

    violin_axes = []
    for j, tx_id in enumerate(tx_ids):
        ax = fig.add_subplot(gs[1, j])
        per_group = [
            df.loc[(df["transcript"] == tx_id) & (df["group"] == g), "value"].to_numpy()
            for g in group_labels
        ]
        # matplotlib's violinplot needs non-empty arrays
        per_group_plot = [v if v.size else np.zeros(1) for v in per_group]
        parts = ax.violinplot(per_group_plot, showmedians=True)
        for body, group in zip(parts["bodies"], group_labels_str):
            body.set_facecolor(group_colors[group])
            body.set_edgecolor("none")
            body.set_alpha(0.75)
        for key in ("cbars", "cmins", "cmaxes", "cmedians"):
            if key in parts:
                parts[key].set_color("#4d4d4d")
                parts[key].set_linewidth(0.7)
        ax.set_xticks(range(1, len(group_labels) + 1))
        ax.set_xticklabels(
            truncate_labels(group_labels_str, max_len=18),
            rotation=45, ha="right", fontsize=7,
        )
        ax.set_title(tx_id, fontsize=8)
        if j > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(layer)
        violin_axes.append(ax)

    fig.tight_layout()
    _finalize_fig(fig, show=show, save=save)
    return fig, {"tracks": ax_track, "violins": violin_axes}


# ---------------------------------------------------------------------------
# composed_stacked_bar
# ---------------------------------------------------------------------------


def composed_stacked_bar(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    layer: str = "proportion",
    transcripts: Optional[Sequence[str]] = None,
    cmap: Optional[str] = None,
    palette: PaletteSpec = "omicverse28",
    figsize: tuple[float, float] = (8, 5),
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Tracks + per-group stacked-bar of mean transcript composition.

    Each bar is a group; segments are transcripts; segment height = mean
    proportion of that transcript across cells in the group (renormalized
    so the bar sums to the group's gene-total mean — typically ~1 when
    fed ``layer='proportion'``).
    """
    tx_ids, group_labels, M = _gather_per_group(
        ldata, gene, groupby, layer, transcripts
    )

    fig, (ax_track, ax_bar) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [max(1, len(tx_ids) * 0.3), 3]},
    )
    tracks(ldata, gene, transcripts=tx_ids, ax=ax_track, show=False)

    color_map = resolve_palette(tx_ids, cmap if cmap is not None else palette)
    bottoms = np.zeros(len(group_labels))
    for j, tx_id in enumerate(tx_ids):
        heights = np.nan_to_num(M[:, j], nan=0.0)
        ax_bar.bar(
            range(len(group_labels)), heights, bottom=bottoms,
            color=color_map[tx_id], edgecolor="white", linewidth=0.3,
            label=tx_id,
        )
        bottoms += heights
    ax_bar.set_xticks(range(len(group_labels)))
    ax_bar.set_xticklabels(group_labels, rotation=45, ha="right")
    ax_bar.set_xlabel(groupby)
    ax_bar.set_ylabel(f"mean({layer})")
    ax_bar.legend(
        loc="center left", bbox_to_anchor=(1.0, 0.5),
        fontsize=7, frameon=False,
    )

    fig.tight_layout()
    _finalize_fig(fig, show=show, save=save)
    return fig, {"tracks": ax_track, "bar": ax_bar}
