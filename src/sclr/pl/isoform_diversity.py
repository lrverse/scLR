"""Visualisations for :func:`sclr.tl.isoform_diversity`.

Two complementary views:

- :func:`isoform_diversity_violin`  — per-cluster distribution of
  per-(cell, gene) Shannon entropy. Optionally restricted to a
  specific gene or to the per-cell summary
  (``gene.obs['isoform_entropy_mean']``).
- :func:`isoform_diversity_volcano` — for the differential test in
  ``ldata.mod['gene'].uns['isoform_diversity']``: x-axis = ``delta_entropy``,
  y-axis = ``-log10(p_adj)``, one point per (gene, pair).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import _finalize_ax, ordered_categories


__all__ = ["isoform_diversity_violin", "isoform_diversity_volcano"]


def isoform_diversity_violin(
    ldata: LongData,
    *,
    groupby: str,
    gene: Optional[str] = None,
    layer: str = "isoform_entropy",
    obs_col: str = "isoform_entropy_mean",
    palette: PaletteSpec = "omicverse28",
    showmedians: bool = True,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Per-cluster violin of isoform-usage Shannon entropy.

    Parameters
    ----------
    ldata
        :class:`LongData` whose ``gene.layers[layer]`` carries the
        per-(cell, gene) entropy from :func:`sclr.tl.isoform_diversity`.
    groupby
        ``ldata.mod['gene'].obs`` column to split violins by.
    gene
        When set, restrict the violin to that single gene's column of
        the entropy layer (NaN-aware). When ``None`` (default), use
        the per-cell mean column ``obs_col``.
    layer
        Name of the entropy layer on the gene modality.
    obs_col
        Per-cell summary column (used when ``gene is None``).
    palette
        Palette spec for the per-group violin colours.
    showmedians
        Forwarded to :func:`matplotlib.axes.Axes.violinplot`.
    ax, show, save
        Standard hooks.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    if groupby not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"isoform_diversity_violin: groupby={groupby!r} not in "
            "ldata.mod['gene'].obs.columns."
        )

    if gene is None:
        if obs_col not in gene_modality(ldata).obs.columns:
            raise ValueError(
                f"isoform_diversity_violin: obs[{obs_col!r}] missing; "
                "run tl.isoform_diversity first."
            )
        values = gene_modality(ldata).obs[obs_col].to_numpy(dtype=float)
        title_suffix = "(mean across genes)"
    else:
        if layer not in gene_modality(ldata).layers:
            raise ValueError(
                f"isoform_diversity_violin: gene.layers[{layer!r}] missing; "
                "run tl.isoform_diversity first."
            )
        if gene not in gene_modality(ldata).var_names:
            raise ValueError(
                f"isoform_diversity_violin: gene={gene!r} not in "
                "ldata.mod['gene'].var_names."
            )
        g_idx = gene_modality(ldata).var_names.get_loc(gene)
        values = np.asarray(gene_modality(ldata).layers[layer][:, g_idx]).ravel()
        title_suffix = gene

    groups = gene_modality(ldata).obs[groupby].astype(str).to_numpy()
    group_labels = [
        str(g) for g in ordered_categories(gene_modality(ldata).obs[groupby])
    ]
    per_group = []
    plot_labels = []
    for g in group_labels:
        mask = (groups == g)
        v = values[mask]
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        per_group.append(v)
        plot_labels.append(g)
    if not per_group:
        if ax is None:
            _, ax = plt.subplots(figsize=(3.5, 2.5))
        ax.text(0.5, 0.5, "(no finite entropy values)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=9, color="gray")
        ax.set_axis_off()
        return _finalize_ax(ax, show=show, save=save)

    n_grp = len(plot_labels)
    if ax is None:
        _, ax = plt.subplots(
            figsize=(max(3.5, 0.36 * n_grp + 1.4), 2.8),
        )
    parts = ax.violinplot(per_group, showmedians=showmedians)
    color_map = resolve_palette(plot_labels, palette)
    for body, label in zip(parts["bodies"], plot_labels):
        body.set_facecolor(color_map[label])
        body.set_edgecolor("none")
        body.set_alpha(0.8)
    for key in ("cbars", "cmins", "cmaxes", "cmedians"):
        if key in parts:
            parts[key].set_color("#4d4d4d")
            parts[key].set_linewidth(0.7)
    ax.set_xticks(range(1, len(plot_labels) + 1))
    ax.set_xticklabels(plot_labels, rotation=45, ha="right")
    ax.set_xlabel(groupby)
    ax.set_ylabel("isoform entropy (bits)")
    ax.set_title(f"Isoform diversity — {title_suffix}")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _finalize_ax(ax, show=show, save=save)


def isoform_diversity_volcano(
    ldata: LongData,
    *,
    key: str = "isoform_diversity",
    p_threshold: float = 0.05,
    delta_threshold: float = 0.1,
    sig_color: str = "crimson",
    bg_color: str = "lightgray",
    label_top_n: int = 6,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Volcano of the per-(gene, pair) differential-entropy test.

    Each point is one ``(gene, group_a, group_b)`` triple; x =
    ``delta_entropy`` (group_b minus group_a), y =
    ``-log10(p_adj)``. Significant points (p_adj < ``p_threshold``
    AND ``|delta| >= delta_threshold``) are coloured; the top
    ``label_top_n`` are annotated.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].uns[key]`` holds an
        :func:`sclr.tl.isoform_diversity` payload from a run with
        ``groupby=`` — a run without it produces no pairs to plot.
    key
        ``uns`` key written by :func:`sclr.tl.isoform_diversity`.
    p_threshold, delta_threshold
        A point is called significant only if it clears **both**: the
        BH-adjusted p and a minimum absolute entropy shift, so a
        statistically clean but negligible change is not highlighted.
    sig_color, bg_color
        Colours for the significant and the remaining points.
    label_top_n
        Annotate this many of the most significant points.
    ax, show, save
        Standard overrides — ``ax=None`` creates a figure, ``save``
        writes it to that path.

    Returns
    -------
    Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    payload = gene_modality(ldata).uns.get(key)
    if payload is None:
        raise ValueError(
            f"isoform_diversity_volcano: gene.uns[{key!r}] not found. "
            "Run tl.isoform_diversity(groupby=...) first."
        )
    if isinstance(payload, dict):
        df = payload.get("results")
        if df is None or not isinstance(df, pd.DataFrame):
            tables = payload.get("tables", {})
            df = tables.get("results")
    else:
        df = payload
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            "isoform_diversity_volcano: payload has no 'results' DataFrame."
        )
    if df.empty:
        if ax is None:
            _, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "(no tested pairs)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=9, color="gray")
        ax.set_axis_off()
        return _finalize_ax(ax, show=show, save=save)

    delta = df["delta_entropy"].to_numpy(dtype=float)
    p_adj = df["p_adj"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        neg_log_p = -np.log10(np.clip(p_adj, 1e-300, 1.0))
    sig = (p_adj < p_threshold) & (np.abs(delta) >= delta_threshold)

    if ax is None:
        _, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.scatter(
        delta[~sig], neg_log_p[~sig],
        s=12, color=bg_color, alpha=0.6, linewidths=0,
    )
    ax.scatter(
        delta[sig], neg_log_p[sig],
        s=18, color=sig_color, alpha=0.85, linewidths=0,
    )

    # Label top hits by -log10(p_adj).
    if label_top_n > 0 and sig.any():
        sig_idx = np.where(sig)[0]
        order = np.argsort(neg_log_p[sig_idx])[::-1][:label_top_n]
        for k in sig_idx[order]:
            row = df.iloc[k]
            gene_id = row.name[0] if isinstance(row.name, tuple) else row.name
            ax.text(
                delta[k], neg_log_p[k], str(gene_id),
                fontsize=6.5, color="black",
                ha="left", va="bottom",
            )

    ax.axhline(-np.log10(p_threshold), linestyle="--",
               color="gray", linewidth=0.5)
    ax.axvline(delta_threshold, linestyle="--", color="gray", linewidth=0.5)
    ax.axvline(-delta_threshold, linestyle="--", color="gray", linewidth=0.5)
    ax.set_xlabel("Δ entropy (group_b − group_a, bits)")
    ax.set_ylabel("−log10(p_adj)")
    ax.set_title("Differential isoform diversity")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _finalize_ax(ax, show=show, save=save)
