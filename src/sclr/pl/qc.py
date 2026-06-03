"""Quality-control visualizations for :class:`~sclr.LongData`.

Metrics are read from ``ldata.mod["gene"].obs`` (populated by
:func:`sclr.pp.compute_qc`).  BAM-backed :func:`qc_read_length`
samples reads via :mod:`sclr.bam`.

All functions follow scanpy conventions: ``show=False`` returns axes,
``save="path.png"`` writes to disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lrdata import LongData
from sclr.pl._palettes import NAMED_PALETTES, PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax, _finalize_fig, clean_axis, draw_threshold_lines,
    get_groupby_values, is_categorical, prepare_ax, truncate_labels,
)

__all__ = [
    "qc_metrics_bar", "qc_read_length", "qc_scatter", "qc_summary", "qc_violin",
]

_CORE_METRICS = ("n_genes", "total_counts_gene", "pct_mito")
_EXTRA_METRICS = ("n_transcripts", "total_counts_transcript",
                   "n_junctions", "total_counts_junction", "full_length_ratio")


def _available_metrics(ldata):
    obs = ldata.mod["gene"].obs
    return [c for c in list(_CORE_METRICS) + list(_EXTRA_METRICS) if c in obs.columns]


def _resolve_metrics(ldata, metrics):
    obs = ldata.mod["gene"].obs
    if metrics is not None:
        chosen = list(metrics)
        missing = [m for m in chosen if m not in obs.columns]
        if missing:
            raise ValueError(
                f"metric(s) {missing!r} not in ldata.mod['gene'].obs.columns. "
                f"Run sclr.pp.compute_qc(ld) first."
            )
        return chosen
    auto = _available_metrics(ldata)
    if not auto:
        raise ValueError("no QC metrics found. Run sclr.pp.compute_qc(ld) first.")
    return auto


def _set_xtick_labels(ax, labels, rotation):
    truncated = truncate_labels(labels, max_len=22)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(truncated, rotation=rotation,
                       ha="right" if rotation > 0 else "center", fontsize=8)


# ---------------------------------------------------------------------------
# qc_violin
# ---------------------------------------------------------------------------


def qc_violin(
    ldata: LongData,
    *,
    metrics: Optional[Sequence[str]] = None,
    groupby: Optional[str] = None,
    palette: PaletteSpec = None,
    figsize: Optional[tuple[float, float]] = None,
    rotation: Optional[float] = None,
    stripplot: bool = True,
    jitter: float = 0.3,
    size: float = 1.5,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> list[Axes]:
    """Violin plot of per-cell QC metrics.

    When ``groupby`` has many categories, subplots stack vertically so
    labels stay readable.
    """
    chosen = _resolve_metrics(ldata, metrics)
    n_metrics = len(chosen)
    obs = ldata.mod["gene"].obs

    groups = get_groupby_values(ldata, groupby) if groupby else None
    cats = list(pd.unique(groups.dropna())) if groups is not None else []
    n_groups = len(cats)

    cmap = resolve_palette(cats, palette) if cats else {}
    plist = [cmap[c] for c in cats] if cats else None

    if rotation is None:
        rotation = 45.0 if n_groups > 4 else 0.0
    if figsize is None:
        if n_groups <= 5:
            figsize = (2.6 * n_metrics, 4.0)
        else:
            figsize = (max(7.0, n_groups * 0.32), n_metrics * 3.2)

    if n_groups > 5:
        fig, arr = plt.subplots(n_metrics, 1, figsize=figsize, squeeze=False)
        axes = [arr[i, 0] for i in range(n_metrics)]
    else:
        fig, arr = plt.subplots(1, n_metrics, figsize=figsize, squeeze=False)
        axes = list(arr[0])

    for i, metric in enumerate(chosen):
        ax = axes[i]
        col = obs[metric].dropna()
        if col.empty:
            ax.text(0.5, 0.5, f"{metric}\n(no data)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color="grey")
            clean_axis(ax)
            continue
        if groups is not None and n_groups > 0:
            df = pd.DataFrame({"value": col, "group": groups.loc[col.index].astype(str)}).dropna()
            if df.empty:
                continue
            order = [c for c in cats if c in df["group"].unique()]
            sns.violinplot(data=df, x="group", y="value", order=order, hue="group",
                           palette=plist, inner=None, linewidth=0.8, ax=ax,
                           legend=False, density_norm="width")
            if stripplot and jitter > 0:
                sns.stripplot(data=df, x="group", y="value", order=order,
                              color="black", alpha=0.3, size=size, jitter=jitter, ax=ax)
            ax.set_xlabel(groupby if groupby else "")
            _set_xtick_labels(ax, order, rotation)
        else:
            parts = ax.violinplot(col.to_numpy(), positions=[0],
                                  showmeans=True, showmedians=False)
            for b in parts["bodies"]:
                b.set_facecolor("#1f77b4"); b.set_alpha(0.6)
            if stripplot and jitter > 0:
                rng = np.random.default_rng(42)
                ax.scatter(rng.uniform(-0.18, 0.18, len(col)), col,
                           color="black", alpha=0.35, s=size * 4)
            ax.set_xticks([])
        ax.set_ylabel(metric)
        clean_axis(ax)

    fig.tight_layout()
    _finalize_fig(fig, show=show, save=save)
    return axes


# ---------------------------------------------------------------------------
# qc_scatter
# ---------------------------------------------------------------------------


def qc_scatter(
    ldata: LongData,
    *,
    x: str = "total_counts_gene",
    y: str = "n_genes",
    color: Optional[str] = None,
    groupby: Optional[str] = None,
    palette: PaletteSpec = None,
    cmap: str = "viridis",
    vlines: Sequence[float] = (),
    hlines: Sequence[float] = (),
    alpha: float = 0.45,
    size: float = 8.0,
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (6.0, 5.0),
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Scatter plot of two per-cell QC metrics.

    The primary "filter gate" view: ``total_counts_gene`` vs ``n_genes``
    coloured by ``pct_mito``, with optional threshold lines.
    """
    obs = ldata.mod["gene"].obs
    for col in (x, y):
        if col not in obs.columns:
            raise ValueError(f"{col!r} not in obs.columns.")
    ax = prepare_ax(ax, figsize=figsize, title=title or f"{y} vs {x}",
                    xlabel=x, ylabel=y)
    xv, yv = obs[x], obs[y]

    cv = None
    categorical = False
    if color is not None:
        if color not in obs.columns:
            raise ValueError(f"{color!r} not in obs.columns.")
        cv = obs[color]
        categorical = is_categorical(cv.reindex(xv.index))
    elif groupby is not None:
        cv = get_groupby_values(ldata, groupby)
        categorical = True

    if cv is not None:
        valid = xv.notna() & yv.notna() & cv.notna()
        xv, yv, cv = xv[valid], yv[valid], cv[valid]
        if categorical:
            cats = list(pd.unique(cv))
            cm = resolve_palette(cats, palette)
            for cat in cats:
                m = cv == cat
                if m.any():
                    ax.scatter(xv[m], yv[m], c=cm[cat], label=str(cat),
                               alpha=alpha, s=size, edgecolors="none", rasterized=True)
            ax.legend(title=color or groupby, fontsize=7, title_fontsize=8,
                      markerscale=0.7, loc="best")
        else:
            sc = ax.scatter(xv, yv, c=cv.astype(float), cmap=cmap,
                            alpha=alpha, s=size, edgecolors="none", rasterized=True)
            cbar = plt.colorbar(sc, ax=ax, shrink=0.72)
            cbar.set_label(color or "", fontsize=8)
            cbar.ax.tick_params(labelsize=7)
    else:
        ax.scatter(xv, yv, c="#1f77b4", alpha=alpha, s=size,
                   edgecolors="none", rasterized=True)
    if vlines or hlines:
        draw_threshold_lines(ax, vlines=vlines, hlines=hlines)
    clean_axis(ax)
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# qc_metrics_bar
# ---------------------------------------------------------------------------


def qc_metrics_bar(
    ldata: LongData,
    *,
    metrics: Optional[Sequence[str]] = None,
    groupby: str,
    palette: PaletteSpec = None,
    figsize: Optional[tuple[float, float]] = None,
    rotation: float = 45.0,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> list[Axes]:
    """Per-group mean ± sd bar chart for QC metrics."""
    chosen = _resolve_metrics(ldata, metrics)
    groups = get_groupby_values(ldata, groupby)
    cats = list(pd.unique(groups.dropna()))
    if not cats:
        raise ValueError(f"{groupby!r} has no non-NA values.")
    nm, ng = len(chosen), len(cats)
    if figsize is None:
        figsize = (max(5.0, 0.7 * ng * nm), 4.0)
    obs = ldata.mod["gene"].obs
    bar_colors = [resolve_palette(cats, palette)[c] for c in cats]
    fig, axes = plt.subplots(1, nm, figsize=figsize, squeeze=False)
    flat = list(axes[0])
    x = np.arange(ng)
    for i, metric in enumerate(chosen):
        ax = flat[i]
        means, sds = [], []
        for cat in cats:
            vals = obs.loc[groups == cat, metric].dropna()
            means.append(float(vals.mean()) if len(vals) > 0 else 0.0)
            sds.append(float(vals.std()) if len(vals) > 1 else 0.0)
        bars = ax.bar(x, means, 0.65, yerr=sds, capsize=3,
                      color=bar_colors, edgecolor="white", linewidth=0.5)
        if ng <= 12:
            for bar, mv in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{mv:.2g}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(truncate_labels(cats, max_len=14),
                           rotation=rotation, ha="right")
        ax.set_ylabel(metric); ax.set_xlabel(groupby)
        clean_axis(ax)
    fig.tight_layout()
    _finalize_fig(fig, show=show, save=save)
    return flat


# ---------------------------------------------------------------------------
# qc_read_length
# ---------------------------------------------------------------------------


def qc_read_length(
    ldata: LongData,
    *,
    n_reads: int = 200_000,
    bins: int = 80,
    min_mapq: int = 0,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    kde: bool = True,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (7.0, 3.5),
    title: Optional[str] = None,
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Read-length histogram from BAM sampling, with optional KDE overlay."""
    bams = ldata.bams
    if bams is None or len(bams) == 0:
        raise ValueError("ldata.bams is empty. Register a BAM via ldata.add_bam(...).")
    ax = prepare_ax(ax, figsize=figsize,
                    title=title or "Read length distribution",
                    xlabel="Read length (bp)", ylabel="Count")
    for ri, (_, row) in enumerate(bams.iterrows()):
        from sclr.bam._io import open_bam
        lengths = []
        with open_bam(str(row["path"]), cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            for read in bh.af:
                if read.mapping_quality >= min_mapq:
                    lengths.append(read.query_length)
                if n_reads > 0 and len(lengths) >= n_reads:
                    break
        if not lengths:
            continue
        lengths = np.asarray(lengths, dtype=np.int64)
        color = NAMED_PALETTES["default20"][ri % 20]
        label = str(row.get("sample_name", Path(row["path"]).stem))
        q99 = np.percentile(lengths, 99)
        trimmed = lengths[lengths <= q99]
        ax.hist(trimmed, bins=bins, alpha=0.45, color=color,
                label=f"{label} (n={len(lengths):,})", edgecolor="none")
        if kde and len(trimmed) >= 10:
            from scipy.stats import gaussian_kde
            kde_obj = gaussian_kde(trimmed)
            xs = np.linspace(trimmed.min(), trimmed.max(), 300)
            ky = kde_obj(xs)
            ky = ky / ky.max() * max(np.histogram(trimmed, bins=bins)[0].max(), 1)
            ax.plot(xs, ky, color=color, linewidth=1.5, alpha=0.8)
    ax.legend(fontsize=8)
    clean_axis(ax)
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# qc_summary
# ---------------------------------------------------------------------------


def qc_summary(
    ldata: LongData,
    *,
    metrics: Optional[Sequence[str]] = None,
    groupby: Optional[str] = None,
    palette: PaletteSpec = None,
    n_reads: int = 100_000,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    figsize: tuple[float, float] = (12.0, 9.0),
    show: bool = False,
    save: Union[str, Path, None] = None,
) -> Figure:
    """Four-panel QC dashboard: violin, scatter, read-length, bar."""
    chosen = _resolve_metrics(ldata, metrics)
    top = [m for m in _CORE_METRICS if m in chosen] or chosen[:2]
    has_bam = ldata.bams is not None and len(ldata.bams) > 0
    has_gb = groupby is not None and groupby in ldata.mod["gene"].obs.columns

    fig = plt.figure(figsize=figsize)
    obs = ldata.mod["gene"].obs

    # top-left: violin
    ax0 = fig.add_subplot(2, 2, 1)
    _violin_on_axes(ldata, top, groupby=groupby, palette=palette, axes=[ax0])
    ax0.set_title("Per-cell QC distributions", fontsize=10, fontweight="bold")

    # top-right: scatter
    ax1 = fig.add_subplot(2, 2, 2)
    xm = "total_counts_gene" if "total_counts_gene" in obs.columns else top[0]
    ym = "n_genes" if "n_genes" in obs.columns else top[-1]
    cm = "pct_mito" if "pct_mito" in obs.columns else groupby
    try:
        qc_scatter(ldata, x=xm, y=ym, color=cm, palette=palette, ax=ax1, show=False)
    except Exception:
        ax1.text(0.5, 0.5, "scatter unavailable", transform=ax1.transAxes,
                 ha="center", va="center", fontsize=10, color="grey")
    ax1.set_title(f"{ym} vs {xm}", fontsize=10, fontweight="bold")

    # bottom-left: read length
    ax2 = fig.add_subplot(2, 2, 3)
    if has_bam:
        try:
            qc_read_length(ldata, n_reads=n_reads, cb_tag=cb_tag, ub_tag=ub_tag,
                           ax=ax2, show=False)
        except Exception:
            ax2.text(0.5, 0.5, "read length unavailable", transform=ax2.transAxes,
                     ha="center", va="center", fontsize=10, color="grey")
    else:
        ax2.text(0.5, 0.5, "read length\n(BAM not registered)\n→ ldata.add_bam(...)",
                 transform=ax2.transAxes, ha="center", va="center",
                 fontsize=10, color="grey")
        clean_axis(ax2)

    # bottom-right: bar
    ax3 = fig.add_subplot(2, 2, 4)
    if has_gb:
        try:
            _bar_on_axes(ldata, top[:2], groupby=groupby, palette=palette, axes=[ax3])
            ax3.set_title(f"Per-{groupby} mean ± sd", fontsize=10, fontweight="bold")
        except Exception:
            ax3.text(0.5, 0.5, "bar unavailable", transform=ax3.transAxes,
                     ha="center", va="center", fontsize=10, color="grey")
    else:
        ax3.text(0.5, 0.5, "per-group summary\n(pass groupby= to enable)",
                 transform=ax3.transAxes, ha="center", va="center",
                 fontsize=10, color="grey")
        clean_axis(ax3)

    fig.tight_layout()
    return _finalize_fig(fig, show=show, save=save)


def _violin_on_axes(ldata, metrics, *, groupby, palette, axes):
    obs = ldata.mod["gene"].obs
    groups = get_groupby_values(ldata, groupby) if groupby else None
    cats = list(pd.unique(groups.dropna())) if groups is not None else []
    plist = [resolve_palette(cats, palette)[c] for c in cats] if cats else None
    for i, metric in enumerate(metrics):
        if i >= len(axes):
            break
        ax = axes[i]
        col = obs[metric].dropna()
        if col.empty:
            continue
        if groups is not None and cats:
            df = pd.DataFrame({"value": col, "group": groups.loc[col.index].astype(str)}).dropna()
            if df.empty:
                continue
            order = [c for c in cats if c in df["group"].unique()]
            sns.violinplot(data=df, x="group", y="value", order=order, hue="group",
                           palette=plist, inner=None, linewidth=0.6, ax=ax,
                           legend=False, density_norm="width")
            ax.set_xlabel(groupby if groupby else "")
            _set_xtick_labels(ax, order, 35.0)
        else:
            parts = ax.violinplot(col.to_numpy(), positions=[0],
                                  showmeans=True, showmedians=False)
            for b in parts["bodies"]:
                b.set_facecolor("#1f77b4"); b.set_alpha(0.6)
            ax.set_xticks([])
        ax.set_ylabel(metric, fontsize=8)
        clean_axis(ax, tick_labelsize=7)


def _bar_on_axes(ldata, metrics, *, groupby, palette, axes):
    obs = ldata.mod["gene"].obs
    groups = get_groupby_values(ldata, groupby)
    cats = list(pd.unique(groups.dropna()))
    if not cats:
        return
    colors = [resolve_palette(cats, palette)[c] for c in cats]
    x = np.arange(len(cats))
    for i, metric in enumerate(metrics):
        if i >= len(axes):
            break
        ax = axes[i]
        means, sds = [], []
        for cat in cats:
            vals = obs.loc[groups == cat, metric].dropna()
            means.append(float(vals.mean()) if len(vals) > 0 else 0.0)
            sds.append(float(vals.std()) if len(vals) > 1 else 0.0)
        ax.bar(x, means, 0.7 if len(cats) <= 6 else 0.9, yerr=sds, capsize=3,
               color=colors, edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(truncate_labels(cats, max_len=12), rotation=35, ha="right")
        ax.set_ylabel(metric, fontsize=8)
        clean_axis(ax, tick_labelsize=7)
