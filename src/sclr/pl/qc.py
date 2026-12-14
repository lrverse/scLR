"""Quality-control plots over per-cell metrics and the registered BAMs.

The metrics are those of :func:`sclr.pp.compute_qc` (``mod['gene'].obs``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import seaborn as sns
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import gene_modality
from sclr.pl._utils import _finalize, draw_threshold_lines, prepare_ax

__all__ = [
    "qc_metrics_bar", "qc_read_length", "qc_scatter", "qc_summary", "qc_violin",
]

_QC_METRICS = (
    "n_genes", "total_counts_gene", "pct_mito", "n_transcripts",
    "total_counts_transcript", "n_junctions", "total_counts_junction",
    "full_length_ratio",
)

def _resolve_metrics(ldata: LongData, metrics: Sequence[str] | None) -> list[str]:
    obs = gene_modality(ldata).obs
    chosen = list(metrics) if metrics is not None else [m for m in _QC_METRICS if m in obs]
    missing = [m for m in chosen if m not in obs]
    if missing or not chosen:
        msg = f"QC metric(s) {missing or list(_QC_METRICS)} not in mod['gene'].obs; run sclr.pp.compute_qc first."
        raise ValueError(msg)
    return chosen


def _metric_axes(
    ax: Axes | Sequence[Axes] | None, n: int, figsize: tuple[float, float] | None,
) -> list[Axes]:
    if ax is None:
        _, arr = plt.subplots(1, n, figsize=figsize or (2.0 * n, 2.6), squeeze=False,
                              layout="constrained")
        return list(arr[0])
    axes = [ax] if isinstance(ax, Axes) else list(ax)
    if len(axes) != n:
        msg = f"ax= holds {len(axes)} axes for {n} metrics."
        raise ValueError(msg)
    return axes


def qc_violin(
    ldata: LongData,
    *,
    metrics: Sequence[str] | None = None,
    groupby: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | Sequence[Axes] | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> list[Axes] | None:
    """Violin of per-cell QC metrics, one panel per metric.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].obs`` carries the metrics.
    metrics
        ``mod['gene'].obs`` columns to draw; ``None`` uses every standard QC
        metric present.
    groupby
        ``mod['gene'].obs`` column splitting the cells into groups.
    figsize, ax, show, save
        Matplotlib finalisers; ``ax`` is one axes per metric.
    kwargs
        Forwarded to :func:`scanpy.pl.violin`.

    Returns
    -------
    list of :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    chosen = _resolve_metrics(ldata, metrics)
    axes = _metric_axes(ax, len(chosen), figsize)
    kwargs.setdefault("rotation", 45 if groupby else None)
    for metric, a in zip(chosen, axes, strict=False):
        sc.pl.violin(gene_modality(ldata), metric, groupby=groupby, ax=a, show=False, **kwargs)
    return _finalize(axes[0], show=show, save=save, ret=axes)


def qc_scatter(  # noqa: PLR0913
    ldata: LongData,
    *,
    x: str = "total_counts_gene",
    y: str = "n_genes",
    color: str | None = None,
    vlines: Sequence[float] = (),
    hlines: Sequence[float] = (),
    title: str | None = None,
    figsize: tuple[float, float] = (3.2, 3.0),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Scatter of two per-cell QC metrics with optional filter thresholds.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].obs`` carries the metrics.
    x, y, color
        ``mod['gene'].obs`` columns for the axes and the point colour.
    vlines, hlines
        Threshold positions to draw (the cut-offs of :func:`sclr.pp.filter_cells`).
    title, figsize, ax, show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :func:`scanpy.pl.scatter`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    ax = prepare_ax(ax, figsize=figsize)
    sc.pl.scatter(gene_modality(ldata), x=x, y=y, color=color, ax=ax, show=False,
                  title=title or f"{y} vs {x}", **kwargs)
    draw_threshold_lines(ax, vlines=vlines, hlines=hlines)
    return _finalize(ax, show=show, save=save)


def qc_metrics_bar(
    ldata: LongData,
    *,
    metrics: Sequence[str] | None = None,
    groupby: str,
    figsize: tuple[float, float] | None = None,
    ax: Axes | Sequence[Axes] | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> list[Axes] | None:
    """Per-group mean ± sd bars of QC metrics, one panel per metric.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].obs`` carries the metrics.
    metrics
        ``mod['gene'].obs`` columns to draw; ``None`` uses every standard QC
        metric present.
    groupby
        ``mod['gene'].obs`` column splitting the cells into groups.
    figsize, ax, show, save
        Matplotlib finalisers; ``ax`` is one axes per metric.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.bar`.

    Returns
    -------
    list of :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    chosen = _resolve_metrics(ldata, metrics)
    obs = gene_modality(ldata).obs
    stats = obs.groupby(groupby, observed=True)[chosen].agg(["mean", "std"])
    axes = _metric_axes(ax, len(chosen), figsize)
    x = np.arange(len(stats))
    for metric, a in zip(chosen, axes, strict=False):
        a.bar(x, stats[(metric, "mean")], yerr=stats[(metric, "std")].fillna(0.0),
              capsize=2, **kwargs)
        a.set_xticks(x)
        a.set_xticklabels([str(g) for g in stats.index], rotation=45, ha="right")
        a.set_ylabel(metric)
        a.set_xlabel(groupby)
    return _finalize(axes[0], show=show, save=save, ret=axes)


def qc_read_length(
    ldata: LongData,
    *,
    n_reads: int = 200_000,
    min_mapq: int = 0,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    title: str | None = None,
    figsize: tuple[float, float] = (3.6, 2.6),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Read-length histogram per registered BAM, from the first ``n_reads``.

    Parameters
    ----------
    ldata
        Container with a populated ``.bams`` table (needs the ``[bam]`` extra).
    n_reads
        Reads sampled per BAM before stopping.
    min_mapq
        Skip alignments below this mapping quality.
    cb_tag, ub_tag
        BAM tags holding the cell barcode and UMI.
    title, figsize, ax, show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :func:`seaborn.histplot`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    from sclr.bam import open_bam
    from sclr.bam._io import _SKIP_FLAGS

    bams = ldata.bams
    if bams is None or len(bams) == 0:
        msg = "ldata.bams is empty; register a BAM with ldata.add_bam(...)."
        raise ValueError(msg)
    ax = prepare_ax(ax, figsize=figsize, title=title or "Read length distribution",
                    xlabel="Read length (bp)", ylabel="Count")
    kwargs.setdefault("bins", 80)
    for sample, path in zip(bams["sample_name"], bams["path"], strict=False):
        lengths = []
        with open_bam(str(path), cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            for read in bh.af:
                if not (read.flag & _SKIP_FLAGS) and read.mapping_quality >= min_mapq:
                    lengths.append(read.query_length)
                if len(lengths) >= n_reads > 0:
                    break
        if lengths:
            sns.histplot(np.asarray(lengths), ax=ax, alpha=0.45, edgecolor="none",
                         label=f"{sample} (n={len(lengths):,})", **kwargs)
    ax.legend()
    return _finalize(ax, show=show, save=save)


def qc_summary(
    ldata: LongData,
    *,
    metrics: Sequence[str] | None = None,
    groupby: str | None = None,
    n_reads: int = 100_000,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    figsize: tuple[float, float] = (7.0, 5.5),
    show: bool = True,
    save: str | Path | None = None,
) -> Figure | None:
    """Four-panel QC dashboard: violin, scatter, read length, per-group bars.

    The read-length panel is drawn only when ``ldata.bams`` is populated,
    the bar panel only when ``groupby`` is given.

    Parameters
    ----------
    ldata
        Container whose ``mod['gene'].obs`` carries the metrics.
    metrics
        ``mod['gene'].obs`` columns to draw; ``None`` uses every standard QC
        metric present.
    groupby
        ``mod['gene'].obs`` column splitting the cells into groups.
    n_reads, cb_tag, ub_tag
        Forwarded to :func:`qc_read_length`.
    figsize, show, save
        Matplotlib finalisers.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    chosen = _resolve_metrics(ldata, metrics)
    obs = gene_modality(ldata).obs
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    (ax0, ax1), (ax2, ax3) = axes
    qc_violin(ldata, metrics=chosen[:1], groupby=groupby, ax=ax0, show=False)
    xm = "total_counts_gene" if "total_counts_gene" in obs else chosen[0]
    ym = "n_genes" if "n_genes" in obs else chosen[-1]
    qc_scatter(ldata, x=xm, y=ym, color="pct_mito" if "pct_mito" in obs else groupby,
               ax=ax1, show=False)
    if ldata.bams is not None and len(ldata.bams):
        qc_read_length(ldata, n_reads=n_reads, cb_tag=cb_tag, ub_tag=ub_tag, ax=ax2, show=False)
    else:
        ax2.text(0.5, 0.5, "read length\n(no BAM registered)", transform=ax2.transAxes,
                 ha="center", va="center", color="grey")
        ax2.set_axis_off()
    if groupby is not None:
        qc_metrics_bar(ldata, metrics=chosen[:1], groupby=groupby, ax=ax3, show=False)
    else:
        ax3.text(0.5, 0.5, "per-group summary\n(pass groupby=)", transform=ax3.transAxes,
                 ha="center", va="center", color="grey")
        ax3.set_axis_off()
    return _finalize(fig, show=show, save=save)

