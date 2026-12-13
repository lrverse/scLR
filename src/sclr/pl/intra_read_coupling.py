"""Per-gene heatmap of within-molecule splicing-event coupling.

Reads the payload of :func:`sclr.bam.intra_read_coupling` from ``ldata.uns``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import read_uns_payload
from sclr.bam import collect_read_event_matrix
from sclr.pl._utils import _finalize

__all__ = ["intra_read_coupling_heatmap"]

_COLUMN = {"phi": "phi", "log_or": "log_odds_ratio", "mi": "mutual_information"}
_LABEL = {"phi": "phi (Matthews correlation)", "log_or": "log odds ratio",
          "mi": "mutual information (bits)"}
_LOG_OR_CLIP = 5.0


def _pair_matrix(block: pd.DataFrame, col: str) -> pd.DataFrame:
    """Symmetric event × event frame from the long-form ``(event_i, event_j)`` rows."""
    wide = block[col].unstack("event_j")
    wide.index = wide.index.astype(str)
    wide.columns = wide.columns.astype(str)
    events = sorted(set(wide.index) | set(wide.columns))
    wide = wide.reindex(index=events, columns=events)
    return wide.combine_first(wide.T)


def _event_labels(catalog, event_ids) -> list[str]:
    """``TYPE:alt_start-alt_end`` per event, from the catalog's typed columns."""
    if catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    if catalog.events is None:
        msg = "catalog has no events; call ldata.catalog.detect_events() first"
        raise ValueError(msg)
    ev = catalog.events.loc[list(event_ids), ["event_type", "alt_start", "alt_end"]]
    return [f"{t}:{s}-{e}" for t, s, e in ev.itertuples(index=False)]


def _draw_heatmap(
    ax: Axes,
    mat: pd.DataFrame,
    p_adj: pd.DataFrame | None,
    *,
    labels: list[str],
    value: str,
    annotate: bool,
    sig_threshold: float | None,
    **kwargs,
) -> None:
    vals = mat.to_numpy(dtype=float)
    finite = np.isfinite(vals)
    if value == "mi":
        kw = {"cmap": "viridis", "vmin": 0.0, "vmax": float(vals[finite].max()) if finite.any() else 1.0}
    else:
        m = float(np.abs(vals[finite]).max()) if finite.any() else 1.0
        kw = {"cmap": "RdBu_r", "vmin": -m, "vmax": m}
    kw.update(kwargs)
    im = ax.imshow(vals, interpolation="nearest", aspect="equal", **kw)
    ax.figure.colorbar(im, ax=ax, shrink=0.7, label=_LABEL[value])
    n = len(labels)
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    text = np.where(finite & annotate, np.char.mod("%.2f", np.nan_to_num(vals)), "")
    if sig_threshold is not None and p_adj is not None:
        star = p_adj.to_numpy(dtype=float) < sig_threshold
        text = np.char.add(text, np.where(star, "*", ""))
    rgb = im.cmap(im.norm(np.nan_to_num(vals)))[..., :3]
    dark = rgb @ np.array([0.2126, 0.7152, 0.0722]) < 0.5
    for i, j in zip(*np.nonzero(finite & (text != "")), strict=False):
        ax.text(j, i, text[i, j], ha="center", va="center",
                color="white" if dark[i, j] else "black")


def _draw_read_raster(ax: Axes, raster: np.ndarray, labels: list[str]) -> None:
    """Molecules × events raster: inclusion red, exclusion blue, unobserved grey."""
    n_rows, n_cols = raster.shape
    nan = np.isnan(raster)
    ax.imshow(np.where(nan, 0.5, raster), cmap="coolwarm", vmin=0.0, vmax=1.0,
              interpolation="nearest", aspect="auto")
    if nan.any():
        grey = np.zeros((n_rows, n_cols, 4))
        grey[..., :3] = 0.85
        grey[..., 3] = nan
        ax.imshow(grey, interpolation="nearest", aspect="auto")
    ax.set_xticks(range(n_cols), labels, rotation=45, ha="right")
    ax.set_yticks([])
    ax.set_ylabel(f"{n_rows} molecules")
    ax.set_xlabel("event")


def intra_read_coupling_heatmap(  # noqa: PLR0913
    ldata: LongData,
    gene_id: str,
    *,
    key: str = "intra_read_coupling",
    value: Literal["phi", "log_or", "mi"] = "phi",
    sig_threshold: float | None = 0.05,
    annotate: bool = True,
    show_read_raster: bool = False,
    sample_col: str = "sample_name",
    max_reads: int = 200,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | Figure | None:
    """Event × event heatmap of within-molecule coupling for one gene.

    Parameters
    ----------
    ldata
        Container whose ``uns[key]`` holds the coupling payload.
    gene_id
        Gene to draw; must be in the results' ``gene_id`` index level.
    key
        ``key_added`` of the :func:`sclr.bam.intra_read_coupling` run.
    value
        Statistic to colour: ``"phi"`` (Matthews correlation), ``"log_or"``
        (log odds ratio, clipped to ±5) or ``"mi"`` (mutual information).
    sig_threshold
        ``p_adj`` cutoff marked with an asterisk; ``None`` skips the marks.
    annotate
        Write the value in each cell.
    show_read_raster
        Also draw the molecules × events raster under the heatmap, reading
        the BAMs registered in ``ldata.bams``; returns the Figure.
    sample_col
        ``obs`` column mapping cells to ``ldata.bams`` entries (raster only).
    max_reads
        Random cap on raster rows.
    figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.imshow`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or :class:`~matplotlib.figure.Figure` or None
        The heatmap Axes, or the two-panel Figure with ``show_read_raster``;
        ``None`` when ``show=True``.
    """
    if value not in _COLUMN:
        msg = f"value={value!r}; expected one of {sorted(_COLUMN)}."
        raise ValueError(msg)
    payload, df = read_uns_payload(ldata, key, modality=None, producer="sclr.bam.intra_read_coupling")
    if gene_id not in df.index.get_level_values("gene_id"):
        msg = f"gene_id {gene_id!r} not in results."
        raise ValueError(msg)
    block = df.xs(gene_id, level="gene_id")
    col = _COLUMN[value]
    if col not in block.columns:
        msg = f"results have no {col!r} column (have {list(block.columns)})."
        raise ValueError(msg)
    mat = _pair_matrix(block, col)
    if value == "log_or":
        mat = mat.clip(-_LOG_OR_CLIP, _LOG_OR_CLIP)
    p_adj = _pair_matrix(block, "p_adj")
    labels = _event_labels(ldata.catalog, mat.index)
    n = len(labels)
    panel = (max(2.8, 0.3 * n + 1.0), max(2.6, 0.3 * n + 1.0))
    draw = dict(labels=labels, value=value, annotate=annotate,
                sig_threshold=sig_threshold, **kwargs)

    if show_read_raster:
        raster, raster_events = collect_read_event_matrix(
            ldata=ldata, gene_id=gene_id, events=list(mat.index),
            sample_col=sample_col, payload_params=payload["params"],
        )
        if raster.shape[0] > max_reads:
            keep = np.random.default_rng(0).choice(raster.shape[0], max_reads, replace=False)
            raster = raster[np.sort(keep)]
        raster = raster[np.lexsort(np.where(np.isnan(raster), 2, raster).astype(int).T[::-1])]
        fig, (ax_h, ax_r) = plt.subplots(
            2, 1, figsize=figsize or (panel[0], panel[1] + 2.5),
            gridspec_kw={"height_ratios": [max(2.5, 0.5 * n + 0.5), 3.0]},
        )
        _draw_heatmap(ax_h, mat, p_adj, **draw)
        ax_h.set_title(f"intra-read coupling — {gene_id}")
        _draw_read_raster(ax_r, raster, _event_labels(ldata.catalog, raster_events))
        return _finalize(fig, show=show, save=save)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or panel)
    _draw_heatmap(ax, mat, p_adj, **draw)
    ax.set_title(f"intra-read coupling — {gene_id}")
    return _finalize(ax, show=show, save=save)
