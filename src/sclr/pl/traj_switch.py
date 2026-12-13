"""Plots of a :func:`sclr.tl.traj_switch` result.

Per-gene transcript proportion curves along pseudotime, and a genes ×
pseudotime-bins heatmap of the challenger's share of the (incumbent,
challenger) pair.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._resolvers import dense_subframe, gene_modality, read_uns_payload, require_layer
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import _finalize, bin_continuous, truncate_labels

__all__ = ["traj_switch_curves", "traj_switch_heatmap"]

def _lineage_cells(ldata: LongData, params: dict, lineage: str) -> tuple[np.ndarray, np.ndarray]:
    """Pseudotime of every cell and the mask of in-lineage cells with finite pseudotime."""
    obs = gene_modality(ldata).obs
    pt = obs[params["pseudotime_key"]].to_numpy(dtype=float)
    mask = np.isfinite(pt)
    if params["lineage_key"] is not None:
        mask &= obs[params["lineage_key"]].astype(str).to_numpy() == lineage
    return pt, mask


def _binned(pt: np.ndarray, frame: pd.DataFrame, n_bins: int, agg: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Quantile-bin ``pt``; return bin-centre pseudotime and per-bin ``agg`` of ``frame``."""
    idx, _ = bin_continuous(pt, n_bins=n_bins)
    grouped = frame.groupby(idx)
    table = grouped.agg(agg).drop(index=-1, errors="ignore")
    centres = pd.Series(pt).groupby(idx).mean().loc[table.index].to_numpy()
    return centres, table


def traj_switch_curves(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    *,
    key: str = "traj_switch",
    lineage: str = "all",
    n_bins: int | None = None,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (4.5, 3.0),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Mean within-gene transcript proportions of ``gene`` per pseudotime bin.

    The incumbent and challenger of the result row are drawn thick, other
    transcripts thin; a dashed line marks ``switch_point_pseudotime``.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]`` and ``mod['transcript']``.
    gene
        Gene id present in the results table.
    key
        ``key_added`` of the :func:`sclr.tl.traj_switch` run; its ``params``
        supply ``pseudotime_key``, ``lineage_key`` and ``layer``.
    lineage
        Lineage level of the results index (``"all"`` for a single-lineage run).
    n_bins
        Quantile pseudotime bins; ``None`` uses the run's ``n_pseudotime_bins``.
    legend
        Draw the transcript legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.plot`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    payload, results = read_uns_payload(ldata, key, producer="sclr.tl.traj_switch")
    params = payload["params"]
    row = results.loc[(gene, lineage)]
    tx_ad = ldata.require("transcript")
    tx_in_gene = list(tx_ad.var_names[tx_ad.var["gene_id"].astype(str) == str(gene)])
    pt, mask = _lineage_cells(ldata, params, lineage)
    layer = params["layer"]
    counts = dense_subframe(tx_ad, require_layer(tx_ad, layer, modality="transcript"), tx_in_gene)
    counts = counts[mask]
    pi = counts.div(counts.sum(axis=1).replace(0.0, np.nan), axis=0)
    centres, means = _binned(pt[mask], pi, n_bins or int(params["n_pseudotime_bins"]), "mean")

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    colours = resolve_palette(tx_in_gene, "scLR28")
    incumbent, challenger = str(row["incumbent_isoform_id"]), str(row["challenger_isoform_id"])
    for tx_id in tx_in_gene:
        dominant = tx_id in (incumbent, challenger)
        ax.plot(centres, means[tx_id].to_numpy(), color=colours[tx_id], label=tx_id,
                linewidth=2.6 if dominant else 1.0, alpha=1.0 if dominant else 0.45, **kwargs)
    t_star = float(row["switch_point_pseudotime"])
    if np.isfinite(t_star):
        ax.axvline(t_star, color="#444444", linestyle="--", linewidth=1.1)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(f"{params['pseudotime_key']} (pseudotime)")
    ax.set_ylabel("π (within-gene proportion)")
    if title is None:
        title = f"{gene} | {lineage}"
        if bool(row["is_switched"]):
            title += f"  ·  {incumbent} → {challenger}  ·  p_adj = {float(row['p_adj']):.2e}"
        else:
            title += f"  ·  no dominance flip (dominant: {incumbent})"
    ax.set_title(title)
    if legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, title="transcript")
    return _finalize(ax, show=show, save=save)


def traj_switch_heatmap(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "traj_switch",
    lineage: str = "all",
    top_n: int = 30,
    rank_by: str = "p_adj",
    significant_only: bool = True,
    n_bins: int | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Figure | None:
    """Genes × pseudotime-bins heatmap of the challenger's share of the pair.

    Each cell is ``challenger / (incumbent + challenger)`` summed over the
    bin's cells; a white tick marks the row's ``switch_point_pseudotime``
    and the right margin names ``incumbent → challenger``.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]`` and ``mod['transcript']``.
    key
        ``key_added`` of the :func:`sclr.tl.traj_switch` run; its ``params``
        supply ``pseudotime_key``, ``lineage_key`` and ``layer``.
    lineage
        Lineage level of the results index (``"all"`` for a single-lineage run).
    n_bins
        Quantile pseudotime bins; ``None`` uses the run's ``n_pseudotime_bins``.
    top_n
        Rows kept after ranking.
    rank_by
        Results column to rank by: ascending for ``p_adj`` / ``p_value``,
        by descending absolute value otherwise.
    significant_only
        Keep only rows with ``significant == True``.
    figsize, ax, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the grid.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.imshow`.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    payload, results = read_uns_payload(ldata, key, producer="sclr.tl.traj_switch")
    params = payload["params"]
    sub = results.xs(lineage, level="lineage")
    if significant_only:
        sub = sub[sub["significant"].astype(bool)]
    if sub.empty:
        msg = f"no rows for lineage={lineage!r} (significant_only={significant_only})."
        raise ValueError(msg)
    if rank_by in ("p_adj", "p_value"):
        sub = sub.sort_values(rank_by)
    else:
        sub = sub.sort_values(rank_by, ascending=False, key=lambda s: s.abs())
    sub = sub.head(top_n)
    incumbents = sub["incumbent_isoform_id"].astype(str).to_numpy()
    challengers = sub["challenger_isoform_id"].astype(str).to_numpy()

    tx_ad = ldata.require("transcript")
    pt, mask = _lineage_cells(ldata, params, lineage)
    layer = params["layer"]
    ids = list(pd.unique(np.concatenate([incumbents, challengers])))
    counts = dense_subframe(tx_ad, require_layer(tx_ad, layer, modality="transcript"), ids)[mask]
    centres, sums = _binned(pt[mask], counts, n_bins or int(params["n_pseudotime_bins"]), "sum")
    sums = sums.reindex(columns=ids)
    inc = sums[incumbents].to_numpy().T
    chal = sums[challengers].to_numpy().T
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = np.where(inc + chal > 0, chal / (inc + chal), np.nan)
    n_bins_actual = len(centres)

    if ax is None:
        if figsize is None:
            figsize = (max(4.5, 0.18 * n_bins_actual + 2.5), max(2.6, 0.26 * len(sub) + 1.2))
        _, ax = plt.subplots(figsize=figsize)
    fig = ax.figure
    kw = {"cmap": "viridis", "vmin": 0.0, "vmax": 1.0, "aspect": "auto", "interpolation": "nearest"}
    kw.update(kwargs)
    im = ax.imshow(matrix, **kw)
    t_star = sub["switch_point_pseudotime"].to_numpy(dtype=float)
    inside = np.isfinite(t_star) & (t_star >= centres[0]) & (t_star <= centres[-1])
    x_pos = np.interp(t_star[inside], centres, np.arange(n_bins_actual))
    rows = np.flatnonzero(inside)
    ax.vlines(x_pos, rows - 0.4, rows + 0.4, color="white", linewidth=1.5, zorder=5)
    ticks = np.unique(np.linspace(0, n_bins_actual - 1, min(8, n_bins_actual)).round().astype(int))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{centres[i]:.2f}" for i in ticks])
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(truncate_labels(sub.index.astype(str), 32))
    ax.set_xlabel(f"{params['pseudotime_key']} (binned, {n_bins_actual} bins)")
    ax.set_title(f"traj_switch — lineage={lineage!r}, top {len(sub)} by {rank_by}")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="π challenger")
    for r, (i, c) in enumerate(zip(truncate_labels(incumbents, 12), truncate_labels(challengers, 12), strict=False)):
        ax.text(n_bins_actual - 0.1 + 0.4 * max(1, n_bins_actual / 20), r, f"{i} → {c}",
                va="center", ha="left", clip_on=False)
    return _finalize(fig, show=show, save=save)

