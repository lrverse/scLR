"""Stacked transcript proportions of one gene along a state, annotated from :func:`sclr.tl.switch`.

The state is a categorical ``obs`` column or a binned continuous covariate.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.axes import Axes

from sclr._resolvers import dense_subframe, read_uns_payload, require_layer
from sclr.pl._palettes import resolve_palette
from sclr.pl._utils import (
    _finalize,
    bin_continuous,
    get_obs_column,
    ordered_categories,
    prepare_ax,
    resolve_transcripts_for_gene,
    truncate_labels,
)

__all__ = ["switch_plot"]


def switch_plot(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    *,
    along: str | None = None,
    key: str = "switch",
    transcripts: Sequence[str] | None = None,
    layer: str = "proportion",
    n_bins: int = 10,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (4.2, 3.0),
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Stacked mean transcript proportions of ``gene`` along ``along``.

    A categorical ``along`` gives one stacked bar per state; a numeric one
    is cut into ``n_bins`` quantile bins and drawn as a stacked area.
    Transcripts stack by descending mean proportion. When
    ``mod['gene'].uns[key]`` holds a :func:`sclr.tl.switch` row for the
    gene, the title names its dominant transcript and ``p_adj``.

    Parameters
    ----------
    ldata
        Container; reads ``mod['transcript'].layers[layer]`` and ``mod['gene'].obs[along]``.
    gene
        Gene id, resolved to its transcripts via the catalog or ``var['gene_id']``.
    along
        ``mod['gene'].obs`` column; ``None`` takes ``params['along']`` of the switch run.
    key
        ``key_added`` of the :func:`sclr.tl.switch` run (optional).
    transcripts
        Subset of transcript ids to draw.
    layer
        Per-cell proportion layer of the transcript modality.
    n_bins
        Quantile bins for a numeric ``along``.
    legend
        Draw the transcript legend.
    title, figsize, ax, show, save
        Matplotlib finalisers; ``save`` writes the figure to that path.
    kwargs
        Forwarded to :meth:`matplotlib.axes.Axes.bar` / :meth:`~matplotlib.axes.Axes.stackplot`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    tx_ad = ldata.require("transcript")
    found = read_uns_payload(ldata, key, require=False)
    results = found[1] if found else None
    if along is None:
        if found is None:
            msg = f"along= is required when mod['gene'].uns[{key!r}] is absent."
            raise ValueError(msg)
        along = found[0]["params"]["along"]
    tx_list = [t for t in resolve_transcripts_for_gene(ldata, gene, transcripts)
               if t in tx_ad.var_names]
    values = get_obs_column(ldata, along, kwarg_name="along")

    if isinstance(values.dtype, pd.CategoricalDtype) or values.dtype in (bool, object):
        levels = ordered_categories(values)
        bin_idx = pd.Index(levels).get_indexer(values)
        centers = np.arange(len(levels), dtype=float)
        labels = [str(lv) for lv in levels]
    else:
        bin_idx, centers = bin_continuous(values.to_numpy(dtype=float), n_bins=n_bins)
        labels = None

    frame = dense_subframe(tx_ad, require_layer(tx_ad, layer, modality="transcript", producer="sclr.pp.normalize_proportion"), tx_list)
    means = frame.groupby(bin_idx).mean().drop(index=-1, errors="ignore").fillna(0.0)
    centers = centers[means.index.to_numpy()]
    means = means[means.mean().sort_values(ascending=False).index]
    colours = resolve_palette(means.columns, "scLR28")

    ax = prepare_ax(ax, figsize=figsize, xlabel=along, ylabel=f"mean({layer})",
                    title=title if title is not None else _default_title(results, gene))
    if labels is not None:
        bottom = np.zeros(len(means))
        for tx_id in means.columns:
            ax.bar(centers, means[tx_id].to_numpy(), bottom=bottom, width=1.0,
                   color=colours[tx_id], edgecolor="white", label=tx_id, **kwargs)
            bottom += means[tx_id].to_numpy()
        ax.set_xticks(centers)
        ax.set_xticklabels([labels[i] for i in means.index], rotation=45, ha="right")
    else:
        ax.stackplot(centers, means.to_numpy().T, colors=[colours[t] for t in means.columns],
                     labels=list(means.columns), **kwargs)
        ax.set_xlim(centers[0], centers[-1])
    if legend:
        handles, names = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], truncate_labels(names[::-1], 22), loc="center left",
                  bbox_to_anchor=(1.0, 0.5), frameon=False, title="transcript")
    return _finalize(ax, show=show, save=save)


def _default_title(results: pd.DataFrame | None, gene: str) -> str:
    """``gene`` plus its dominant transcript and ``p_adj`` from the switch table."""
    if results is None or results.empty:
        return gene
    rows = results[results.index.get_level_values("gene_id") == gene]
    if rows.empty:
        return gene
    row = rows.sort_values("p_adj").iloc[0]
    out = f"{gene} — switch: {row['dominant_tx_id']}"
    if pd.notna(row["p_adj"]):
        out += f" (p_adj = {float(row['p_adj']):.2g})"
    return out
