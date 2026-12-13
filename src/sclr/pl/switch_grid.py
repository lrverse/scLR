"""Triangular pairwise-state heatmap of a :func:`sclr.tl.switch` result.

This is scisorseqr's ``triHeatmap``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lrdata import LongData
from matplotlib.axes import Axes

from sclr._resolvers import read_uns_payload
from sclr.pl._utils import _finalize

__all__ = ["switch_grid"]

_AGG = {"count_significant": "sum", "mean_abs": "mean", "max_abs": "max"}


def switch_grid(  # noqa: PLR0913
    ldata: LongData,
    *,
    key: str = "switch",
    aggregator: Literal["count_significant", "mean_abs", "max_abs"] = "count_significant",
    value_col: str = "delta_pi_max",
    sig_col: str = "p_adj",
    alpha: float = 0.05,
    triangle: Literal["upper", "lower", "both"] = "lower",
    annotate: bool = True,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Axes | None:
    """Pairwise state × state heatmap summarising a :func:`sclr.tl.switch` table.

    Parameters
    ----------
    ldata
        Container; reads ``mod['gene'].uns[key]['tables']['results']``.
    key
        ``key_added`` of the :func:`sclr.tl.switch` run.
    aggregator
        Cell value per ``(group_a, group_b)``: genes with ``sig_col < alpha``,
        or the mean / max ``|value_col|``.
    value_col, sig_col, alpha
        Columns and cutoff the aggregators read.
    triangle
        Half of the symmetric matrix to show.
    annotate
        Print each cell's value.
    figsize, ax, show, save
        Matplotlib finalisers; ``figsize=None`` scales with the state count.
    kwargs
        Forwarded to :func:`seaborn.heatmap`.

    Returns
    -------
    :class:`~matplotlib.axes.Axes` or None
        ``None`` when ``show=True``.
    """
    _, df = read_uns_payload(ldata, key, producer="sclr.tl.switch")
    if df.empty:
        msg = f"mod['gene'].uns[{key!r}] holds no switch rows; nothing to plot."
        raise ValueError(msg)
    df = df.reset_index()
    if aggregator == "count_significant":
        value = (df[sig_col].astype(float) < alpha).astype(float)
    else:
        value = df[value_col].abs()
    long = pd.DataFrame({"a": df["group_a"].astype(str), "b": df["group_b"].astype(str), "v": value})
    groups = sorted(set(long["a"]) | set(long["b"]))
    n = len(groups)
    M = (long.pivot_table(index="a", columns="b", values="v", aggfunc=_AGG[aggregator])
         .reindex(index=groups, columns=groups).to_numpy(dtype=float))
    M = np.where(np.isnan(M), M.T, M)
    if triangle == "lower":
        M[np.triu_indices(n)] = np.nan
    elif triangle == "upper":
        M[np.tril_indices(n)] = np.nan

    if ax is None:
        if figsize is None:
            size = max(2.6, 0.32 * n + 1.0)
            figsize = (size, size)
        _, ax = plt.subplots(figsize=figsize)
    kw = {"cmap": "RdBu_r", "square": True, "annot": annotate,
              "fmt": ".0f" if aggregator == "count_significant" else ".2f",
              "cbar_kws": {"label": aggregator}}
    kw.update(kwargs)
    sns.heatmap(pd.DataFrame(M, index=groups, columns=groups), ax=ax, **kw)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(f"switch grid ({aggregator})")
    return _finalize(ax, show=show, save=save)
