"""Triangular pairwise-switch heatmap.

Mirrors scisorseqr's ``triHeatmap.R``. For an isoform-switch table
produced by :func:`sclr.tl.switch`, render a triangular heatmap where
each cell shows the pairwise switch statistic (FDR-significant ∆Π)
between two states.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from lrdata import LongData
from sclr._resolvers import read_uns_payload
from sclr.pl._utils import _finalize_ax


def switch_grid(
    ldata: LongData,
    *,
    key: str = "switch",
    value_col: str = "delta_pi_max",
    sig_col: str = "p_adj",
    alpha: float = 0.05,
    group_col_a: str = "group_a",
    group_col_b: str = "group_b",
    aggregator: Literal["count_significant", "mean_abs", "max_abs"] = "count_significant",
    triangle: Literal["upper", "lower", "both"] = "lower",
    cmap: str = "RdBu_r",
    vmax: Optional[float] = None,
    annotate: bool = True,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Optional[Axes]:
    """Pairwise heatmap summarizing a :func:`tl.switch` result.

    Parameters
    ----------
    ldata
        :class:`LongData` whose ``ldata.mod['gene'].uns[key]`` holds a
        :func:`tl.switch` payload — a long-form table indexed by
        ``(gene_id, group_a, group_b)``.
    key
        Look up ``ldata.mod['gene'].uns[key]`` for the switch result.
    value_col
        Per-row magnitude column; default ``"delta_pi_max"``, the name
        :func:`tl.switch` writes. Read only by ``aggregator="mean_abs"``
        / ``"max_abs"``, and only required then.
    sig_col, alpha
        Significance call: ``sig_col < alpha``. Default 0.05.
    group_col_a, group_col_b
        Pair-defining columns. Defaults match :func:`tl.switch`.
    aggregator
        Per (group_a, group_b) cell value:

          - ``"count_significant"`` (default): number of genes with
            ``sig_col < alpha`` for this pair.
          - ``"mean_abs"``: mean ``|value_col|`` across genes.
          - ``"max_abs"``: max ``|value_col|`` across genes.
    triangle
        Show only one half of the symmetric matrix (the other half is
        usually redundant or sign-flipped). Default ``"lower"``.
    cmap
        Diverging colormap for signed counts (``count_significant``
        actually stays non-negative; sequential ``"viridis"`` also OK).
    vmax
        Optional cap on the color scale.
    annotate
        Print the value at the center of each tile.
    ax
        Existing axes; otherwise a new square figure is created.
    show, save
        Standard finalize.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.
    """
    _, df = read_uns_payload(
        ldata, key, caller="pl.switch_grid", hint="Run tl.switch first.",
    )
    df = df.reset_index()
    required = [group_col_a, group_col_b, sig_col]
    if aggregator != "count_significant":
        required.append(value_col)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"pl.switch_grid: missing columns {missing!r} on the switch result. "
            f"Have: {list(df.columns)!r}."
        )

    groups = sorted(set(df[group_col_a].astype(str)) | set(df[group_col_b].astype(str)))
    n = len(groups)
    idx = {g: i for i, g in enumerate(groups)}
    if n < 2:
        raise ValueError("pl.switch_grid: need ≥2 groups to plot.")
    M = np.full((n, n), np.nan, dtype=np.float64)

    if aggregator == "count_significant":
        sig_mask = df[sig_col].astype(float) < alpha
        sub = df.loc[sig_mask].copy()
        counts = sub.groupby([group_col_a, group_col_b]).size()
        for (a, b), c in counts.items():
            M[idx[a], idx[b]] = int(c)
    elif aggregator == "mean_abs":
        agg = df.assign(_abs=df[value_col].abs()).groupby(
            [group_col_a, group_col_b]
        )["_abs"].mean()
        for (a, b), v in agg.items():
            M[idx[a], idx[b]] = float(v)
    elif aggregator == "max_abs":
        agg = df.assign(_abs=df[value_col].abs()).groupby(
            [group_col_a, group_col_b]
        )["_abs"].max()
        for (a, b), v in agg.items():
            M[idx[a], idx[b]] = float(v)
    else:
        raise ValueError(
            f"pl.switch_grid: aggregator={aggregator!r}; expected "
            f"'count_significant' / 'mean_abs' / 'max_abs'."
        )

    # Mirror into lower triangle so single-direction tl.switch results
    # render either way.
    for i in range(n):
        for j in range(i + 1, n):
            if np.isnan(M[i, j]) and not np.isnan(M[j, i]):
                M[i, j] = M[j, i]
            elif np.isnan(M[j, i]) and not np.isnan(M[i, j]):
                M[j, i] = M[i, j]

    if triangle == "upper":
        for i in range(n):
            for j in range(i + 1):
                M[i, j] = np.nan
    elif triangle == "lower":
        for i in range(n):
            for j in range(i, n):
                M[i, j] = np.nan
    elif triangle == "both":
        pass
    else:
        raise ValueError(
            f"pl.switch_grid: triangle={triangle!r}; "
            f"expected 'upper' / 'lower' / 'both'."
        )

    if ax is None:
        size = max(2.6, 0.32 * n + 1.0)
        _, ax = plt.subplots(figsize=(size, size))

    im = ax.imshow(M, cmap=cmap, vmax=vmax, aspect="equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(groups, rotation=45, ha="right")
    ax.set_yticklabels(groups)
    ax.set_title(f"Switch grid ({aggregator})")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.5)

    if annotate:
        for i in range(n):
            for j in range(n):
                v = M[i, j]
                if np.isnan(v):
                    continue
                label = f"{int(v)}" if aggregator == "count_significant" else f"{v:.2f}"
                ax.text(
                    j, i, label, ha="center", va="center",
                    fontsize=6.5, color="black",
                )

    return _finalize_ax(ax, show=show, save=save)
