"""Helpers shared across :mod:`sclr.pl`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lrdata import LongData
from matplotlib.artist import Artist
from matplotlib.axes import Axes

from sclr._resolvers import gene_modality


def _finalize(
    artist: Artist, *, show: bool, save: str | Path | None, ret: Any = None,
) -> Any:
    """Apply ``save=`` / ``show=`` to the figure of ``artist``.

    Returns ``None`` once shown, otherwise ``ret`` (``artist`` when ``None``).
    """
    if save is not None:
        artist.figure.savefig(str(save))
    if show:
        plt.show()
        return None
    return artist if ret is None else ret


def resolve_transcripts_for_gene(
    ldata: LongData,
    gene: str,
    transcripts: Sequence[str] | None,
) -> list[str]:
    """Resolve the transcripts to draw for ``gene``.

    ``transcripts`` is returned as given; otherwise the catalog's transcripts
    of the gene (or those of ``mod['transcript'].var['gene_id']``), sorted.
    """
    if transcripts is not None:
        tx_list = list(transcripts)
        if not tx_list:
            msg = f"transcripts is empty for gene {gene!r}."
            raise ValueError(msg)
        return tx_list
    if ldata.catalog is not None:
        if gene not in ldata.catalog.genes.index:
            msg = f"gene {gene!r} not in catalog."
            raise ValueError(msg)
        tx_list = sorted(ldata.catalog.transcripts_of_gene(gene))
    else:
        var = ldata.require("transcript").var
        tx_list = sorted(var.index[var["gene_id"] == gene])
    if not tx_list:
        msg = f"no transcripts reference gene {gene!r}."
        raise ValueError(msg)
    return tx_list


def get_obs_column(ldata: LongData, column: str, *, kwarg_name: str = "groupby") -> pd.Series:
    """``ldata.mod["gene"].obs[column]``, naming ``kwarg_name`` when absent."""
    obs = gene_modality(ldata).obs
    if column not in obs.columns:
        msg = (
            f"{kwarg_name}={column!r} not in ldata.mod['gene'].obs.columns; "
            f"available: {list(obs.columns)[:8]}..."
        )
        raise ValueError(msg)
    return obs[column]


def dispatch_value_to_modality(
    ldata: LongData,
    value: str,
    *,
    modality_override: str | None = None,
) -> tuple[str | None, Literal["var", "obs"]]:
    """Locate ``value`` as an ``obs`` column or a feature of one modality.

    Returns ``(None, "obs")`` for a ``gene.obs`` column, else ``(modality, "var")``
    for a feature id, searching ``gene``, ``transcript``, ``junction``, ``event``
    in that order.

    Parameters
    ----------
    ldata
        The container.
    value
        Feature id or ``gene.obs`` column.
    modality_override
        Search only this modality's ``var_names``.
    """
    if modality_override is not None:
        if value in ldata.require(modality_override).var_names:
            return modality_override, "var"
        msg = f"value {value!r} not found in mod[{modality_override!r}].var_names."
        raise ValueError(msg)
    if value in gene_modality(ldata).obs.columns:
        return None, "obs"
    for mod_name in ("gene", "transcript", "junction", "event"):
        if mod_name in ldata.mod and value in ldata.mod[mod_name].var_names:
            return mod_name, "var"
    msg = (
        f"value {value!r} not found in any modality var_names ({sorted(ldata.mod)!r}) "
        f"or in ldata.mod['gene'].obs.columns."
    )
    raise ValueError(msg)


def place_labels(ax: Axes, x: Iterable[float], y: Iterable[float], labels: Sequence[str]) -> None:
    """Write ``labels[i]`` at ``(x[i], y[i])`` in 6.5 pt text."""
    for xi, yi, lab in zip(x, y, labels, strict=False):
        ax.text(xi, yi, lab, fontsize=6.5)


def draw_threshold_lines(
    ax: Axes,
    *,
    vlines: Sequence[float] = (),
    hlines: Sequence[float] = (),
) -> None:
    """Draw thin dashed grey vertical / horizontal threshold lines."""
    kw = {"color": "grey", "linestyle": "--", "linewidth": 0.6, "alpha": 0.7}
    for xv in vlines:
        ax.axvline(xv, **kw)
    for yv in hlines:
        ax.axhline(yv, **kw)


def prepare_ax(
    ax: Axes | None,
    *,
    figsize: tuple[float, float],
    frameon: bool = True,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Axes:
    """Materialise an :class:`Axes` and apply frame / title / labels.

    A new figure at ``figsize`` is created when ``ax`` is ``None``;
    ``frameon=False`` hides spines and ticks.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if not frameon:
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    return ax


def clean_axis(ax: Axes) -> Axes:
    """Hide the top and right spines and the grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(visible=False)
    return ax


def ordered_categories(values: pd.Series | np.ndarray | Sequence) -> list:
    """Present categories in declared order (categoricals) or first-seen order."""
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if isinstance(s.dtype, pd.CategoricalDtype):
        present = set(s.dropna().astype(object).tolist())
        return [c for c in s.cat.categories if c in present]
    return list(pd.unique(s.dropna()))


def truncate_labels(labels: Sequence[str], max_len: int = 28) -> list[str]:
    """Truncate labels longer than ``max_len`` with an ellipsis."""
    return [
        s if max_len <= 1 or len(s) <= max_len else s[: max_len - 1] + "…"
        for s in map(str, labels)
    ]


def resolve_label_text(
    ldata: LongData,
    gene_ids: Sequence,
    label_col: str | None,
) -> list[str]:
    """Map gene ids to ``ldata.mod['gene'].var[label_col]`` labels.

    The id itself is used when ``label_col`` is ``None`` or the gene has no label.
    """
    ids = [str(g) for g in gene_ids]
    if label_col is None:
        return ids
    labels = gene_modality(ldata).var[label_col].reindex(ids)
    return [gid if pd.isna(val) else str(val) for gid, val in zip(ids, labels, strict=False)]


def spring_layout(
    nodes: Sequence[str],
    edges: pd.DataFrame,
    *,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Fruchterman-Reingold force-directed layout in numpy (50 iterations).

    Parameters
    ----------
    nodes
        Node names.
    edges
        Edge table with ``feature1`` / ``feature2`` columns; pairs naming a
        node outside ``nodes`` are ignored.
    seed
        Seed of the initial random placement.

    Returns
    -------
    dict
        ``{node: (x, y)}`` centred and scaled into ``[-1, 1]``.
    """
    nodes = list(nodes)
    if not nodes:
        return {}
    rng = np.random.default_rng(seed)
    n = len(nodes)
    pos = rng.uniform(-1.0, 1.0, size=(n, 2))
    idx = pd.Index(nodes)
    a_ix, b_ix = idx.get_indexer(edges["feature1"]), idx.get_indexer(edges["feature2"])
    known = (a_ix >= 0) & (b_ix >= 0)
    a_ix, b_ix = a_ix[known], b_ix[known]

    optimal_dist = 1.0 / np.sqrt(n)
    temp = 0.1
    for _ in range(50):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta**2).sum(axis=2)) + 1e-9
        repulsion = (optimal_dist**2) / dist
        np.fill_diagonal(repulsion, 0.0)
        disp = ((delta / dist[..., None]) * repulsion[..., None]).sum(axis=1)
        if a_ix.size:
            d = pos[a_ix] - pos[b_ix]
            dlen = np.sqrt((d**2).sum(axis=1)) + 1e-9
            v = (d / dlen[:, None]) * ((dlen**2) / optimal_dist)[:, None]
            np.add.at(disp, a_ix, -v)
            np.add.at(disp, b_ix, +v)
        dlen = np.sqrt((disp**2).sum(axis=1)) + 1e-9
        pos += (disp / dlen[:, None]) * np.minimum(dlen, temp)[:, None]
        temp *= 0.95
    pos -= pos.mean(axis=0)
    pos /= max(np.abs(pos).max(), 1.0)
    return {nodes[i]: (float(pos[i, 0]), float(pos[i, 1])) for i in range(n)}


def bin_continuous(values: np.ndarray, *, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut a continuous array into ``n_bins`` quantile bins.

    Equal-width edges replace the quantiles when ties collapse them;
    NaN/inf land in bin ``-1``.

    Returns
    -------
    ``(bin_idx, bin_centers)`` with ``bin_centers`` of shape ``(n_bins,)``.
    """
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        msg = "all values are NaN/inf; nothing to bin."
        raise ValueError(msg)
    edges = np.quantile(arr[finite], np.linspace(0.0, 1.0, n_bins + 1))
    if np.unique(edges).size < n_bins + 1:
        edges = np.linspace(arr[finite].min(), arr[finite].max(), n_bins + 1)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    idx = np.full(arr.shape, -1, dtype=int)
    idx[finite] = np.clip(np.searchsorted(edges, arr[finite], side="right") - 1, 0, n_bins - 1)
    return idx, 0.5 * (edges[:-1] + edges[1:])
