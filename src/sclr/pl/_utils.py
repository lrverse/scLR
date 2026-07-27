"""Shared helpers for :mod:`sclr.pl`.

``matplotlib`` and ``seaborn`` are hard dependencies (see ``pyproject.toml``);
no lazy-import dance for them. Optional label repulsion via ``adjustText``
is used only when explicitly requested.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Iterable, Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lrdata import LongData
from sclr._resolvers import gene_modality

# `gene` first because gene IDs are what most users type; `event` last
# because event IDs are long SUPPA2 strings that won't collide with a
# gene/transcript ID.
DEFAULT_PREFERENCE_ORDER: tuple[str, ...] = ("gene", "transcript", "junction", "event")
DEFAULT_SAVE_DPI = 300


def _finalize_ax(
    ax: Axes,
    *,
    show: bool,
    save: Union[str, Path, None],
) -> Optional[Axes]:
    """Apply ``save=`` / ``show=`` and return the axes, or ``None`` if shown.

    The scanpy convention, and it is what keeps a notebook from drawing
    the same figure twice: under the inline backend ``plt.show()``
    *displays and closes* every open figure, so a returned artifact would
    be rendered a second time by the cell result and would in any case be
    attached to a closed figure that no longer responds to edits.
    Returning ``None`` says the figure is finished; ``show=False`` says
    the caller wants to keep working on it.
    """
    if save is not None:
        ax.figure.savefig(str(save), bbox_inches="tight", dpi=DEFAULT_SAVE_DPI)
    if show:
        plt.show()
        return None
    return ax


def _finalize_fig(
    fig: Figure,
    *,
    show: bool,
    save: Union[str, Path, None],
) -> Optional[Figure]:
    """Figure-level counterpart of :func:`_finalize_ax`."""
    if save is not None:
        fig.savefig(str(save), bbox_inches="tight", dpi=DEFAULT_SAVE_DPI)
    if show:
        plt.show()
        return None
    return fig


def resolve_transcripts_for_gene(
    ldata: LongData,
    gene: str,
    transcripts: Optional[Sequence[str]],
) -> list[str]:
    """Resolve which transcripts to draw for ``gene``.

    If ``transcripts`` is given, validate and pass through. Otherwise pick
    from the catalog (preferred) or from ``mod["transcript"].var['gene_id']``.
    The result is sorted for visual reproducibility.
    """
    if transcripts is not None:
        tx_list = list(transcripts)
        if not tx_list:
            raise ValueError(
                f"pl.tracks: explicit transcripts list is empty for gene {gene!r}."
            )
        return tx_list

    if (ldata.catalog is not None):
        cat = ldata.catalog
        if gene not in cat.genes.index:
            raise ValueError(
                f"pl.tracks: gene {gene!r} not in catalog.genes."
            )
        tx_list = sorted(
            cat.transcripts.index[cat.transcripts["gene_id"] == gene].tolist()
        )
        if not tx_list:
            raise ValueError(
                f"pl.tracks: catalog has gene {gene!r} but no transcripts "
                f"reference it."
            )
        return tx_list

    tx_ad = ldata.mod["transcript"]
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "pl.tracks: transcript modality lacks var['gene_id']; either "
            "attach a catalog or populate the column."
        )
    tx_list = sorted(
        tx_ad.var.index[tx_ad.var["gene_id"] == gene].tolist()
    )
    if not tx_list:
        raise ValueError(
            f"pl.tracks: no transcripts in mod['transcript'] reference gene "
            f"{gene!r}."
        )
    return tx_list


def require_catalog(ldata: LongData, caller: str) -> None:
    """Raise ValueError if the catalog is missing — for tracks-using plots."""
    if not (ldata.catalog is not None):
        raise ValueError(
            f"pl.{caller} needs ldata.catalog to resolve exon coordinates; "
            f"attach one via `ldata.catalog = TranscriptCatalog.from_gtf(...)`."
        )


def require_transcript_modality(ldata: LongData, caller: str) -> None:
    """Raise ValueError when the transcript modality is needed."""
    if "transcript" not in ldata.mod:

        raise ValueError(f"pl.{caller}" + f" requires modality {'transcript'!r}.")


def get_obs_column(
    ldata: LongData,
    column: str,
    *,
    kwarg_name: str = "groupby",
) -> pd.Series:
    """Fetch ``ldata.mod["gene"].obs[column]`` with a friendly error if absent.

    ``kwarg_name`` is the name of the user-facing kwarg this column was
    passed through; surfaced in the error so the user sees which kwarg to fix.
    """
    if column not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"{kwarg_name}={column!r} not in ldata.mod['gene'].obs.columns; "
            f"available: {list(gene_modality(ldata).obs.columns)[:8]}..."
        )
    return gene_modality(ldata).obs[column]


def get_groupby_values(ldata: LongData, groupby: str) -> pd.Series:
    """Back-compat alias around :func:`get_obs_column` with ``kwarg_name='groupby'``."""
    return get_obs_column(ldata, groupby, kwarg_name="groupby")


def dispatch_value_to_modality(
    ldata: LongData,
    value: str,
    *,
    modality_override: Optional[str] = None,
    obs_first: bool = True,
    preference_order: Sequence[str] = DEFAULT_PREFERENCE_ORDER,
) -> tuple[Optional[str], Literal["var", "obs"]]:
    """Resolve where ``value`` lives.

    Returns ``(modality_name, source)``:

    - ``("gene", "var")`` — feature ID found in ``ldata.mod["gene"].var_names``
    - ``("transcript", "var")`` — found in ``ldata.mod["transcript"].var_names``
    - …same for ``junction`` / ``event``
    - ``(None, "obs")`` — column in ``ldata.mod["gene"].obs.columns``

    Parameters
    ----------
    ldata
        The container.
    value
        Identifier to resolve. May be a feature ID OR an obs column.
    modality_override
        If given, **only** check ``ldata.mod[modality_override].var_names``.
        Useful when the same string could match multiple modalities (e.g.
        an Ensembl ID present in both ``gene`` and ``event``'s gene
        component).
    obs_first
        If ``True`` (default), check ``gene.obs.columns`` before searching
        modality var_names. If ``False``, modalities are searched first
        and obs is the last resort. The former is what users typically
        want — ``"leiden"`` should never be misinterpreted as a feature.
    preference_order
        Modality search order when ``modality_override`` is ``None``.
        Defaults to ``(gene, transcript, junction, event)``.

    Raises
    ------
    ValueError
        ``modality_override`` is given but the modality isn't present.
    ValueError
        ``value`` not found anywhere it was permitted to live.
    """
    if modality_override is not None:
        if modality_override not in ldata.mod:
            raise ValueError(
                f"modality_override={modality_override!r} but that modality "
                f"is not present on ldata (have: {sorted(ldata.mod)})."
            )
        if value in ldata.mod[modality_override].var_names:
            return modality_override, "var"
        raise ValueError(
            f"value {value!r} not found in mod[{modality_override!r}].var_names "
            f"(n={ldata.mod[modality_override].n_vars}). Check spelling or drop "
            f"the modality_override kwarg to search other modalities."
        )

    if obs_first and value in gene_modality(ldata).obs.columns:
        return None, "obs"

    for mod_name in preference_order:
        if mod_name not in ldata.mod:
            continue
        if value in ldata.mod[mod_name].var_names:
            return mod_name, "var"

    if not obs_first and value in gene_modality(ldata).obs.columns:
        return None, "obs"

    raise ValueError(
        f"value {value!r} not found in any modality var_names "
        f"({sorted(ldata.mod)!r}) or in ldata.mod['gene'].obs.columns. "
        f"Pass `modality=` to disambiguate, or double-check the ID."
    )


def place_labels(
    ax: Axes,
    x: Iterable[float],
    y: Iterable[float],
    labels: Sequence[str],
    *,
    use_adjusttext: Optional[bool] = None,
    text_kwargs: Optional[Mapping] = None,
    arrow_kwargs: Optional[Mapping] = None,
    fontsize: float = 6.5,
) -> list:
    """Place text labels at ``(x[i], y[i])`` with optional overlap avoidance.

    Parameters
    ----------
    ax
        Axes to draw onto.
    x, y, labels
        Same-length sequences of coordinates and label strings.
    use_adjusttext
        ``True`` requires :mod:`adjustText` and raises
        :class:`ImportError` if missing. ``None`` / ``False`` use plain
        text. This avoids hidden optional-dependency fallbacks.
    text_kwargs
        Forwarded to ``ax.text()``. Defaults: ``fontsize`` from the kwarg
        above.
    arrow_kwargs
        Forwarded as ``arrowprops`` to :func:`adjustText.adjust_text`.
        Defaults to a thin grey line; ignored when adjustText isn't used.
    fontsize
        Convenience default for ``text_kwargs['fontsize']`` so callers
        don't have to construct a dict for the common case.

    Returns
    -------
    list of :class:`matplotlib.text.Text`
        The text artists, so callers can post-process (e.g., set z-order).
    """
    xs = list(x)
    ys = list(y)
    labs = list(labels)
    if len(xs) != len(ys) or len(xs) != len(labs):
        raise ValueError(
            f"place_labels: length mismatch — len(x)={len(xs)}, "
            f"len(y)={len(ys)}, len(labels)={len(labs)}."
        )
    if not labs:
        return []

    txt_kw: dict = {"fontsize": fontsize}
    if text_kwargs:
        txt_kw.update(text_kwargs)
    arr_kw: dict = {"arrowstyle": "-", "color": "grey", "lw": 0.5}
    if arrow_kwargs:
        arr_kw.update(arrow_kwargs)

    if use_adjusttext is not True:
        return [ax.text(xi, yi, lab, **txt_kw) for xi, yi, lab in zip(xs, ys, labs)]

    try:
        from adjustText import adjust_text  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "place_labels(use_adjusttext=True) requires the `adjustText` "
            "package. Install via `pip install adjustText`, or pass "
            "use_adjusttext=False to use plain labels."
        ) from exc

    texts = [ax.text(xi, yi, lab, **txt_kw) for xi, yi, lab in zip(xs, ys, labs)]
    adjust_text(texts, ax=ax, arrowprops=arr_kw)
    return texts


def draw_threshold_lines(
    ax: Axes,
    *,
    vlines: Sequence[float] = (),
    hlines: Sequence[float] = (),
    line_kwargs: Optional[Mapping] = None,
) -> None:
    """Draw configurable vertical/horizontal threshold lines.

    Defaults are deliberately understated (grey, dashed, thin, half-alpha)
    so the lines don't compete with the data; override via ``line_kwargs``.
    """
    kw: dict = {"color": "grey", "linestyle": "--", "linewidth": 0.6, "alpha": 0.7}
    if line_kwargs:
        kw.update(line_kwargs)
    for xv in vlines:
        ax.axvline(xv, **kw)
    for yv in hlines:
        ax.axhline(yv, **kw)


def prepare_ax(
    ax: Optional[Axes],
    *,
    figsize: tuple[float, float],
    frameon: bool = True,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
) -> Axes:
    """Materialize an :class:`Axes`, apply frame/title/labels.

    If ``ax`` is ``None``, a new figure is created at ``figsize``.
    ``frameon=False`` hides all four spines and the ticks — the
    "clean" embedding-style look (cf. ``sc.pl.umap(frameon=False)``).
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


def clean_axis(
    ax: Axes,
    *,
    frameon: bool = True,
    grid: bool = False,
    tick_labelsize: Optional[float] = None,
) -> Axes:
    """Apply the compact scverse-style axis treatment used by scLR plots."""
    if frameon:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
    if grid:
        ax.grid(True, linewidth=0.4, alpha=0.25)
    else:
        ax.grid(False)
    if tick_labelsize is not None:
        ax.tick_params(labelsize=tick_labelsize)
    return ax


def ordered_categories(values: pd.Series | np.ndarray | Sequence) -> list:
    """Return stable category order without hard-coding alphabetical order.

    Ordered categoricals keep their declared order, unordered categoricals
    keep category order, and plain arrays keep first-observed order.
    Missing values are ignored.
    """
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if isinstance(s.dtype, pd.CategoricalDtype):
        present = set(s.dropna().astype(object).tolist())
        return [c for c in s.cat.categories if c in present]
    return list(pd.unique(s.dropna()))


def truncate_labels(labels: Sequence[str], max_len: int = 28) -> list[str]:
    """Truncate long labels for legends and tick labels."""
    out: list[str] = []
    for label in labels:
        text = str(label)
        if max_len > 1 and len(text) > max_len:
            text = text[: max_len - 1] + "…"
        out.append(text)
    return out


def resolve_label_text(
    ldata: LongData,
    gene_ids: Sequence,
    label_col: Optional[str],
    *,
    caller: str,
) -> list[str]:
    """Map gene IDs to display labels via ``ldata.mod['gene'].var[label_col]``.

    Returns the raw ID when ``label_col`` is ``None``, and for any gene
    absent from ``var`` or carrying a missing value there — a symbol
    table is rarely complete, and an unlabelled point is more useful
    than a failed figure. A ``label_col`` that does not exist at all
    still raises, since that is a typo rather than sparse annotation.
    """
    ids = [str(g) for g in gene_ids]
    if label_col is None:
        return ids
    var = gene_modality(ldata).var
    if label_col not in var.columns:
        raise ValueError(
            f"{caller}: label_col={label_col!r} not in ldata.mod['gene'].var "
            f"columns; available: {list(var.columns)[:8]}."
        )
    labels = var[label_col].reindex(ids)
    return [gid if pd.isna(val) else str(val) for gid, val in zip(ids, labels)]


def spring_layout(
    nodes: Sequence[str],
    edges: pd.DataFrame,
    *,
    k: float = 1.0,
    n_iter: int = 50,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Fruchterman-Reingold force-directed layout in pure numpy.

    Nodes repel each other by ``optimal_dist ** 2 / distance`` and
    connected pairs attract by ``distance ** 2 / optimal_dist``, with the
    step size annealed by 5 % per iteration. Coordinates are centred and
    scaled into roughly ``[-1, 1]``.

    networkx is not a dependency, so this mirrors a default
    ``nx.spring_layout(seed=0)`` qualitatively rather than exactly.
    Cost is O(n²) per iteration; intended for the tens-to-hundreds of
    nodes a readable network panel can hold.

    Parameters
    ----------
    nodes
        Node names, in the order coordinates are keyed by.
    edges
        Edge table with ``feature1`` / ``feature2`` columns. Pairs naming
        a node outside ``nodes`` are ignored.
    k
        Spring constant; ``optimal_dist = k / sqrt(n_nodes)``.
    n_iter, seed
        Iteration count and seed for the initial random placement.

    Returns
    -------
    Mapping of node name to ``(x, y)``. Empty when ``nodes`` is empty.
    """
    nodes = list(nodes)
    if not nodes:
        return {}
    rng = np.random.default_rng(seed)
    n = len(nodes)
    pos = rng.uniform(-1.0, 1.0, size=(n, 2))
    idx = {g: i for i, g in enumerate(nodes)}
    el_rows = [
        (idx[a], idx[b])
        for a, b in zip(edges["feature1"], edges["feature2"])
        if a in idx and b in idx
    ]
    el = np.array(el_rows, dtype=np.int64).reshape(-1, 2)

    optimal_dist = k / np.sqrt(n)
    temp = 0.1
    for _ in range(n_iter):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta**2).sum(axis=2)) + 1e-9
        repulsion = (optimal_dist**2) / dist
        np.fill_diagonal(repulsion, 0.0)
        disp = ((delta / dist[..., None]) * repulsion[..., None]).sum(axis=1)
        if el.size:
            a_ix, b_ix = el[:, 0], el[:, 1]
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


def add_text_outline(texts: Sequence, *, linewidth: float = 2.0, color: str = "white") -> None:
    """Give matplotlib text artists a subtle outline for dense plots."""
    effect = [patheffects.withStroke(linewidth=linewidth, foreground=color)]
    for text in texts:
        text.set_path_effects(effect)


def is_categorical(values: pd.Series) -> bool:
    """Return True if ``values`` should be treated as categorical for plotting.

    True when dtype is :class:`pandas.CategoricalDtype`, ``object``, or
    ``bool``. False for numeric (int/float) dtypes. This is the
    canonical test used by ``spatial`` and ``switch_plot`` to decide
    whether to bin/group vs. continuously color.
    """
    if isinstance(values.dtype, pd.CategoricalDtype):
        return True
    if values.dtype == bool:
        return True
    if values.dtype == object:
        return True
    return False


def bin_continuous(
    values: np.ndarray,
    *,
    n_bins: int,
    strategy: Literal["deciles", "equal_width", "equal_count"] = "deciles",
) -> tuple[np.ndarray, np.ndarray]:
    """Bin a continuous 1-D array into ``n_bins`` groups.

    Returns ``(bin_idx, bin_centers)``: ``bin_idx[i]`` is the integer
    bin (0..n_bins-1) that ``values[i]`` falls into, and ``bin_centers``
    has shape ``(n_bins,)`` with the central value for each bin (useful
    for plotting x-positions).

    Strategy semantics:

    - ``"deciles"`` — quantile bins (so each bin holds ~equal sample
      count). Edges are the ``n_bins+1`` quantiles.
    - ``"equal_width"`` — uniform bin width over the value range.
    - ``"equal_count"`` — alias for ``"deciles"`` (kept for users who
      think in those terms).

    NaN inputs are placed in bin ``-1`` (not in any bin); callers
    typically mask those out.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be ≥ 1, got {n_bins}.")
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError(
            "bin_continuous: all values are NaN/inf; nothing to bin."
        )

    if strategy in ("deciles", "equal_count"):
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(arr[finite], qs)
        # Collapse duplicate edges (ties) and fall back to equal_width
        # if uniqueness can't preserve n_bins bins.
        unique_edges = np.unique(edges)
        if unique_edges.size < n_bins + 1:
            edges = np.linspace(arr[finite].min(), arr[finite].max(), n_bins + 1)
    elif strategy == "equal_width":
        edges = np.linspace(arr[finite].min(), arr[finite].max(), n_bins + 1)
    else:
        raise ValueError(
            f"unknown bin strategy {strategy!r}; expected one of "
            f"'deciles', 'equal_width', 'equal_count'."
        )

    # Slight nudge so the rightmost value lands inside the last bin
    # rather than overflowing it.
    edges[-1] = np.nextafter(edges[-1], np.inf)
    idx = np.full(arr.shape, -1, dtype=int)
    idx[finite] = np.clip(
        np.searchsorted(edges, arr[finite], side="right") - 1, 0, n_bins - 1
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    return idx, centers
