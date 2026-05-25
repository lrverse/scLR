"""Velocity visualisation — thin wrappers over :mod:`scvelo.pl`.

Two plots that span the gene-vs-transcript axis cleanly:

- :func:`velocity_stream` — UMAP (or any embedding) overlaid with
  cell-level velocity arrows / streamlines. Works for either modality;
  ``level=`` selects.

- :func:`velocity_phase` — per-feature phase portrait (u vs s scatter
  + fitted steady-state line). Works for one ``feature_id`` at a time;
  the feature can be a gene (``level="gene"``) or a transcript
  (``level="transcript"``).

Both functions are deliberately thin — scVelo's plots are battle-tested
and there's no point reimplementing them. scLR's wrapper layer:

- Lifts the modality from ``LongData`` (no AnnData-juggling for users)
- Honours scLR's ``show`` / ``save`` finalize convention
- Adds source-attribution title text when ``show_title=True``
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal, Optional, Union

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._constants import GENE, TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_ax, _finalize_fig


__all__ = ["velocity_phase", "velocity_stream"]


VelocityLevel = Literal["gene", "transcript"]
StreamKind = Literal["stream", "grid", "arrow"]


def velocity_stream(
    ldata: LongData,
    *,
    level: VelocityLevel = "transcript",
    basis: str = "X_umap",
    kind: StreamKind = "stream",
    color: Optional[str] = None,
    palette: Optional[Union[str, dict]] = None,
    cmap: str = "RdBu_r",
    density: float = 1.0,
    smooth: float = 0.5,
    arrow_length: float = 5.0,
    arrow_size: float = 2.0,
    arrow_color: str = "black",
    legend_loc: Optional[str] = "right margin",
    title: Optional[str] = None,
    figsize: tuple[float, float] = (6, 6),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Cell-level velocity overlay on a 2D embedding (UMAP / PCA / etc.).

    Parameters
    ----------
    ldata
        Container with the chosen ``level`` modality and a populated
        velocity graph (run :func:`sclr.tl.gene_velocity` or
        :func:`sclr.tl.isoform_velocity` first).
    level
        Modality to plot on. Default ``"transcript"`` (the long-read
        niche). ``"gene"`` for gene-level velocity.
    basis
        Embedding key on ``mod[level].obsm`` (default ``"X_umap"``).
    kind
        Visualisation kind — ``"stream"`` (default, streamlines),
        ``"grid"`` (gridded arrows), or ``"arrow"`` (per-cell arrows).
        Maps directly to scvelo's three embedding-visualisation
        functions.
    color
        Cell colouring. Pass an ``obs`` column name (categorical or
        continuous) or any scVelo-accepted spec. ``None`` defers to
        scVelo's default.
    palette
        Forwarded to scvelo when ``color`` is categorical.
    cmap
        Forwarded to scvelo when ``color`` is continuous.
    density, smooth, arrow_length, arrow_size, arrow_color
        Forwarded to the underlying scvelo function (default values
        chosen to match scvelo's own defaults). Note: each ``kind``
        only forwards the kwargs that the corresponding scvelo function
        accepts — ``kind="stream"`` does NOT use ``arrow_length`` (no
        such param on :func:`scvelo.pl.velocity_embedding_stream`), and
        ``kind="arrow"`` does NOT use ``smooth`` or ``arrow_color``.
        See :func:`scvelo.pl.velocity_embedding_stream`,
        :func:`scvelo.pl.velocity_embedding_grid`, and
        :func:`scvelo.pl.velocity_embedding` (scvelo>=0.3).
    legend_loc
        Forwarded to scvelo. ``None`` hides the legend.
    title
        Override the auto-derived title.
    figsize, ax, show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ImportError
        scVelo not installed.
    ValidationError
        ``level`` unknown; modality missing; ``basis`` not on the
        modality's ``obsm``; velocity graph not present (i.e.
        :func:`tl.gene_velocity` / :func:`tl.isoform_velocity` not yet
        run).
    """
    scv = _import_scvelo()
    ad = _resolve_modality(ldata, level=level, caller="pl.velocity_stream")
    _check_velocity_ready(ad, basis=basis, caller="pl.velocity_stream")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    dispatch = {
        "stream": scv.pl.velocity_embedding_stream,
        "grid": scv.pl.velocity_embedding_grid,
        "arrow": scv.pl.velocity_embedding,
    }
    if kind not in dispatch:
        raise ValidationError(
            f"pl.velocity_stream: kind={kind!r}; expected one of "
            f"{list(dispatch)!r}."
        )
    plot_fn = dispatch[kind]

    # scVelo's three embedding plotters accept overlapping but not
    # identical kwargs. Build the kwarg dict per ``kind`` rather than
    # silently dropping mismatches — that way users see the kwargs
    # that actually get forwarded.
    common: dict = dict(
        basis=basis,
        color=color,
        palette=palette,
        color_map=cmap,
        legend_loc=legend_loc,
        ax=ax,
        show=False,
    )
    # Per-kind kwarg whitelist — scvelo's three plotters accept
    # overlapping-but-non-identical kwargs. Forwarding the wrong
    # kwarg raises an unhelpful AttributeError deep in matplotlib;
    # validate up-front.
    if kind == "stream":
        plot_kwargs = dict(
            common,
            density=density, smooth=smooth,
            arrow_color=arrow_color, arrow_size=arrow_size,
        )
    elif kind == "grid":
        plot_kwargs = dict(
            common,
            density=density, smooth=smooth,
            arrow_length=arrow_length,
            arrow_size=arrow_size,
            arrow_color=arrow_color,
        )
    else:   # kind == "arrow" (per-cell arrows)
        plot_kwargs = dict(
            common,
            density=density,
            arrow_length=arrow_length,
            arrow_size=arrow_size,
        )
    plot_fn(ad, **plot_kwargs)

    if title is not None:
        ax.set_title(title)
    elif ax.get_title() == "":
        ax.set_title(f"velocity ({level}) — {kind} on {basis}", fontsize=10)
    return _finalize_ax(ax, show=show, save=save)


def velocity_phase(
    ldata: LongData,
    feature_id: Union[str, Iterable[str]],
    *,
    level: VelocityLevel = "transcript",
    color: Optional[str] = None,
    color_map: str = "RdBu_r",
    colorbar: bool = True,
    legend_loc: Optional[str] = "best",
    legend_fontsize: Optional[float] = None,
    ncols: int = 2,
    figsize: Optional[tuple[float, float]] = None,
    fig: Optional[Figure] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Figure:
    """Per-feature phase portrait: unspliced (u) vs spliced (s) per cell.

    For one (or several) feature(s), shows:

    - cells as dots in (s, u) space,
    - the fitted steady-state line (``u = γ·s``),
    - cell colouring by ``color`` (e.g. a cluster column).

    Each feature gets its own subplot when multiple are passed.

    Parameters
    ----------
    ldata
        Container with the chosen modality + velocity fits.
    feature_id
        A single feature ID (gene_id at ``level="gene"`` or tx_id at
        ``level="transcript"``) OR an iterable of feature IDs for a
        grid of subplots.
    level
        Modality. Default ``"transcript"``.
    color
        Cell colouring (typically a cluster ``obs`` column).
    color_map
        Continuous colormap for ``color`` if numeric.
    colorbar
        Show colorbar when ``color`` is continuous.
    legend_loc, legend_fontsize
        Forwarded to :func:`scvelo.pl.velocity`.
    ncols
        Subplot grid width when multiple ``feature_id`` are given.
    figsize, fig, show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ImportError
        scVelo not installed.
    ValidationError
        ``level`` unknown; ``feature_id`` not in modality var_names;
        velocity fits absent.
    """
    scv = _import_scvelo()
    ad = _resolve_modality(ldata, level=level, caller="pl.velocity_phase")
    _check_velocity_ready(ad, basis=None, caller="pl.velocity_phase")

    if isinstance(feature_id, str):
        feature_list = [feature_id]
    else:
        feature_list = list(feature_id)
    if not feature_list:
        raise ValidationError(
            "pl.velocity_phase: feature_id list is empty."
        )
    missing = [f for f in feature_list if f not in ad.var_names]
    if missing:
        raise ValidationError(
            f"pl.velocity_phase: feature(s) not in mod[{level!r}].var_names: "
            f"{missing!r}."
        )

    n = len(feature_list)
    nrows = (n + ncols - 1) // ncols
    if fig is None:
        if figsize is None:
            figsize = (4.5 * ncols, 4.0 * nrows)
        fig = plt.figure(figsize=figsize)

    # scvelo.pl.velocity draws to gcf/gca; let it manage subplots
    # via its own ncols arg (which it supports natively).
    scv.pl.velocity(
        ad,
        var_names=feature_list,
        color=color,
        color_map=color_map,
        colorbar=colorbar,
        legend_loc=legend_loc,
        legend_fontsize=legend_fontsize,
        ncols=ncols,
        show=False,
    )
    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _import_scvelo():
    """Import scVelo, friendly ImportError pointing to the extras group."""
    try:
        import scvelo as scv
    except ImportError as exc:
        raise ImportError(
            "pl.velocity_* require scvelo. Install via "
            "`pip install sclr[velocity]` (pulls scvelo>=0.3)."
        ) from exc
    return scv


def _resolve_modality(
    ldata: LongData, *, level: VelocityLevel, caller: str,
):
    """Return ``ldata.gene`` or ``ldata.tx`` based on ``level``."""
    if level == GENE:
        if GENE not in ldata.mod:
            raise ValidationError(
                f"{caller}: mod[{GENE!r}] not present on ldata."
            )
        return ldata.gene
    if level == TRANSCRIPT:
        if TRANSCRIPT not in ldata.mod:
            raise ValidationError(
                f"{caller}: mod[{TRANSCRIPT!r}] not present on ldata."
            )
        return ldata.tx
    raise ValidationError(
        f"{caller}: level={level!r}; expected 'gene' or 'transcript'."
    )


def _check_velocity_ready(ad, *, basis: Optional[str], caller: str) -> None:
    """Validate that scVelo has already run on this modality."""
    if "velocity" not in ad.layers:
        raise ValidationError(
            f"{caller}: layers['velocity'] missing on the modality. Run "
            "sclr.tl.gene_velocity(ldata) or sclr.tl.isoform_velocity(ldata) "
            "first."
        )
    if basis is not None and basis not in ad.obsm:
        raise ValidationError(
            f"{caller}: obsm[{basis!r}] not present on the modality. "
            "Compute a 2D embedding (sc.tl.umap / sc.tl.pca with n_pcs=2) "
            "before plotting."
        )
