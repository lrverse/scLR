"""RNA-editing visualisation — ``editing_track`` and ``editing_pie``.

Two complementary views of :data:`~sclr._constants."editing"` modality
data (typically populated via :func:`sclr.bam.recover_editing_from_bam`):

- :func:`editing_track` — per-gene-body lollipop track. Each editing
  site is a vertical stem at its genomic position; stem **height** =
  the mean (or per-group mean) editing ratio across cells; stem **dot
  colour** encodes either the mean ratio (continuous) or the site's
  region (categorical). Composable with :func:`sclr.pl.tracks` via the
  shared :class:`~ggtracks.GenomicMapper`.

- :func:`editing_pie` — per-site molecular composition (edited vs
  unedited reads) faceted by a categorical ``groupby``. Mirrors the
  SiT-style "what fraction of molecules at this site is edited in each
  cell type" summary, but works for any single site (or a small set of
  sites passed in) and any ``obs`` partitioning.

Both functions read from ``mod['editing']`` directly — they do not
require a prior ``tl.*`` call — and degrade gracefully when fields like
``var['region']`` aren't populated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

import ggplot2_py as gg

from ggtracks import GenomicMapper
from sclr.pl._coords import mapper_from_gene
from lrdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_cmap, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    get_obs_column,
    ordered_categories,
    require_catalog,
)
from ggtracks import scale_x_genomic, track_palettes, theme_tracks, PUB_BASE_SIZE
from ggtracks import finalize_gg, natural_height

__all__ = ["editing_pie", "editing_track"]


StemColorBy = Literal["mean_ratio", "region", "edit_type"]
PieMode = Literal["molecule", "cell"]


# ---------------------------------------------------------------------------
# editing_track
# ---------------------------------------------------------------------------


def editing_track(
    ldata: LongData,
    gene: str,
    *,
    groupby: Optional[str] = None,
    mapper: Optional[GenomicMapper] = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    collapse_introns: bool = True,
    min_coverage: int = 1,
    color_by: "StemColorBy" = "mean_ratio",
    cmap: str = "magma",
    palette: str = "stallion",
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = 1.0,
    stem_linewidth: float = 0.8,
    marker_size: float = 2.2,
    show_zero_line: bool = True,
    title: Optional[str] = None,
    base_size: float = PUB_BASE_SIZE,
    show: bool = True,
    save: Union[str, Path, None] = None,
):
    """Per-gene-body lollipop track of RNA-editing sites (Biobabel grammar).

    Each editing site of ``gene`` is a vertical stem (``geom_segment`` from
    0 to its per-(group) mean editing ratio) topped by a dot
    (``geom_point``), placed at its **genomic** position over the
    intron-compressed ``scale_x_genomic`` axis. Colour encodes
    ``color_by`` (continuous ``"mean_ratio"`` via ``cmap``, or categorical
    ``"region"``/``"edit_type"``) — or the group when ``groupby`` is set.

    Returns a composable ``ggplot`` (was a matplotlib ``Axes``). The
    per-site mean-ratio computation is unchanged.

    Parameters
    ----------
    ldata
        Container with an ``editing`` modality and a catalog.
    gene
        Gene whose editing sites are drawn, as a ``gene_id``.
    groupby
        ``obs`` column. When set, colour encodes the group and each
        site gets one stem per group, overriding ``color_by``.
    mapper
        Pre-built :class:`GenomicMapper` to share an x-axis with other
        panels. ``None`` derives one from the gene span.
    intron_mode, intron_scale, target_gap_width, collapse_introns
        Intron-compression controls — editing sites are often intronic,
        so how introns are drawn changes what is visible.
    min_coverage
        Drop (site, group) combinations with fewer reads than this; a
        ratio from one or two reads is noise.
    color_by
        Without ``groupby``: ``"mean_ratio"`` (continuous, via
        ``cmap``), or ``"region"`` / ``"edit_type"`` (categorical, via
        ``palette``).
    cmap, palette
        Colormap for the continuous encoding and palette for the
        categorical one.
    vmin, vmax
        Colour limits for ``"mean_ratio"``. The ``0``–``1`` default
        keeps panels comparable across genes instead of rescaling to
        each gene's own range.
    stem_linewidth, marker_size
        Stem width and dot size of each lollipop.
    show_zero_line
        Draw the baseline at ratio 0.
    title
        Plot title; ``None`` uses the gene.
    base_size
        ggtracks base font size.
    show, save
        Display the plot, and/or write it to this path.

    Returns
    -------
    GGPlot
    """
    require_catalog(ldata, "editing_track")
    if "editing" not in ldata.mod:
        raise ValueError("pl.editing_track requires modality 'editing'.")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValueError(f"pl.editing_track: gene={gene!r} not in catalog.genes.")
    if color_by not in ("mean_ratio", "region", "edit_type"):
        raise ValueError(
            f"pl.editing_track: color_by={color_by!r}; expected "
            "'mean_ratio', 'region', or 'edit_type'."
        )
    ed = ldata.mod["editing"]
    if "gene_id" not in ed.var.columns:
        raise ValueError("pl.editing_track: mod['editing'].var has no 'gene_id' column.")
    sub_var = ed.var[ed.var["gene_id"].astype(str) == str(gene)].copy()
    if sub_var.empty:
        raise ValueError(f"pl.editing_track: no editing sites for gene {gene!r}.")
    if mapper is None:
        mapper = mapper_from_gene(
            cat, gene, intron_mode=intron_mode, intron_scale=intron_scale,
            target_gap_width=target_gap_width, collapse_introns=collapse_introns,
        )

    # --- per-site mean editing ratio (per group), unchanged data logic ---
    site_ids = list(sub_var.index)
    edited, unedited = _site_layers_dense(ed, site_ids)
    total = edited + unedited
    coverage_mask = total >= min_coverage
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(coverage_mask, edited / total, np.nan)
    if groupby is None:
        per_group = _mean_ratio_per_panel(ratio=ratio, coverage_mask=coverage_mask)[None, :]
        panel_labels = ["all"]
    else:
        groups = get_obs_column(ldata, groupby, kwarg_name="groupby")
        panel_labels = [str(g) for g in ordered_categories(groups)]
        per_group = np.stack([
            _mean_ratio_per_panel(
                ratio=ratio[(groups == g).to_numpy()],
                coverage_mask=coverage_mask[(groups == g).to_numpy()],
            ) for g in panel_labels
        ], axis=0)

    positions = sub_var["pos"].astype(int).to_numpy()
    regions = (sub_var["region"].astype(str).to_numpy()
               if "region" in sub_var.columns else np.array([""] * len(sub_var)))
    edit_types = ((sub_var["ref_base"].astype(str) + ">" + sub_var["alt_base"].astype(str)).to_numpy()
                  if {"ref_base", "alt_base"}.issubset(sub_var.columns)
                  else np.array([""] * len(sub_var)))

    rows = []
    for p_i, panel in enumerate(panel_labels):
        for j in range(len(positions)):
            y = per_group[p_i, j]
            if not np.isfinite(y):
                continue
            rows.append({"pos": int(positions[j]), "y0": 0.0, "ratio": float(y),
                         "group": panel, "region": str(regions[j]),
                         "edit_type": str(edit_types[j])})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            f"pl.editing_track: no editing site of {gene!r} reached "
            f"min_coverage={min_coverage} in any group."
        )

    if groupby is not None:
        color_col, discrete = "group", True
    elif color_by == "region":
        color_col, discrete = "region", True
    elif color_by == "edit_type":
        color_col, discrete = "edit_type", True
    else:
        color_col, discrete = "ratio", False

    p = gg.ggplot(df)
    if show_zero_line:
        p = p + gg.geom_hline(yintercept=0.0, colour="lightgrey", linewidth=0.4)
    p = (
        p
        + gg.geom_segment(gg.aes(x="pos", xend="pos", y="y0", yend="ratio", colour=color_col),
                          linewidth=stem_linewidth, alpha=0.75)
        + gg.geom_point(gg.aes(x="pos", y="ratio", colour=color_col), size=marker_size)
        + scale_x_genomic(mapper, n_breaks=4)
    )
    if discrete:
        levels = list(dict.fromkeys(df[color_col]))
        p = p + gg.scale_colour_manual(
            values=dict(zip(levels, track_palettes(palette, n=len(levels)))), name=color_col)
    else:
        p = p + gg.scale_color_viridis_c(
            option=cmap, direction=-1,
            limits=(vmin if vmin is not None else 0.0, vmax if vmax is not None else 1.0),
            name="mean ratio")
    p = (
        p
        + gg.labs(title=title or f"{gene} — RNA editing", x="Genomic position",
                  y="mean editing ratio")
        + theme_tracks(base_size)
    )
    return finalize_gg(p, show=show, save=save, height=natural_height(p) + 1.2)


def editing_pie(
    ldata: LongData,
    sites: Union[str, Sequence[str]],
    groupby: str,
    *,
    mode: PieMode = "molecule",
    cell_edited_threshold: float = 0.5,
    min_coverage: int = 1,
    show_no_coverage: bool = True,
    donut: bool = False,
    donut_width: float = 0.35,
    palette: PaletteSpec = None,
    ncols: int = 3,
    annotate: bool = True,
    annotate_threshold: float = 0.05,
    annotate_format: str = "{label}\n{pct:.0%}",
    legend: bool = True,
    figsize: Optional[tuple[float, float]] = None,
    fig: Optional[Figure] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Figure:
    """Per-group pie of edited / unedited / no-coverage composition.

    Two modes:

    - ``mode="molecule"`` (default) — counts come from
      ``layers['edited']`` / ``layers['unedited']``. Each pie slice
      reports the **fraction of molecules** in that group that were
      called edited vs unedited. ``no_coverage`` is not meaningful at
      molecule granularity and is omitted regardless of
      ``show_no_coverage``.

    - ``mode="cell"`` — each cell is classified by its per-site ratio:
      edited (ratio ≥ ``cell_edited_threshold``), unedited (ratio <
      threshold), or no-coverage (total < ``min_coverage``). The pie
      then reports the **fraction of cells** in each bucket. Use this
      when you want a categorical view that matches dot-plot intuition.

    Parameters
    ----------
    ldata
        Container with ``mod['editing']`` (and its ``edited`` / ``unedited``
        layers).
    sites
        A single site ID OR a list of site IDs (must all live in
        ``mod['editing'].var_names``). When multiple sites are passed,
        molecule / cell counts are pooled across them — useful for the
        "all CDS sites of gene X" summary. Pass a list of length 1 when
        you want a single-site pie but prefer the list interface.
    groupby
        ``ldata.mod["gene"].obs`` column carrying the categorical partitioning.
    mode
        ``"molecule"`` or ``"cell"``; see above.
    cell_edited_threshold
        Ratio cutoff used by ``mode="cell"`` to call a cell "edited".
        Default ``0.5`` — strictly more edited than unedited molecules.
    min_coverage
        Per-(cell, site) total below which the cell contributes to the
        ``no_coverage`` bucket (``mode="cell"`` only).
    show_no_coverage
        Include a ``"no coverage"`` slice in ``mode="cell"`` pies.
        Ignored in ``mode="molecule"``. Default True.
    donut, donut_width
        Render donuts of the given hole-width fraction instead of pies.
    palette
        Mapping / sequence / name; default uses an editing-conscious
        3-colour scheme (red = edited, grey = unedited, light grey =
        no coverage). Pass an explicit mapping to override.
    ncols
        Grid width for per-group facets.
    annotate, annotate_threshold, annotate_format
        See :func:`sclr.pl.apa_pie`.
    legend
        Draw a figure-level legend.
    figsize, fig, show, save
        Standard finalize.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        Editing modality missing; sites not in ``mod['editing']``;
        ``mode`` unknown; ``groupby`` missing; ``donut_width`` invalid.
    """
    if "editing" not in ldata.mod:

        raise ValueError("pl.editing_pie" + f" requires modality {'editing'!r}.")
    ed = ldata.mod["editing"]
    if mode not in ("molecule", "cell"):
        raise ValueError(
            f"pl.editing_pie: mode={mode!r}; expected 'molecule' or 'cell'."
        )
    if donut and not (0.0 < donut_width < 1.0):
        raise ValueError(
            f"pl.editing_pie: donut_width={donut_width!r}; expected a value in (0, 1)."
        )
    if "edited" not in ed.layers or "unedited" not in ed.layers:
        raise ValueError(
            "pl.editing_pie: mod['editing'] is missing the required "
            "'edited' / 'unedited' layers. Re-run "
            "sclr.bam.recover_editing_from_bam to (re-)build it."
        )
    sites_list = [sites] if isinstance(sites, str) else list(sites)
    bad = [s for s in sites_list if s not in ed.var_names]
    if bad:
        raise ValueError(
            f"pl.editing_pie: sites not in mod['editing'].var_names: {bad!r}."
        )
    groups = get_obs_column(ldata, groupby, kwarg_name="groupby")
    group_labels = [str(g) for g in ordered_categories(groups)]
    group_arr = groups.to_numpy()

    edited, unedited = _site_layers_dense(ed, sites_list)

    if mode == "molecule":
        slice_keys = ["edited", "unedited"]
        per_group = np.zeros((len(group_labels), 2), dtype=np.float64)
        per_group_counts: Optional[np.ndarray] = np.zeros(
            (len(group_labels), 2), dtype=np.float64,
        )
        for i, g in enumerate(group_labels):
            mask = (group_arr == g)
            if not mask.any():
                continue
            e_sum = float(edited[mask].sum())
            u_sum = float(unedited[mask].sum())
            total = e_sum + u_sum
            per_group_counts[i] = [e_sum, u_sum]
            if total > 0:
                per_group[i] = [e_sum / total, u_sum / total]
    else:
        # cell mode — per-cell ratio across the pooled site set
        per_cell_e = edited.sum(axis=1)
        per_cell_u = unedited.sum(axis=1)
        per_cell_t = per_cell_e + per_cell_u
        with np.errstate(invalid="ignore", divide="ignore"):
            per_cell_r = np.where(
                per_cell_t >= min_coverage, per_cell_e / per_cell_t, np.nan,
            )
        slice_keys = (
            ["edited", "unedited", "no coverage"]
            if show_no_coverage else ["edited", "unedited"]
        )
        per_group = np.zeros((len(group_labels), len(slice_keys)), dtype=np.float64)
        per_group_counts = np.zeros(
            (len(group_labels), len(slice_keys)), dtype=np.float64,
        )
        for i, g in enumerate(group_labels):
            mask = (group_arr == g)
            if not mask.any():
                continue
            r = per_cell_r[mask]
            n = int(mask.sum())
            n_edited = int(np.sum(r >= cell_edited_threshold))
            n_unedited = int(np.sum(r < cell_edited_threshold))
            n_nocov = int(np.sum(np.isnan(r)))
            if show_no_coverage:
                buckets = [n_edited, n_unedited, n_nocov]
            else:
                buckets = [n_edited, n_unedited]
                n -= n_nocov
            per_group_counts[i] = buckets
            if n > 0:
                per_group[i] = np.array(buckets, dtype=np.float64) / float(n)

    color_map = _resolve_editing_palette(slice_keys, palette)
    colors = [color_map[k] for k in slice_keys]
    pretty_labels = [_pretty_slice(k) for k in slice_keys]

    n = len(group_labels)
    nrows = (n + ncols - 1) // ncols
    if fig is None:
        if figsize is None:
            figsize = (2.1 * ncols, 2.1 * nrows + (0.5 if legend else 0))
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    else:
        axes = fig.subplots(nrows, ncols, squeeze=False)
    axes_flat = axes.ravel()

    for i, group_name in enumerate(group_labels):
        ax = axes_flat[i]
        _draw_editing_pie(
            ax=ax,
            proportions=per_group[i],
            counts=per_group_counts[i],
            labels=pretty_labels,
            colors=colors,
            donut=donut,
            donut_width=donut_width,
            annotate=annotate,
            annotate_threshold=annotate_threshold,
            annotate_format=annotate_format,
            title=group_name,
        )
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_axis_off()

    if legend:
        handles = [
            plt.Line2D(
                [], [], marker="o", linestyle="",
                markerfacecolor=c, markeredgecolor="white",
                markersize=6, label=pretty,
            )
            for pretty, c in zip(pretty_labels, colors)
        ]
        fig.legend(
            handles=handles,
            loc="center left", bbox_to_anchor=(1.0, 0.5),
            frameon=False,
            title="status",
        )

    site_str = (
        sites_list[0] if len(sites_list) == 1
        else f"{len(sites_list)} sites pooled"
    )
    suptitle = (
        f"editing @ {site_str} — {groupby} "
        f"({'molecule' if mode == 'molecule' else 'cell'} view)"
    )
    fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.97 if legend else 1.0, 0.96))
    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# editing_track internals
# ---------------------------------------------------------------------------


class _StemColorResolver:
    """Bundle per-stem colour resolution + the legend/colorbar carriers.

    Exactly one of ``per_panel_colors`` (one colour per group panel),
    ``per_site_colors`` (one colour per site, categorical), or
    ``continuous_values`` (per-site scalar fed through ``continuous_cmap``)
    is non-None — chosen by :func:`_resolve_stem_colors` from the
    ``color_by`` / ``groupby`` combination.
    """

    def __init__(
        self,
        *,
        per_panel_colors: Optional[np.ndarray] = None,
        per_site_colors: Optional[np.ndarray] = None,
        legend_handles: Optional[list] = None,
        colorbar_norm: Optional[Normalize] = None,
        continuous_cmap: Optional[str] = None,
        continuous_values: Optional[np.ndarray] = None,
    ) -> None:
        # Exactly one of (per_panel_colors, per_site_colors, continuous_values)
        # is non-None. The rest are unused by the per-stem getter.
        self._per_panel = per_panel_colors
        self._per_site = per_site_colors
        self._cont_vals = continuous_values
        self._cmap = continuous_cmap
        self.legend_handles = legend_handles or []
        self.colorbar_norm = colorbar_norm

    def dot_color_for(self, *, panel_idx: int, site_idx: int) -> str:
        """Return the dot colour (hex string) for the requested ``(panel, site)``."""
        if self._per_panel is not None:
            return str(self._per_panel[panel_idx])
        if self._per_site is not None:
            return str(self._per_site[site_idx])
        v = float(self._cont_vals[site_idx]) if self._cont_vals is not None else np.nan
        if not np.isfinite(v):
            return "#cccccc"
        cmap = resolve_cmap(self._cmap)
        norm = self.colorbar_norm
        from matplotlib.colors import to_hex
        return to_hex(cmap(norm(v)))


def _resolve_stem_colors(
    *,
    per_group: Optional[np.ndarray],
    regions: np.ndarray,
    edit_types: np.ndarray,
    color_by: StemColorBy,
    cmap: str,
    palette: PaletteSpec,
    vmin: float,
    vmax: float,
    panel_labels: Optional[list[str]],
) -> _StemColorResolver:
    """Build a :class:`_StemColorResolver` for the chosen colouring scheme.

    Group mode (``panel_labels is not None``) wins over ``color_by``;
    otherwise ``color_by`` selects between continuous ``"mean_ratio"`` and
    the categorical ``"region"`` / ``"edit_type"`` palettes. Sites whose
    region / edit_type is missing fall back to a neutral ``#cccccc``.
    """
    if panel_labels is not None:
        # Group mode: one colour per panel (group), legend from group palette.
        color_map = resolve_palette(panel_labels, palette)
        per_panel = np.array([color_map[g] for g in panel_labels])
        handles = [
            plt.Line2D(
                [], [], marker="o", linestyle="",
                markerfacecolor=color_map[g], markeredgecolor="black",
                markersize=7, label=str(g),
            )
            for g in panel_labels
        ]
        return _StemColorResolver(
            per_panel_colors=per_panel, legend_handles=handles,
        )
    if color_by == "region":
        cats = sorted({str(r) for r in regions if str(r)})
        color_map = resolve_palette(cats, palette)
        per_site = np.array(
            [color_map.get(str(r), "#cccccc") for r in regions]
        )
        handles = [
            plt.Line2D(
                [], [], marker="o", linestyle="",
                markerfacecolor=color_map[c], markeredgecolor="black",
                markersize=7, label=c,
            )
            for c in cats
        ]
        return _StemColorResolver(
            per_site_colors=per_site, legend_handles=handles,
        )
    if color_by == "edit_type":
        cats = sorted({str(e) for e in edit_types if str(e) and str(e) != ">"})
        color_map = resolve_palette(cats, palette)
        per_site = np.array(
            [color_map.get(str(e), "#cccccc") for e in edit_types]
        )
        handles = [
            plt.Line2D(
                [], [], marker="o", linestyle="",
                markerfacecolor=color_map[c], markeredgecolor="black",
                markersize=7, label=c,
            )
            for c in cats
        ]
        return _StemColorResolver(
            per_site_colors=per_site, legend_handles=handles,
        )
    # mean_ratio: continuous colormap
    return _StemColorResolver(
        continuous_values=per_group if per_group is not None else None,
        continuous_cmap=cmap,
        colorbar_norm=Normalize(vmin=vmin, vmax=vmax),
    )


def _site_layers_dense(
    ed, site_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(edited, unedited)`` dense float64 arrays restricted to sites.

    ``ed`` is the editing modality (``ldata.mod['editing']``,
    :class:`~anndata.AnnData`); densifies sparse layers on demand.
    """
    idx = [ed.var_names.get_loc(s) for s in site_ids]
    e = ed.layers["edited"][:, idx]
    u = ed.layers["unedited"][:, idx]
    e_dense = e.toarray() if sp.issparse(e) else np.asarray(e)
    u_dense = u.toarray() if sp.issparse(u) else np.asarray(u)
    return e_dense.astype(np.float64), u_dense.astype(np.float64)


def _mean_ratio_per_panel(
    *, ratio: np.ndarray, coverage_mask: np.ndarray,
) -> np.ndarray:
    """Per-site mean of ratio, ignoring NaN (cells below ``min_coverage``)."""
    n_cells, n_sites = ratio.shape
    if n_cells == 0:
        return np.full(n_sites, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(ratio, axis=0)
    # nanmean over an all-NaN column yields NaN; that's the correct "no
    # data for this site in this panel" signal.
    if not coverage_mask.any():
        return np.full(n_sites, np.nan, dtype=np.float64)
    return m


def _draw_region_strip(
    *,
    ax: Axes,
    disp_x: np.ndarray,
    regions: np.ndarray,
    height: float,
    palette: PaletteSpec,
) -> None:
    """Bottom-edge coloured strip encoding each site's annotation region."""
    cats = sorted({str(r) for r in regions if str(r)})
    if not cats:
        return
    color_map = resolve_palette(cats, palette)
    ymin, ymax = ax.get_ylim()
    band_h = (ymax - ymin) * height
    y0 = ymin - band_h
    if len(disp_x) > 1:
        gaps = np.diff(np.sort(disp_x))
        gaps = gaps[gaps > 0]
        half_w = 0.5 * float(gaps.min()) if gaps.size else 0.0
    else:
        half_w = 0.0
    if half_w <= 0 or not np.isfinite(half_w):
        # All sites collapsed to the same display x (degenerate), or just
        # one site — fall back to a small fraction of the x-axis span.
        x0, x1 = ax.get_xlim()
        half_w = 0.005 * (x1 - x0)
    for x, r in zip(disp_x, regions):
        if not str(r):
            continue
        ax.add_patch(
            plt.Rectangle(
                (x - half_w, y0), 2 * half_w, band_h,
                facecolor=color_map[str(r)], edgecolor="none",
                clip_on=False, zorder=4,
            )
        )
    ax.set_ylim(y0, ymax)


def _draw_empty_track(
    *,
    ax: Optional[Axes],
    gene: str,
    figsize: Optional[tuple[float, float]],
    title: Optional[str],
    show: bool,
    save: Union[str, Path, None],
) -> Axes:
    """Draw an explicit ``"(no editing sites for <gene>)"`` placeholder axes."""
    if ax is None:
        if figsize is None:
            figsize = (6, 2)
        _, ax = plt.subplots(figsize=figsize)
    ax.text(
        0.5, 0.5, f"(no editing sites for {gene})",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=9, color="gray",
    )
    ax.set_axis_off()
    ax.set_title(title or f"{gene} — RNA editing", fontsize=10)
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# editing_pie internals
# ---------------------------------------------------------------------------


_EDITING_DEFAULT_COLOURS: dict[str, str] = {
    "edited":      "#c2272d",   # deep red
    "unedited":    "#7f7f7f",   # neutral grey
    "no coverage": "#e6e6e6",   # very light grey
}


def _resolve_editing_palette(
    keys: list[str], palette: PaletteSpec,
) -> dict[str, str]:
    """Resolve the editing pie palette.

    Default (``palette=None``): use the editing-specific 3-colour scheme
    (red = edited, grey = unedited, light grey = no coverage). Any other
    palette spec is forwarded to :func:`resolve_palette`, with the
    default 3-colour scheme as the back-fill so explicit mappings stay
    biology-aware.
    """
    if palette is None:
        return {k: _EDITING_DEFAULT_COLOURS[k] for k in keys}
    color_map = resolve_palette(keys, palette)
    # Honour the editing-default for keys the user didn't override.
    if isinstance(palette, dict):
        for k in keys:
            if k not in palette and k in _EDITING_DEFAULT_COLOURS:
                color_map[k] = _EDITING_DEFAULT_COLOURS[k]
    return color_map


def _pretty_slice(key: str) -> str:
    """Identity mapping for the three editing-pie slice keys (placeholder for future I18N)."""
    return {
        "edited":      "edited",
        "unedited":    "unedited",
        "no coverage": "no coverage",
    }.get(key, key)


def _draw_editing_pie(
    *,
    ax: Axes,
    proportions: np.ndarray,
    counts: np.ndarray,
    labels: Sequence[str],
    colors: Sequence[str],
    donut: bool,
    donut_width: float,
    annotate: bool,
    annotate_threshold: float,
    annotate_format: str,
    title: str,
) -> None:
    """Draw one group's editing pie panel; emits a ``"no data"`` placeholder when empty."""
    radius = 1.0
    width = (radius * donut_width) if donut else None
    wedge_kw: dict = {"edgecolor": "white", "linewidth": 0.6}
    if width is not None:
        wedge_kw["width"] = width
    total = float(proportions.sum())
    if total <= 0:
        ax.text(
            0.5, 0.5, "no data", ha="center", va="center",
            transform=ax.transAxes, fontsize=7, color="gray",
        )
        ax.set_axis_off()
        ax.set_title(title)
        return
    wedges, _texts = ax.pie(
        proportions,
        radius=radius,
        colors=list(colors),
        startangle=90,
        counterclock=False,
        wedgeprops=wedge_kw,
        textprops={"fontsize": 7, "color": "black"},
    )
    if annotate:
        for i, wedge in enumerate(wedges):
            frac = float(proportions[i])
            if frac < annotate_threshold:
                continue
            theta = 0.5 * (wedge.theta1 + wedge.theta2)
            r = 0.7 * radius if donut else 0.62 * radius
            x = r * np.cos(np.deg2rad(theta))
            y = r * np.sin(np.deg2rad(theta))
            text = annotate_format.format(
                label=str(labels[i]),
                pct=frac,
                count=f"{int(round(float(counts[i])))}",
            )
            ax.text(
                x, y, text, ha="center", va="center",
                fontsize=7, color="black",
            )
    ax.set_title(title)
