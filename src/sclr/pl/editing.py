"""RNA-editing visualisation — ``editing_track`` and ``editing_pie``.

Two complementary views of :data:`~sclr._constants."editing"` modality
data (typically populated via :func:`sclr.bam.recover_editing_from_bam`):

- :func:`editing_track` — per-gene-body lollipop track. Each editing
  site is a vertical stem at its genomic position; stem **height** =
  the mean (or per-group mean) editing ratio across cells; stem **dot
  colour** encodes either the mean ratio (continuous) or the site's
  region (categorical). Composable with :func:`sclr.pl.tracks` via the
  shared :class:`~lrdata._core.coords.GenomicMapper`.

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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from lrdata._core.coords import GenomicMapper
from lrdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_cmap, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    get_obs_column,
    ordered_categories,
    require_catalog,
)

__all__ = ["editing_pie", "editing_track"]


StemColorBy = Literal["mean_ratio", "region", "edit_type"]


# ---------------------------------------------------------------------------
# editing_track
# ---------------------------------------------------------------------------


def editing_track(
    ldata: LongData,
    gene: str,
    *,
    groupby: Optional[str] = None,
    mapper: Optional[GenomicMapper] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    min_coverage: int = 1,
    color_by: StemColorBy = "mean_ratio",
    cmap: str = "magma_r",
    palette: PaletteSpec = "omicverse28",
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = 1.0,
    stem_color: Optional[str] = None,
    stem_linewidth: float = 0.8,
    marker_size: float = 28.0,
    show_zero_line: bool = True,
    show_region_strip: bool = True,
    region_strip_height: float = 0.08,
    annotate_top: int = 0,
    annotate_format: str = "{name} ({ratio:.2f})",
    legend: bool = True,
    legend_kwargs: Optional[dict] = None,
    colorbar: bool = True,
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Per-gene-body lollipop track of RNA-editing sites.

    Each editing site of ``gene`` (resolved via
    ``mod['editing'].var['gene_id']``) is rendered as a vertical stem at
    its genomic position. The stem **height** is the (per-group) mean
    editing ratio across cells with ≥ ``min_coverage`` molecules at the
    site (cells below the coverage threshold are excluded from the
    mean, mirroring how ``mod['editing'].X`` itself is NaN-masked by
    :func:`sclr.bam.recover_editing_from_bam`'s ``min_coverage``).

    Parameters
    ----------
    ldata
        Container with a catalog and ``mod['editing']``.
    gene
        Gene ID; must be in ``ldata.catalog.genes.index``.
    groupby
        Optional ``ldata.mod["gene"].obs`` column. When given, each site is
        drawn as a tight cluster of stems (one per group, side-by-side),
        with stems coloured by ``palette``. ``color_by`` is ignored in
        this mode (group colour wins).
    mapper
        Shared :class:`~lrdata._core.coords.GenomicMapper`. ``None``
        (default) builds one from the gene's exon union via
        :meth:`GenomicMapper.from_gene`.
    intron_scale, collapse_introns
        Forwarded to :meth:`GenomicMapper.from_gene` when ``mapper`` is
        not supplied.
    min_coverage
        Cells with strictly fewer than this many molecules
        (``edited + unedited``) at a site are excluded from that site's
        mean ratio. Default ``1`` — include every cell with any
        coverage. Raise to e.g. ``5`` to require a more confident
        per-cell ratio before averaging.
    color_by
        Continuous: ``"mean_ratio"`` (default) — stem dot colour comes
        from ``cmap`` applied to the mean ratio. Categorical:
        ``"region"`` — colour by ``var['region']`` (CDS/UTR3/UTR5/…) via
        ``palette``. Categorical: ``"edit_type"`` — colour by
        ``"{ref_base}>{alt_base}"`` (A>G vs C>T, etc.). Ignored when
        ``groupby`` is given (the group palette wins).
    cmap
        Continuous colormap for ``color_by="mean_ratio"``. Default
        ``"magma_r"`` so darker = higher editing.
    palette
        Categorical palette for ``color_by="region"`` /
        ``color_by="edit_type"`` and for the per-group lollipops.
    vmin, vmax
        Colorbar bounds for ``color_by="mean_ratio"``. Default
        ``(0, 1)`` — editing ratios are bounded in that range.
    stem_color
        Override the stem (line) colour. Default ``None`` — stems
        inherit from the dot colour with a slight alpha reduction.
    stem_linewidth, marker_size
        Visual sizing.
    show_zero_line
        Draw a horizontal line at y=0 to anchor the lollipops.
    show_region_strip
        Draw a thin coloured strip along the bottom edge encoding each
        site's ``var['region']`` (CDS/UTR/intron/intergenic). When
        ``region`` is missing or all empty, the strip is silently
        skipped. Default True.
    region_strip_height
        Strip height in axis-coordinate fraction. Default 0.08.
    annotate_top
        Annotate the ``annotate_top`` sites with the highest mean
        editing ratio. ``0`` (default) disables labels.
    annotate_format
        Format string for annotations. Substitutions: ``{name}`` (site
        ID), ``{ratio}`` (mean ratio), ``{pos}`` (genomic position),
        ``{region}`` (var['region'] or empty).
    legend, legend_kwargs
        Show/customise the categorical legend (used when ``groupby`` is
        set or ``color_by`` is categorical).
    colorbar
        When ``color_by="mean_ratio"`` and ``groupby`` is ``None``,
        draw a vertical colorbar.
    title
        Defaults to ``"<gene> — RNA editing"``.
    figsize, ax, show, save
        Standard finalize hooks. ``figsize`` auto-grows with site count
        when ``ax`` is ``None``.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValueError
        ``ldata`` has no catalog.
    ValueError
        Editing modality missing, gene not in catalog, ``groupby`` not
        in ``gene.obs``, ``color_by`` unknown.
    """
    require_catalog(ldata, "editing_track")
    if "editing" not in ldata.mod:

        raise ValueError("pl.editing_track" + f" requires modality {'editing'!r}.")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValueError(
            f"pl.editing_track: gene={gene!r} not in catalog.genes."
        )
    if color_by not in ("mean_ratio", "region", "edit_type"):
        raise ValueError(
            f"pl.editing_track: color_by={color_by!r}; expected "
            "'mean_ratio', 'region', or 'edit_type'."
        )

    ed = ldata.mod["editing"]
    if "gene_id" not in ed.var.columns:
        raise ValueError(
            "pl.editing_track: mod['editing'].var has no 'gene_id' column."
        )

    sub_var = ed.var[ed.var["gene_id"].astype(str) == str(gene)].copy()
    if sub_var.empty:
        return _draw_empty_track(
            ax=ax, gene=gene, figsize=figsize, title=title,
            show=show, save=save,
        )

    if mapper is None:
        mapper = GenomicMapper.from_gene(cat, 
            gene, intron_scale=intron_scale, collapse_introns=collapse_introns,
        )

    # Cell × site coverage / mean ratio per group
    site_ids = list(sub_var.index)
    edited, unedited = _site_layers_dense(ed, site_ids)
    total = edited + unedited
    coverage_mask = total >= min_coverage
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(coverage_mask, edited / total, np.nan)

    if groupby is None:
        per_group = _mean_ratio_per_panel(
            ratio=ratio, coverage_mask=coverage_mask,
        )[None, :]
        panel_labels: list[str] = ["all"]
    else:
        groups = get_obs_column(ldata, groupby, kwarg_name="groupby")
        panel_labels = [str(g) for g in ordered_categories(groups)]
        per_group = np.stack([
            _mean_ratio_per_panel(
                ratio=ratio[(groups == g).to_numpy()],
                coverage_mask=coverage_mask[(groups == g).to_numpy()],
            )
            for g in panel_labels
        ], axis=0)

    # Positions
    positions = sub_var["pos"].astype(int).to_numpy()
    disp_x = np.asarray([mapper.to_display(float(p)) for p in positions])
    site_names = list(sub_var.index.astype(str))
    regions = (
        sub_var["region"].astype(str).to_numpy()
        if "region" in sub_var.columns
        else np.array([""] * len(sub_var))
    )
    edit_types = (
        (
            sub_var["ref_base"].astype(str)
            + ">"
            + sub_var["alt_base"].astype(str)
        ).to_numpy()
        if {"ref_base", "alt_base"}.issubset(sub_var.columns)
        else np.array([""] * len(sub_var))
    )

    # Figure / axes
    if ax is None:
        if figsize is None:
            figsize = (max(5.0, 0.18 * len(site_ids) + 3), 3.2)
        _, ax = plt.subplots(figsize=figsize)

    if show_zero_line:
        ax.axhline(0.0, color="lightgrey", linewidth=0.6, zorder=0)

    # Per-group lollipop offsets (small horizontal jitter so the panels
    # are visually grouped without overlapping).
    n_panels = per_group.shape[0]
    span = float(np.ptp(disp_x)) if len(disp_x) > 1 else 1.0
    cluster_width = 0.004 * span if n_panels > 1 else 0.0
    offsets = (
        np.linspace(-cluster_width, cluster_width, n_panels)
        if n_panels > 1 else np.array([0.0])
    )

    color_objs = _resolve_stem_colors(
        per_group=per_group[0] if groupby is None else None,
        regions=regions, edit_types=edit_types,
        color_by=color_by, cmap=cmap, palette=palette,
        vmin=vmin if vmin is not None else 0.0,
        vmax=vmax if vmax is not None else 1.0,
        panel_labels=panel_labels if groupby is not None else None,
    )

    # Draw stems & dots
    for p, panel in enumerate(panel_labels):
        xs = disp_x + offsets[p]
        ys = per_group[p]
        for j, (x, y) in enumerate(zip(xs, ys)):
            if not np.isfinite(y):
                continue
            dot_color = color_objs.dot_color_for(panel_idx=p, site_idx=j)
            stem_c = stem_color if stem_color is not None else dot_color
            ax.vlines(x, 0.0, y, color=stem_c, linewidth=stem_linewidth, alpha=0.75)
            ax.scatter(
                [x], [y], s=marker_size, color=dot_color,
                edgecolor="black", linewidths=0.3, zorder=3,
            )

    if show_region_strip and any(r for r in regions):
        _draw_region_strip(
            ax=ax,
            disp_x=disp_x, regions=regions,
            height=region_strip_height,
            palette=palette,
        )

    # Annotate top sites by max-across-panels ratio
    if annotate_top > 0:
        max_per_site = np.nanmax(per_group, axis=0)
        order_idx = np.argsort(-max_per_site)
        order_idx = order_idx[~np.isnan(max_per_site[order_idx])][:annotate_top]
        for j in order_idx:
            y = max_per_site[j]
            text = annotate_format.format(
                name=site_names[j],
                ratio=float(y),
                pos=int(positions[j]),
                region=str(regions[j]),
            )
            ax.annotate(
                text,
                xy=(disp_x[j], y), xytext=(0, 8),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=6.5, color="black",
                rotation=30,
            )

    # Axis cosmetics
    ax.set_xlim(mapper.display_extent)
    disp_ticks, gen_ticks = mapper.tick_positions(n=5)
    ax.set_xticks(disp_ticks)
    ax.set_xticklabels([f"{int(g):,}" for g in gen_ticks], fontsize=7)
    ax.set_xlabel(
        "Genomic position (intron-compressed)"
        if mapper.intron_scale < 1.0 else "Genomic position",
        fontsize=8,
    )
    ax.set_ylabel("mean editing ratio", fontsize=8)
    if vmin is not None and vmax is not None:
        # Pad slightly so dots aren't clipped by the spine.
        ax.set_ylim(vmin - 0.02 * (vmax - vmin), vmax + 0.05 * (vmax - vmin))
    ax.set_title(title or f"{gene} — RNA editing", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend / colorbar
    lkw: dict = {"loc": "center left", "bbox_to_anchor": (1.0, 0.5),
                 "fontsize": 7, "frameon": False}
    if legend_kwargs:
        lkw.update(legend_kwargs)
    if color_objs.legend_handles and legend:
        ax.legend(handles=color_objs.legend_handles, **lkw)
    elif colorbar and color_objs.colorbar_norm is not None:
        sm = ScalarMappable(
            cmap=resolve_cmap(cmap), norm=color_objs.colorbar_norm,
        )
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.04, pad=0.04)
        cbar.set_label("mean ratio", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# editing_pie
# ---------------------------------------------------------------------------


PieMode = Literal["molecule", "cell"]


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
            figsize = (3.0 * ncols, 3.0 * nrows + (0.6 if legend else 0))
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
                markersize=8, label=pretty,
            )
            for pretty, c in zip(pretty_labels, colors)
        ]
        fig.legend(
            handles=handles,
            loc="center left", bbox_to_anchor=(1.0, 0.5),
            fontsize=8, frameon=False,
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
    fig.suptitle(suptitle, fontsize=11)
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
            transform=ax.transAxes, fontsize=9, color="gray",
        )
        ax.set_axis_off()
        ax.set_title(title, fontsize=10)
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
    ax.set_title(title, fontsize=10)
