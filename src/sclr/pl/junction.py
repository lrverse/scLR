"""Junction-aware plots: sashimi (with gene-model tracks below) and
plain junction-arc plots (no tracks; useful for non-gene regions).

Both consume ``mod['junction']`` + the catalog. They render unchanged
whether the junction matrix is BAM-derived (sicelore-native, future
``pp.quantify_junctions_from_bam``) or :func:`pp.derive_junctions_from_transcripts`-
derived. Provenance lives on ``mod['junction'].var['derivation_method']``
and is the caller's responsibility to surface in captions if relevant.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.patheffects as pe
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

from sclr._constants import JUNCTION
from sclr._exceptions import ValidationError
from sclr.core.coords import GenomicMapper
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    _finalize_fig,
    get_groupby_values,
    ordered_categories,
    require_catalog,
)
from sclr.pl.tracks import tracks


# ---------------------------------------------------------------------------
# arc primitive
# ---------------------------------------------------------------------------


def _draw_arc(
    ax: Axes,
    x_start: float,
    x_end: float,
    height: float,
    *,
    color: str,
    linewidth: float,
    alpha: float = 0.9,
    outline: bool = True,
    zorder: float = 3,
) -> PathPatch:
    """Quadratic Bezier from (x_start, 0) to (x_end, 0) with apex height."""
    verts = [
        (x_start, 0.0),
        ((x_start + x_end) / 2.0, height),
        (x_end, 0.0),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
    patch = PathPatch(
        MplPath(verts, codes),
        edgecolor=color,
        facecolor="none",
        linewidth=linewidth,
        capstyle="round",
        joinstyle="round",
        alpha=alpha,
        zorder=zorder,
    )
    if outline:
        patch.set_path_effects(
            [
                pe.Stroke(
                    linewidth=linewidth + 1.25,
                    foreground="white",
                    alpha=min(0.9, alpha + 0.1),
                ),
                pe.Normal(),
            ]
        )
    ax.add_patch(patch)
    return patch


def _scaled_arc_height(
    x_start: float,
    x_end: float,
    *,
    max_span: float,
    support: float,
) -> float:
    span = abs(float(x_end) - float(x_start))
    if max_span <= 0:
        span_component = 0.5
    else:
        span_component = np.sqrt(np.clip(span / max_span, 0.0, 1.0))
    support_component = np.sqrt(np.clip(float(support), 0.0, 1.0))
    return 0.16 + 0.66 * span_component + 0.16 * support_component


def _format_count(value: float) -> str:
    if np.isclose(value, round(value)):
        return str(int(round(value)))
    return f"{value:.2g}"


def _annotate_arc_count(
    ax: Axes,
    x_start: float,
    x_end: float,
    height: float,
    count: float,
    *,
    color: str,
    fontsize: float,
) -> None:
    text = ax.text(
        (x_start + x_end) / 2.0,
        min(1.04, height + 0.035),
        _format_count(count),
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=color,
        zorder=6,
        clip_on=False,
    )
    text.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])


def _junctions_for_gene(ldata: LongData, gene: str) -> pd.DataFrame:
    """Junctions assigned to ``gene`` either via ``var['gene_id']`` or
    via the pipe-separated ``var['gene_ids_all']`` (handles antisense
    overlaps)."""
    j = ldata.catalog.junctions
    primary = j["gene_id"] == gene
    if "gene_ids_all" in j.columns:
        secondary = j["gene_ids_all"].astype(str).str.split("|").apply(
            lambda lst: gene in lst
        )
        mask = primary | secondary
    else:
        mask = primary
    return j[mask]


# ---------------------------------------------------------------------------
# sashimi
# ---------------------------------------------------------------------------


def sashimi(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    min_junction_reads: int = 5,
    normalize: str = "per_group",
    arc_color_cmap: PaletteSpec = "omicverse28",
    mapper: Optional[GenomicMapper] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    annotate_counts: Union[bool, Literal["auto"]] = "auto",
    max_count_labels: int = 18,
    count_label_min_fraction: float = 0.08,
    count_label_min_gap_fraction: float = 0.035,
    count_label_fontsize: float = 7,
    arc_alpha: float = 0.9,
    track_kwargs: Optional[dict] = None,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Sashimi plot: per-group arc panels above shared transcript tracks.

    Each group gets one row above the tracks; arc thickness scales with
    junction read count.

    Parameters
    ----------
    gene
        Gene ID to plot (must be in ``catalog.genes.index``).
    groupby
        Column in ``ldata.gene.obs`` providing the per-group split.
    min_junction_reads
        Junctions whose maximum across groups is below this are dropped
        from the figure. Default 5.
    normalize
        ``"per_group"`` (default) — each group's arc thickness is scaled
        to that group's maximum;
        ``"global"`` — thickness uses a single scale across all groups
        (useful when group counts vary).
    arc_color_cmap
        Palette / colormap for per-group arc colors.
    mapper
        Shared genomic→display mapper. When ``None`` (default), scLR builds
        one from the gene's exon union and passes it to both the arc panels
        and the transcript tracks. This keeps sashimi arcs aligned with
        intron-compressed tracks.
    intron_scale, collapse_introns
        Forwarded to ``catalog.coords.from_gene`` when ``mapper`` is not
        supplied.
    annotate_counts
        ``"auto"`` annotates read counts when the panel has at most
        ``max_count_labels`` junctions. Pass ``True`` / ``False`` for an
        explicit choice.
    count_label_min_fraction
        When count labels are enabled, label only junctions whose count is
        at least this fraction of the panel maximum. This keeps tiny
        low-support arcs from cluttering the figure.
    count_label_min_gap_fraction
        Minimum horizontal gap between count labels as a fraction of the
        displayed gene width.
    track_kwargs
        Extra keyword arguments forwarded to :func:`pl.tracks`. ``mapper``,
        ``ax``, ``show``, and ``save`` are controlled by ``pl.sashimi`` and
        are not accepted here.
    figsize
        Defaults to ``(8, n_groups + 1.5 + 0.3 * n_transcripts)``.

    Raises
    ------
    ModalityMissingError
        Junction modality not present.
    CatalogError
        Catalog not attached.
    ValidationError
        No junctions for ``gene`` after the read-count filter.
    """
    ldata.require(JUNCTION, _caller="pl.sashimi")
    require_catalog(ldata, "sashimi")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValidationError(f"pl.sashimi: gene={gene!r} not in catalog.genes.")
    if max_count_labels < 0:
        raise ValidationError(
            f"pl.sashimi: max_count_labels must be >= 0, got {max_count_labels}."
        )
    if not 0 <= count_label_min_fraction <= 1:
        raise ValidationError(
            "pl.sashimi: count_label_min_fraction must be between 0 and 1."
        )
    if count_label_min_gap_fraction < 0:
        raise ValidationError(
            "pl.sashimi: count_label_min_gap_fraction must be >= 0."
        )
    if annotate_counts not in {True, False, "auto"}:
        raise ValidationError(
            "pl.sashimi: annotate_counts must be True, False, or 'auto'."
        )
    if track_kwargs is None:
        track_kwargs = {}
    else:
        track_kwargs = dict(track_kwargs)
    reserved_track_kwargs = {"mapper", "ax", "show", "save"}
    overlap = sorted(reserved_track_kwargs.intersection(track_kwargs))
    if overlap:
        raise ValidationError(
            "pl.sashimi: track_kwargs must not include "
            f"{overlap}; these are managed by pl.sashimi."
        )
    if mapper is None:
        mapper = cat.coords.from_gene(
            gene,
            intron_scale=intron_scale,
            collapse_introns=collapse_introns,
        )

    jc_df = _junctions_for_gene(ldata, gene)
    eligible = [j for j in jc_df.index if j in ldata.jc.var_names]
    if not eligible:
        raise ValidationError(
            f"pl.sashimi: no junctions of gene {gene!r} present in the "
            f"junction modality (after filtering)."
        )

    groups = get_groupby_values(ldata, groupby)
    group_labels = ordered_categories(groups)
    n_groups = len(group_labels)
    if n_groups == 0:
        raise ValidationError(
            f"pl.sashimi: groupby={groupby!r} has no groups to plot."
        )

    jc_idx = [ldata.jc.var_names.get_loc(j) for j in eligible]
    X = ldata.jc.X
    sub = X[:, jc_idx]
    counts = {}
    for g in group_labels:
        mask = (groups == g).to_numpy()
        if mask.any():
            row = np.asarray(sub[mask].sum(axis=0)).ravel()
        else:
            row = np.zeros(len(eligible), dtype=np.float64)
        counts[g] = row

    # filter by min_junction_reads (per-junction max across groups)
    matrix = np.vstack([counts[g] for g in group_labels])  # (n_groups, n_juncs)
    max_per_j = matrix.max(axis=0)
    keep = max_per_j >= min_junction_reads
    if not keep.any():
        raise ValidationError(
            f"pl.sashimi: every junction of gene {gene!r} has max read "
            f"support < {min_junction_reads}; loosen `min_junction_reads`."
        )
    matrix = matrix[:, keep]
    eligible = [j for j, k in zip(eligible, keep) if k]

    # normalize thickness
    if normalize == "per_group":
        max_per_g = matrix.max(axis=1, keepdims=True)
        norm = np.divide(
            matrix,
            max_per_g,
            out=np.zeros_like(matrix, dtype=np.float64),
            where=max_per_g > 0,
        )
    elif normalize == "global":
        m = matrix.max()
        norm = matrix / m if m > 0 else matrix * 0.0
    else:
        raise ValidationError(
            f"pl.sashimi: normalize={normalize!r}; expected 'per_group' or 'global'."
        )

    # Work out arc geometry in the same display space used by tracks.
    starts = np.array([int(cat.junctions.loc[j, "start"]) for j in eligible])
    ends = np.array([int(cat.junctions.loc[j, "end"]) for j in eligible])
    d_starts = mapper.to_display_array(starts.astype(np.float64))
    d_ends = mapper.to_display_array(ends.astype(np.float64))
    max_span = float(np.max(np.abs(d_ends - d_starts)))

    # figure layout
    color_map = resolve_palette([str(g) for g in group_labels], arc_color_cmap)
    n_tx = len(
        cat.transcripts.index[cat.transcripts["gene_id"] == gene]
    )
    fs = figsize or (8, n_groups + 1.5 + 0.3 * n_tx)
    fig, axes = plt.subplots(
        n_groups + 1, 1, figsize=fs,
        gridspec_kw={"height_ratios": [1.0] * n_groups + [max(1.5, 0.3 * n_tx)]},
        sharex=True,
    )
    if n_groups == 0:
        axes = [axes]
    axes = list(np.atleast_1d(axes))

    arc_axes = []
    annotate_panel_counts = (
        len(eligible) <= max_count_labels
        if annotate_counts == "auto"
        else bool(annotate_counts)
    )
    for i, g in enumerate(group_labels):
        ax = axes[i]
        color = color_map[str(g)]
        panel_max = float(np.max(matrix[i])) if matrix.shape[1] else 0.0
        if annotate_panel_counts and max_count_labels > 0:
            ordered_idx = np.argsort(matrix[i])[::-1]
            label_indices = set(int(j) for j in ordered_idx[:max_count_labels])
        else:
            label_indices = set()
        label_min_count = panel_max * count_label_min_fraction
        label_min_gap = (
            (mapper.display_extent[1] - mapper.display_extent[0])
            * count_label_min_gap_fraction
        )
        placed_label_x: list[float] = []
        ax.axhline(0, color="#444444", linewidth=0.5, alpha=0.55, zorder=1)
        for j_idx, (s, e, t, raw_count) in enumerate(
            zip(d_starts, d_ends, norm[i], matrix[i])
        ):
            if t <= 0:
                continue
            height = _scaled_arc_height(s, e, max_span=max_span, support=t)
            linewidth = 0.65 + 4.6 * np.sqrt(t)
            _draw_arc(
                ax,
                s,
                e,
                height=height,
                color=color,
                linewidth=linewidth,
                alpha=arc_alpha,
            )
            label_x = (s + e) / 2.0
            label_has_gap = all(
                abs(label_x - used_x) >= label_min_gap for used_x in placed_label_x
            )
            if (
                j_idx in label_indices
                and raw_count >= label_min_count
                and label_has_gap
            ):
                _annotate_arc_count(
                    ax,
                    s,
                    e,
                    height,
                    raw_count,
                    color=color,
                    fontsize=count_label_fontsize,
                )
                placed_label_x.append(label_x)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(str(g), rotation=0, ha="right", va="center", labelpad=10)
        ax.yaxis.label.set_color(color)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0, labelbottom=False)
        ax.set_xlim(mapper.display_extent)
        arc_axes.append(ax)

    tracks(ldata, gene, mapper=mapper, ax=axes[-1], show=False, **track_kwargs)
    axes[-1].set_xlim(mapper.display_extent)

    fig.suptitle(f"sashimi: {gene} by {groupby}", fontsize=10)
    fig.tight_layout()
    _finalize_fig(fig, show=show, save=save)
    return fig, {"arcs": arc_axes, "tracks": axes[-1]}


# ---------------------------------------------------------------------------
# junction_arc — same arc primitive over an arbitrary genomic region
# ---------------------------------------------------------------------------


_REGION_RE = re.compile(r"^(?P<chrom>[^:]+):(?P<start>\d+)-(?P<end>\d+)$")


def junction_arc(
    ldata: LongData,
    region: str,
    groupby: str,
    *,
    min_junction_reads: int = 5,
    arc_color_cmap: PaletteSpec = "omicverse28",
    novel_highlight: bool = True,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Per-group junction arcs over a free-form genomic region.

    No transcript tracks (use :func:`sashimi` if you want them).

    Parameters
    ----------
    region
        ``"chrom:start-end"`` format (1-based inclusive). Junctions
        with either endpoint inside this interval are shown.
    novel_highlight
        Junctions with ``var['novel']`` true get a red outline overlay.
    """
    ldata.require(JUNCTION, _caller="pl.junction_arc")
    require_catalog(ldata, "junction_arc")

    m = _REGION_RE.match(region)
    if not m:
        raise ValidationError(
            f"pl.junction_arc: region {region!r} not of form 'chrom:start-end'."
        )
    chrom = m["chrom"]
    region_start, region_end = int(m["start"]), int(m["end"])

    cat = ldata.catalog
    j = cat.junctions
    mask = (
        (j["chrom"] == chrom)
        & (j["start"] <= region_end)
        & (j["end"] >= region_start)
    )
    region_juncs = j[mask]
    eligible = [k for k in region_juncs.index if k in ldata.jc.var_names]
    if not eligible:
        raise ValidationError(
            f"pl.junction_arc: no junctions in region {region!r} present "
            f"in the junction modality."
        )

    groups = get_groupby_values(ldata, groupby)
    group_labels = ordered_categories(groups)
    jc_idx = [ldata.jc.var_names.get_loc(k) for k in eligible]
    sub = ldata.jc.X[:, jc_idx]
    counts = []
    for g in group_labels:
        mk = (groups == g).to_numpy()
        if mk.any():
            counts.append(np.asarray(sub[mk].sum(axis=0)).ravel())
        else:
            counts.append(np.zeros(len(eligible)))
    matrix = np.vstack(counts) if counts else np.zeros((0, len(eligible)))
    max_per_j = matrix.max(axis=0) if matrix.size else np.zeros(len(eligible))
    keep = max_per_j >= min_junction_reads
    if not keep.any():
        raise ValidationError(
            f"pl.junction_arc: every junction in region has max read "
            f"support < {min_junction_reads}."
        )
    eligible = [j for j, k in zip(eligible, keep) if k]
    matrix = matrix[:, keep] if matrix.size else matrix

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))

    color_map = resolve_palette([str(g) for g in group_labels], arc_color_cmap)
    starts = np.array([int(cat.junctions.loc[j, "start"]) for j in eligible])
    ends = np.array([int(cat.junctions.loc[j, "end"]) for j in eligible])
    # normalize per-row
    rmax = matrix.max(axis=1, keepdims=True)
    norm = np.divide(
        matrix,
        rmax,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=rmax > 0,
    )
    for i, g in enumerate(group_labels):
        color = color_map[str(g)]
        for s, e, t in zip(starts, ends, norm[i]):
            if t <= 0:
                continue
            _draw_arc(
                ax, s, e, height=(i + 1) * t,
                color=color, linewidth=0.5 + 3.0 * t,
            )

    if novel_highlight and "novel" in cat.junctions.columns:
        for j_id in eligible:
            if bool(cat.junctions.loc[j_id, "novel"]):
                s = int(cat.junctions.loc[j_id, "start"])
                e = int(cat.junctions.loc[j_id, "end"])
                ax.axvspan(s, e, color="red", alpha=0.08, zorder=0)

    ax.set_xlim(region_start, region_end)
    ax.set_ylim(0, len(group_labels) + 0.5)
    ax.set_yticks(range(1, len(group_labels) + 1))
    ax.set_yticklabels(group_labels)
    ax.set_xlabel(f"Genomic position ({chrom})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return _finalize_ax(ax, show=show, save=save)
