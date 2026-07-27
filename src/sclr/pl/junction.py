"""Junction-aware plots: sashimi arcs, built on the Biobabel grammar.

Arcs are drawn by :class:`ggtracks.GeomJunction` — a curve per
junction whose geometry comes from grid's X-spline control points (the
same ``calcControlPoints`` ggtranscript uses; verified byte-identical to
R). Arc apex height scales with junction read count (``height_by="count"``),
panels are faceted by group, and the x axis is the shared intron-compressed
genomic axis.

These are Biobabel (ggplot2-python) figures returning a composable
``ggplot``. The per-group count extraction is unchanged from the historic
matplotlib version; only the render moved off matplotlib. To overlay arcs
*on the gene model*, compose with :func:`sclr.pl.tracks` via
:func:`sclr.pl.browser`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd

import ggplot2_py as gg
import ggh4x

from ggtracks import GenomicMapper
from sclr.pl._coords import mapper_from_gene
from lrdata import LongData
from sclr.pl._utils import get_groupby_values, ordered_categories, require_catalog
from ggtracks import geom_junction, scale_x_genomic, track_palettes, theme_tracks, PUB_BASE_SIZE
from ggtracks import finalize_gg, natural_height

_REGION_RE = re.compile(r"^(?P<chrom>[^:]+):(?P<start>[\d,]+)-(?P<end>[\d,]+)$")


def _junctions_for_gene(ldata: LongData, gene: str) -> pd.DataFrame:
    """Junctions assigned to ``gene`` (incl. antisense overlaps via
    pipe-separated ``gene_ids_all``)."""
    j = ldata.catalog.junctions
    primary = j["gene_id"] == gene
    if "gene_ids_all" in j.columns:
        secondary = j["gene_ids_all"].astype(str).str.split("|").apply(lambda lst: gene in lst)
        mask = primary | secondary
    else:
        mask = primary
    return j[mask]


def _group_counts(ldata: LongData, junction_ids, groupby: str):
    """``(group_labels, matrix[n_groups, n_junctions])`` of summed junction reads."""
    eligible = [j for j in junction_ids if j in ldata.mod["junction"].var_names]
    if not eligible:
        raise ValueError("no junctions present in the junction modality (after filtering).")
    groups = get_groupby_values(ldata, groupby)
    group_labels = ordered_categories(groups)
    if not group_labels:
        raise ValueError(f"groupby={groupby!r} has no groups to plot.")
    jc_idx = [ldata.mod["junction"].var_names.get_loc(j) for j in eligible]
    sub = ldata.mod["junction"].X[:, jc_idx]
    rows = []
    for g in group_labels:
        mask = (groups == g).to_numpy()
        rows.append(np.asarray(sub[mask].sum(axis=0)).ravel() if mask.any()
                    else np.zeros(len(eligible)))
    return eligible, group_labels, np.vstack(rows)


def _junction_df(cat, eligible, group_labels, matrix, *, min_junction_reads):
    """Long-form per-(group, junction) frame: xstart/xend/count/group."""
    keep = matrix.max(axis=0) >= min_junction_reads
    if not keep.any():
        raise ValueError(
            f"every junction has max read support < {min_junction_reads}; "
            "loosen min_junction_reads."
        )
    eligible = [j for j, k in zip(eligible, keep) if k]
    matrix = matrix[:, keep]
    starts = np.array([int(cat.junctions.loc[j, "start"]) for j in eligible])
    ends = np.array([int(cat.junctions.loc[j, "end"]) for j in eligible])
    rows = []
    for gi, g in enumerate(group_labels):
        for ji, j in enumerate(eligible):
            c = float(matrix[gi, ji])
            if c <= 0:
                continue
            rows.append({"group": str(g), "junction": j, "xstart": int(starts[ji]),
                         "xend": int(ends[ji]), "count": c})
    return pd.DataFrame(rows)


def _dodge_count_labels(lab, mapper, *, base=0.96, step=0.18, min_frac=0.075):
    """Stack arc count labels onto lanes (per facet group) so neighbours that
    crowd in display space don't overprint. Returns ``lab`` with a ``ymid``
    column: within any lane the kept labels are >= ``min_frac`` of the display
    width apart, and crowded ones are bumped to a higher lane."""
    g0, g1 = mapper.genomic_extent
    span = abs(float(mapper.to_display(g1)) - float(mapper.to_display(g0))) or 1.0
    min_gap = min_frac * span
    out = []
    for _, sub in lab.groupby("group", sort=False, observed=True):
        sub = sub.sort_values("xmid").copy()
        xs = mapper.to_display_array(sub["xmid"].to_numpy(dtype=float))
        lane_last: dict = {}
        ymid = []
        for x in xs:
            k = 0
            while k in lane_last and (x - lane_last[k]) < min_gap:
                k += 1
            lane_last[k] = x
            ymid.append(base + k * step)
        sub["ymid"] = ymid
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def _sashimi_plot(df, group_labels, mapper, *, title, palette, annotate_counts,
                  save, base_size=PUB_BASE_SIZE):
    """Assemble the faceted GeomJunction figure."""
    cats = [str(g) for g in group_labels if str(g) in set(df["group"])]
    df = df.copy()
    df["group"] = pd.Categorical(df["group"], categories=cats, ordered=True)
    df["y"] = 0.0
    fill_values = dict(zip(cats, track_palettes(palette, n=len(cats))))

    p = (
        gg.ggplot(df, gg.aes(xstart="xstart", xend="xend", y="y", count="count"))
        + geom_junction(gg.aes(colour="group"), height_by="count", arc_height_max=0.9,
                        orientation="top", style="line", linewidth=0.8)
        + scale_x_genomic(mapper)
        + gg.scale_colour_manual(values=fill_values, name="group", guide="none")
        + ggh4x.facet_grid2(rows="group", scales="fixed")
        + gg.labs(title=title, x="Genomic position", y="")
        + theme_tracks(base_size)
        + gg.theme(axis_text_y=gg.element_blank(), axis_ticks_y=gg.element_blank())
    )
    if annotate_counts:
        lab = df.copy()
        lab["xmid"] = (lab["xstart"] + lab["xend"]) / 2.0
        lab["label"] = lab["count"].astype(int).astype(str)
        lab = _dodge_count_labels(lab, mapper)
        p = p + gg.geom_text(gg.aes(x="xmid", y="ymid", label="label"),
                             data=lab, inherit_aes=False, size=1.85)
    return finalize_gg(p, save=save, height=natural_height(p) + 0.72 * len(cats))


def sashimi(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    min_junction_reads: int = 5,
    palette: str = "stallion",
    mapper: Optional[GenomicMapper] = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    collapse_introns: bool = True,
    annotate_counts: Union[bool, Literal["auto"]] = "auto",
    max_count_labels: int = 18,
    base_size: float = PUB_BASE_SIZE,
    save: Union[str, Path, None] = None,
):
    """Per-group sashimi arc panels; arc height scales with junction count.

    Returns a ``ggplot``. Compose with :func:`sclr.pl.tracks` via
    :func:`sclr.pl.browser` to draw arcs over the gene model.

    Parameters
    ----------
    ldata
        Container with a ``junction`` modality and a catalog.
    gene
        Gene to draw, as a ``gene_id`` present in ``catalog.genes``.
    groupby
        ``obs`` column; one arc panel per category.
    min_junction_reads
        Hide junctions below this pooled count — the main control for
        how cluttered the panel gets.
    palette
        ggtracks palette name for the groups.
    mapper
        Pre-built :class:`GenomicMapper` to share an x-axis with other
        panels. ``None`` derives one from the gene span.
    intron_mode, intron_scale, target_gap_width, collapse_introns
        Intron-compression controls, so long introns do not squash the
        exons: ``"scale"`` shrinks introns by ``intron_scale``,
        ``"clamp"`` caps each at ``target_gap_width`` bp.
    annotate_counts
        Print read counts on the arcs. ``"auto"`` labels only while
        there are at most ``max_count_labels`` arcs.
    max_count_labels
        The cut-off ``annotate_counts="auto"`` uses.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path; sizing matches what the
        notebook renders. There is no ``show=``: the ``ggplot`` is
        always returned and renders itself once as the cell result.

    Returns
    -------
    GGPlot
    """
    if "junction" not in ldata.mod:
        raise ValueError("pl.sashimi requires modality 'junction'.")
    require_catalog(ldata, "sashimi")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValueError(f"pl.sashimi: gene={gene!r} not in catalog.genes.")
    if mapper is None:
        mapper = mapper_from_gene(
            cat, gene, intron_mode=intron_mode, intron_scale=intron_scale,
            target_gap_width=target_gap_width, collapse_introns=collapse_introns,
        )
    eligible, group_labels, matrix = _group_counts(
        ldata, list(_junctions_for_gene(ldata, gene).index), groupby
    )
    df = _junction_df(cat, eligible, group_labels, matrix,
                      min_junction_reads=min_junction_reads)
    do_labels = annotate_counts is True or (
        annotate_counts == "auto" and df["junction"].nunique() <= max_count_labels
    )
    return _sashimi_plot(df, group_labels, mapper, title=f"{gene} — sashimi",
                         palette=palette, annotate_counts=do_labels, base_size=base_size,
                         save=save)


def junction_arc(
    ldata: LongData,
    region: str,
    groupby: str,
    *,
    min_junction_reads: int = 5,
    palette: str = "stallion",
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    annotate_counts: Union[bool, Literal["auto"]] = "auto",
    max_count_labels: int = 18,
    base_size: float = PUB_BASE_SIZE,
    save: Union[str, Path, None] = None,
):
    """Per-group junction arcs over a free-form ``chrom:start-end`` region.

    No transcript tracks (use :func:`sashimi` for a gene). Returns a ``ggplot``.

    Parameters
    ----------
    ldata
        Container with a ``junction`` modality and a catalog.
    region
        ``"chrom:start-end"``, 1-based inclusive. Unlike
        :func:`sashimi` this is not tied to an annotated gene, so it
        also reaches intergenic and novel junctions.
    groupby
        ``obs`` column; one arc panel per category.
    min_junction_reads
        Hide junctions below this pooled count.
    palette
        ggtracks palette name for the groups.
    intron_mode, intron_scale, target_gap_width
        Intron-compression controls — ``"scale"`` shrinks introns by
        ``intron_scale``, ``"clamp"`` caps each at ``target_gap_width``
        bp.
    annotate_counts
        Print read counts on the arcs. ``"auto"`` labels only while
        there are at most ``max_count_labels`` arcs.
    max_count_labels
        The cut-off ``annotate_counts="auto"`` uses.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path; sizing matches what the
        notebook renders. There is no ``show=``: the ``ggplot`` is
        always returned and renders itself once as the cell result.

    Returns
    -------
    GGPlot
    """
    if "junction" not in ldata.mod:
        raise ValueError("pl.junction_arc requires modality 'junction'.")
    require_catalog(ldata, "junction_arc")
    m = _REGION_RE.match(region)
    if not m:
        raise ValueError(
            f"pl.junction_arc: region={region!r} must be 'chrom:start-end' (1-based)."
        )
    chrom = m.group("chrom")
    r_start = int(m.group("start").replace(",", ""))
    r_end = int(m.group("end").replace(",", ""))
    cat = ldata.catalog
    j = cat.junctions
    in_region = (
        (j["chrom"].astype(str) == chrom)
        & (j["end"] >= r_start) & (j["start"] <= r_end)
    )
    jids = list(j.index[in_region])
    if not jids:
        raise ValueError(f"pl.junction_arc: no junctions in region {region!r}.")
    eligible, group_labels, matrix = _group_counts(ldata, jids, groupby)
    df = _junction_df(cat, eligible, group_labels, matrix,
                      min_junction_reads=min_junction_reads)
    mapper = GenomicMapper.from_intervals(
        [(r_start, r_end + 1)], intron_mode=intron_mode, intron_scale=intron_scale,
        target_gap_width=target_gap_width, collapse_introns=False,
    )
    do_labels = annotate_counts is True or (
        annotate_counts == "auto" and df["junction"].nunique() <= max_count_labels
    )
    return _sashimi_plot(df, group_labels, mapper, title=f"{region} — junctions",
                         palette=palette, annotate_counts=do_labels, base_size=base_size,
                         save=save)
