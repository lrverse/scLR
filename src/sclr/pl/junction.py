"""Sashimi arcs per group, drawn by :class:`ggtracks.GeomJunction`."""

from __future__ import annotations

import re
from pathlib import Path

import ggh4x
import ggplot2_py as gg
import pandas as pd
from ggrepel_py import geom_text_repel
from ggtracks import (
    PUB_BASE_SIZE,
    GenomicMapper,
    finalize_gg,
    geom_junction,
    natural_height,
    scale_x_genomic,
    theme_tracks,
    track_palettes,
)
from lrdata import LongData

from sclr._resolvers import dense_subframe
from sclr.pl._coords import mapper_from_gene
from sclr.pl._utils import get_obs_column, ordered_categories

_REGION_RE = re.compile(r"^(?P<chrom>[^:]+):(?P<start>[\d,]+)-(?P<end>[\d,]+)$")
_MAX_COUNT_LABELS = 18


def _junctions_for_gene(ldata: LongData, gene: str) -> pd.DataFrame:
    """Catalog junctions of ``gene``, including overlaps listed in ``gene_ids_all``."""
    j = ldata.catalog.junctions
    mask = j["gene_id"] == gene
    if "gene_ids_all" in j.columns:
        mask |= j["gene_ids_all"].apply(lambda ids: gene in ids)
    return j[mask]


def _group_counts(ldata: LongData, junction_ids, groupby: str) -> pd.DataFrame:
    """Sum junction reads per group into a groups × junctions frame.

    Junctions absent from the modality are dropped.
    """
    jc = ldata.require("junction")
    counts = dense_subframe(jc, jc.X, list(junction_ids))
    if counts.shape[1] == 0:
        msg = "none of the requested junctions are in mod['junction'].var_names."
        raise ValueError(msg)
    groups = get_obs_column(ldata, groupby)
    labels = ordered_categories(groups)
    return counts.groupby(groups.to_numpy()).sum().reindex(labels, fill_value=0.0)


def _junction_df(cat, counts: pd.DataFrame, *, min_junction_reads: int) -> pd.DataFrame:
    """Long frame ``group, junction, count, xstart, xend`` of the arcs to draw."""
    keep = counts.max(axis=0) >= min_junction_reads
    if not keep.any():
        msg = f"every junction has max read support < {min_junction_reads}; lower min_junction_reads."
        raise ValueError(msg)
    long = counts.loc[:, keep].melt(ignore_index=False, var_name="junction", value_name="count")
    long = long[long["count"] > 0].reset_index(names="group")
    coords = cat.junctions.loc[long["junction"], ["start", "end"]].astype(int).to_numpy()
    return long.assign(group=long["group"].astype(str), xstart=coords[:, 0], xend=coords[:, 1] + 1)


def _sashimi_plot(df, mapper, *, title, palette, base_size, save):
    """Faceted GeomJunction figure; arcs are labelled with their counts when few."""
    cats = list(dict.fromkeys(df["group"]))
    df = df.assign(group=pd.Categorical(df["group"], categories=cats, ordered=True), y=0.0)
    p = (
        gg.ggplot(df, gg.aes(xstart="xstart", xend="xend", y="y", count="count"))
        + geom_junction(gg.aes(colour="group"), height_by="count", arc_height_max=0.9,
                        orientation="top", style="line", linewidth=0.8)
        + scale_x_genomic(mapper)
        + gg.scale_colour_manual(values=dict(zip(cats, track_palettes(palette, n=len(cats)), strict=False)),
                                 name="group", guide="none")
        + ggh4x.facet_grid2(rows="group", scales="fixed")
        + gg.labs(title=title, x="Genomic position", y="")
        + theme_tracks(base_size)
        + gg.theme(axis_text_y=gg.element_blank(), axis_ticks_y=gg.element_blank())
    )
    if df["junction"].nunique() <= _MAX_COUNT_LABELS:
        lab = df.assign(xmid=(df["xstart"] + df["xend"]) / 2.0, ymid=0.96,
                        label=df["count"].astype(int).astype(str))
        p = p + geom_text_repel(gg.aes(x="xmid", y="ymid", label="label"),
                                data=lab, inherit_aes=False, size=1.85)
    return finalize_gg(p, save=save, height=natural_height(p) + 0.72 * len(cats))


def sashimi(
    ldata: LongData,
    gene: str,
    groupby: str,
    *,
    min_junction_reads: int = 5,
    palette: str = "ggtracks",
    mapper: GenomicMapper | None = None,
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Per-group sashimi arcs for one gene; arc height scales with junction count.

    Parameters
    ----------
    ldata
        Container with a ``junction`` modality and a catalog.
    gene
        Gene id in ``catalog.genes``.
    groupby
        ``obs`` column; one arc panel per category.
    min_junction_reads
        Hide junctions whose largest per-group count is below this.
    palette
        ggtracks palette for the groups.
    mapper
        Shared :class:`~ggtracks.GenomicMapper`; ``None`` builds one from the gene.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    if ldata.catalog is None:
        msg = "ldata.catalog is required."
        raise ValueError(msg)
    cat = ldata.catalog
    if gene not in cat.genes.index:
        msg = f"gene {gene!r} not in catalog."
        raise ValueError(msg)
    if mapper is None:
        mapper = mapper_from_gene(cat, gene)
    counts = _group_counts(ldata, list(_junctions_for_gene(ldata, gene).index), groupby)
    df = _junction_df(cat, counts, min_junction_reads=min_junction_reads)
    return _sashimi_plot(df, mapper, title=f"{gene} — sashimi", palette=palette,
                         base_size=base_size, save=save)


def junction_arc(
    ldata: LongData,
    region: str,
    groupby: str,
    *,
    min_junction_reads: int = 5,
    palette: str = "ggtracks",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Per-group junction arcs over a ``chrom:start-end`` region (1-based inclusive).

    Parameters
    ----------
    ldata
        Container with a ``junction`` modality and a catalog.
    region
        ``"chrom:start-end"``; reaches intergenic and novel junctions too.
    groupby
        ``obs`` column; one arc panel per category.
    min_junction_reads
        Hide junctions whose largest per-group count is below this.
    palette
        ggtracks palette for the groups.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    if ldata.catalog is None:
        msg = "ldata.catalog is required."
        raise ValueError(msg)
    m = _REGION_RE.match(region)
    if not m:
        msg = f"region={region!r} must be 'chrom:start-end'."
        raise ValueError(msg)
    chrom = m.group("chrom")
    r_start, r_end = (int(m.group(k).replace(",", "")) for k in ("start", "end"))
    j = ldata.catalog.junctions
    in_region = (j["chrom"].astype(str) == chrom) & (j["end"] >= r_start) & (j["start"] <= r_end)
    if not in_region.any():
        msg = f"no junctions in region {region!r}."
        raise ValueError(msg)
    counts = _group_counts(ldata, list(j.index[in_region]), groupby)
    df = _junction_df(ldata.catalog, counts, min_junction_reads=min_junction_reads)
    mapper = GenomicMapper.from_intervals([(r_start, r_end + 1)], collapse_introns=False)
    return _sashimi_plot(df, mapper, title=f"{region} — junctions", palette=palette,
                         base_size=base_size, save=save)
