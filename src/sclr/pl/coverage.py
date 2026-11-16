"""Per-group BAM coverage tracks over the gene model's x axis.

Each molecule (one per cell × UMI) is counted into every display bin its
aligned blocks overlap; CIGAR ``N`` gaps are not counted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, TypeVar

import ggplot2_py as gg
import numpy as np
import pandas as pd
from ggtracks import (
    PUB_BASE_SIZE,
    GenomicMapper,
    Track,
    geom_coverage,
    plot_tracks,
    track_palettes,
)
from lrdata import LongData

from sclr.bam import aligned_blocks, require_pysam, resolve_bam_context
from sclr.bam._io import collapse_umis, iter_gene_reads
from sclr.pl._coords import mapper_from_gene
from sclr.pl._utils import get_obs_column, ordered_categories

T = TypeVar("T")

Normalize = Literal["cpm", "max"] | None


def track_labels(ldata: LongData, *, groupby: str | None, sample_col: str) -> pd.Series:
    """Track label per cell: ``obs[groupby]``, or the sample name when ``groupby`` is ``None``.

    Cells without a value are dropped; the categories follow the column's
    declared order (categorical) or first appearance.
    """
    if groupby is not None:
        values = get_obs_column(ldata, groupby)
    elif sample_col in ldata.obs.columns:
        values = ldata.obs[sample_col]
    else:
        msg = f"sample_col={sample_col!r} not in ldata.obs.columns"
        raise ValueError(msg)
    order = [str(c) for c in ordered_categories(values)]
    values = values.dropna().astype(str)
    return pd.Series(pd.Categorical(values, categories=order), index=values.index)


def iter_track_molecules(
    ldata: LongData,
    gene: str,
    mapper: GenomicMapper,
    labels: pd.Series,
    *,
    extract: Callable[[object], T],
    sample_col: str,
    cb_tag: str,
    ub_tag: str,
    min_mapq: int,
) -> Iterator[tuple[str, T]]:
    """Yield ``(track, extract(read))`` for every molecule of a labelled cell over the mapper's extent.

    A molecule (cell × UMI, from every BAM of ``ldata``) is its read with
    the longest reference span.
    """
    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    g_start, g_end = mapper.genomic_extent
    locus = pd.DataFrame(
        {"chrom": [str(ldata.catalog.genes.loc[gene, "chrom"])], "start": [g_start], "end": [g_end - 1]},
        index=[gene],
    )
    label_of = labels.astype(str).to_dict()
    # a coverage track shows every read over the locus, as a genome browser does
    reads = iter_gene_reads(ctx, locus, strand=None, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq)
    for cell, _umi, x in collapse_umis(reads, extract):
        track = label_of.get(cell)
        if track is not None:
            yield track, x


def coverage_frame(
    ldata: LongData,
    gene: str,
    mapper: GenomicMapper,
    *,
    groupby: str | None,
    sample_col: str,
    n_bins: int,
    normalize: Normalize,
    cb_tag: str,
    ub_tag: str,
    min_mapq: int,
) -> pd.DataFrame:
    """Binned coverage per group: columns ``track``, ``xstart``, ``xend``, ``depth``."""
    if normalize not in ("cpm", "max", None):
        msg = f"normalize={normalize!r}; expected 'cpm', 'max' or None."
        raise ValueError(msg)
    labels = track_labels(ldata, groupby=groupby, sample_col=sample_col)
    edges = np.linspace(*mapper.display_extent, n_bins + 1)
    g_start, g_end = mapper.genomic_extent
    diff = {str(track): np.zeros(n_bins + 1) for track in labels.cat.categories}
    for track, read_blocks in iter_track_molecules(ldata, gene, mapper, labels, extract=aligned_blocks,
                                                   sample_col=sample_col, cb_tag=cb_tag, ub_tag=ub_tag,
                                                   min_mapq=min_mapq):
        # 1-based half-open blocks inside the extent; the molecule counts once in
        # every display bin one of its blocks intersects
        blocks = np.asarray(read_blocks, dtype=float).reshape(-1, 2) + 1.0
        blocks = blocks[(blocks[:, 1] > g_start) & (blocks[:, 0] < g_end)]
        if not len(blocks):
            continue
        disp = np.sort(mapper.to_display_array(blocks.ravel()).reshape(-1, 2), axis=1)
        lo = np.clip(np.searchsorted(edges, disp[:, 0], side="right") - 1, 0, n_bins - 1)
        hi = np.clip(np.searchsorted(edges, disp[:, 1], side="left") - 1, 0, n_bins - 1)
        lo, hi = lo[hi >= lo], hi[hi >= lo]
        if not len(lo):
            continue
        run = np.flatnonzero(np.r_[True, lo[1:] > np.maximum.accumulate(hi)[:-1]])
        np.add.at(diff[track], lo[run], 1.0)
        np.add.at(diff[track], np.maximum.reduceat(hi, run) + 1, -1.0)
    gen_edges = mapper.to_genomic_array(edges)
    frames = []
    for track, d in diff.items():
        depth = np.cumsum(d)[:n_bins]
        if normalize == "cpm" and depth.sum() > 0:
            depth = depth / depth.sum() * 1e6
        elif normalize == "max" and depth.max() > 0:
            depth = depth / depth.max()
        frames.append(pd.DataFrame({"track": track, "xstart": gen_edges[:-1],
                                    "xend": gen_edges[1:], "depth": depth}))
    return pd.concat(frames, ignore_index=True)


def coverage_tracks(ldata, gene, mapper, **kwargs) -> list[Track]:
    """Build one :class:`~ggtracks.Track` per group sharing a ``[0-max]`` y range.

    The range is badged on the first track; ``kwargs`` go to :func:`coverage_frame`.
    """
    cov = coverage_frame(ldata, gene, mapper, **kwargs)
    labels = list(dict.fromkeys(cov["track"]))
    ymax = float(cov["depth"].max())
    y_kw = {"y_limits": (0.0, ymax * 1.02), "y_breaks": [0.0], "y_labels": [""]} if ymax > 0 else {}
    tracks = []
    for i, (label, colour) in enumerate(zip(labels, track_palettes("ggtracks", n=len(labels)), strict=False)):
        layer = geom_coverage(
            gg.aes(xstart="xstart", xend="xend", y="depth"),
            data=cov[cov["track"] == label], fill=colour, colour=colour, alpha=0.85,
        )
        tracks.append(Track(label, [layer], height=0.5,
                            range_label=bool(y_kw) and i == 0, **y_kw))
    return tracks


def coverage(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    *,
    groupby: str | None = None,
    sample_col: str = "sample_name",
    mapper: GenomicMapper | None = None,
    n_bins: int = 400,
    normalize: Normalize = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Per-group BAM coverage tracks for one gene.

    Parameters
    ----------
    ldata
        Container with a catalog and ``ldata.bams``.
    gene
        Gene id in ``ldata.catalog.genes``.
    groupby
        ``mod["gene"].obs`` column partitioning cells into tracks; ``None``
        draws one track per sample.
    sample_col
        ``ldata.obs`` column naming each cell's sample (BAM).
    mapper
        Shared :class:`~ggtracks.GenomicMapper`; ``None`` builds one from
        the gene with 50 bp of flank.
    n_bins
        Bins along the display axis.
    normalize
        ``"cpm"`` scales each track to counts per million, ``"max"`` to its
        own peak, ``None`` keeps molecule counts.
    cb_tag, ub_tag, min_mapq
        BAM barcode / UMI tags and mapping-quality floor.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    require_pysam()
    if ldata.catalog is None:
        msg = "ldata.catalog is required."
        raise ValueError(msg)
    if mapper is None:
        mapper = mapper_from_gene(ldata.catalog, gene, pad=50)
    tracks = coverage_tracks(
        ldata, gene, mapper, groupby=groupby, sample_col=sample_col, n_bins=n_bins,
        normalize=normalize, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
    )
    return plot_tracks(tracks, mapper, title=gene, base_size=base_size, save=save)
