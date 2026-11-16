"""Per-read pileup: one row per long read, grouped by intron-chain cluster.

Aligned blocks come from :func:`sclr.bam.aligned_blocks`, which splits only
on CIGAR ``N``; a ``D`` deletion stays inside its block.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Literal

import ggplot2_py as gg
import numpy as np
import pandas as pd
from ggtracks import (
    PUB_BASE_SIZE,
    GenomicMapper,
    Track,
    geom_intron,
    geom_range,
    plot_tracks,
    to_intron,
    track_palettes,
)
from lrdata import LongData

from sclr.bam import aligned_blocks, require_pysam
from sclr.pl._coords import mapper_from_gene
from sclr.pl.coverage import iter_track_molecules, track_labels

ClusterBy = Literal["intron_chain", "tss", "polya", "none"]
_READ_COLUMNS = ["blocks", "intron_chain", "tss", "polya"]


def read_stack(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    *,
    sample_col: str = "sample_name",
    groupby: str | None = None,
    cluster_by: ClusterBy = "intron_chain",
    max_reads_per_cluster: int = 75,
    max_clusters_per_group: int | None = None,
    min_reads_per_group: int = 1,
    max_groups: int | None = None,
    mapper: GenomicMapper | None = None,
    pad: int = 50,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 1,
    palette: str = "ggtracks",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """One row per long read, coloured by cluster, one track per group.

    Parameters
    ----------
    ldata
        Container with ``ldata.bams`` and a catalog containing ``gene``.
    gene
        Gene id in ``ldata.catalog.genes``.
    sample_col
        ``ldata.obs`` column naming each cell's sample (BAM).
    groupby
        ``obs`` column; one track per group. ``None`` draws one per sample.
    cluster_by
        Row grouping: ``"intron_chain"`` (shared splice pattern), ``"tss"``
        / ``"polya"`` (25 bp windows on the read end) or ``"none"``.
    max_reads_per_cluster, max_clusters_per_group, min_reads_per_group, max_groups
        Drawing caps: reads kept per cluster, largest clusters kept per
        group, smallest group drawn, and largest groups kept.
    mapper
        Shared :class:`~ggtracks.GenomicMapper`; ``None`` builds one from
        the gene with ``pad`` bp of flank.
    pad
        Flank added to the default mapper on each side.
    cb_tag, ub_tag, min_mapq
        BAM barcode / UMI tags and mapping-quality floor.
    min_intron_size
        Shortest CIGAR ``N`` that splits a read into blocks.
    palette
        ggtracks palette for the clusters.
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
        mapper = mapper_from_gene(ldata.catalog, gene, pad=pad)

    labels = track_labels(ldata, groupby=groupby, sample_col=sample_col)
    records: dict[str, list[tuple]] = {str(track): [] for track in labels.cat.categories}
    for track, record in iter_track_molecules(ldata, gene, mapper, labels,
                                              extract=partial(_read_record, min_intron_size=min_intron_size),
                                              sample_col=sample_col, cb_tag=cb_tag, ub_tag=ub_tag,
                                              min_mapq=min_mapq):
        if record is not None:
            records[track].append(record)
    reads_per_label: dict[str, pd.DataFrame] = {}
    for label, rows in records.items():
        reads = _cluster_reads(pd.DataFrame(rows, columns=_READ_COLUMNS), by=cluster_by)
        if max_clusters_per_group is not None and cluster_by != "none":
            top = reads["_code"].drop_duplicates().head(max_clusters_per_group)
            reads = reads[reads["_code"].isin(top)]
        reads_per_label[label] = reads[reads.groupby("_code").cumcount() < max_reads_per_cluster]

    labels = [lab for lab, r in reads_per_label.items() if len(r) >= min_reads_per_group]
    if max_groups is not None and len(labels) > max_groups:
        largest = set(sorted(labels, key=lambda lab: -len(reads_per_label[lab]))[:max_groups])
        labels = [lab for lab in labels if lab in largest]
    if not labels:
        msg = f"no group has >= {min_reads_per_group} reads at {gene!r}; lower min_reads_per_group."
        raise ValueError(msg)

    cluster_label: dict = {}
    block_frames, intron_frames = [], []
    for label in labels:
        r = reads_per_label[label].reset_index(drop=True)
        for cid in r["cluster_id"]:
            cluster_label.setdefault(cid, f"c{len(cluster_label) + 1}")
        rows = r[["blocks"]].assign(
            track=label, y=np.arange(len(r), dtype=float),
            cluster=[cluster_label[c] for c in r["cluster_id"]],
        ).explode("blocks")
        xy = pd.DataFrame(rows["blocks"].tolist(), index=rows.index, columns=["xstart", "xend"])
        frame = pd.concat([rows.drop(columns="blocks"), xy], axis=1)
        block_frames.append(frame)
        intron_frames.append(to_intron(frame, group_var="y"))
    blocks = pd.concat(block_frames, ignore_index=True)
    introns = pd.concat(intron_frames, ignore_index=True)

    fill = dict(zip(cluster_label.values(), track_palettes(palette, n=len(cluster_label)), strict=False))
    tracks = []
    for label in labels:
        layers = [geom_range(gg.aes(xstart="xstart", xend="xend", y="y", fill="cluster"),
                             data=blocks[blocks["track"] == label], height=0.8, linewidth=0.1)]
        sub = introns[introns["track"] == label]
        if len(sub):
            layers.append(geom_intron(gg.aes(xstart="xstart", xend="xend", y="y"),
                                      data=sub, inherit_aes=False, arrow=None, linewidth=0.3))
        n_rows = len(reads_per_label[label])
        tracks.append(Track(label, layers, height=max(0.025 * n_rows + 0.2, 0.35),
                            y_breaks=[0.0], y_labels=[""]))
    tracks[0].layers.append(gg.scale_fill_manual(values=fill, guide="none"))
    return plot_tracks(tracks, mapper, title=f"{gene} — read stack ({cluster_by})",
                       base_size=base_size, save=save)


def _read_record(read, *, min_intron_size: int) -> tuple | None:
    """Return ``(blocks, intron_chain, tss, polya)`` of one read.

    Blocks and introns are 1-based half-open; ``tss`` / ``polya`` are the
    1-based positions of the read's first and last aligned base. ``None``
    when the read has no aligned block.
    """
    blocks = [(s + 1, e + 1) for s, e in aligned_blocks(read, min_intron_size=min_intron_size)]
    if not blocks:
        return None
    chain = tuple((blocks[i][1], blocks[i + 1][0]) for i in range(len(blocks) - 1))
    first, last = blocks[0][0], blocks[-1][1] - 1
    return blocks, chain, last if read.is_reverse else first, first if read.is_reverse else last


def _cluster_reads(reads: pd.DataFrame, *, by: ClusterBy, window: int = 25) -> pd.DataFrame:
    """Assign ``cluster_id`` / ``_code`` and order reads cluster-major (largest first)."""
    if by == "intron_chain":
        key = reads["intron_chain"]
    elif by in ("tss", "polya"):
        key = (reads[by] / window).round() * window
    elif by == "none":
        key = pd.Series(0, index=reads.index)
    else:
        msg = f"cluster_by={by!r}; expected 'intron_chain', 'tss', 'polya' or 'none'."
        raise ValueError(msg)
    codes, _ = pd.factorize(key)
    size = np.bincount(codes)[codes] if len(codes) else codes
    reads = reads.assign(cluster_id=key, _code=codes, _size=size,
                         _start=[b[0][0] for b in reads["blocks"]])
    return reads.sort_values(["_size", "_code", "_start"], ascending=[False, True, True],
                             kind="stable")
