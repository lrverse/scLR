"""Per-read CIGAR pileup ("reads 图") — built on the Biobabel grammar.

One row per long read; each read's aligned blocks are boxes, connected by
thin intron lines, coloured by intron-chain cluster, with one facet panel
per sample / group. This is the long-read view ggtranscript / BioSeqUtils
lack.

Aligned blocks are extracted with :func:`sclr.bam.aligned_blocks`, which
splits **only** on CIGAR ``N`` (ref-skips / introns) — unlike
``pysam.get_blocks`` it does not fragment a read at ``D`` deletions, so
no spurious read fragments or introns appear.

This is a Biobabel (ggplot2-python) figure: it returns a composable
``ggplot``. The BAM collection / clustering pipeline is unchanged; only
the render moved off matplotlib.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal, Optional

import pandas as pd

import ggplot2_py as gg
import ggh4x

from sclr.bam import build_bam_bc_to_cell_from_obs
from sclr.bam import open_bam
from sclr.bam import aligned_blocks
from sclr.bam import require_pysam
from sclr.bam import resolve_bam_slices
from ggtracks import GenomicMapper
from sclr.pl._coords import mapper_from_gene
from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._utils import require_catalog
from ggtracks import (
    geom_range, geom_intron, scale_x_genomic, track_palettes,
    theme_tracks, PUB_BASE_SIZE,
)
from ggtracks import finalize_gg, natural_height


ClusterBy = Literal["intron_chain", "tss", "polya", "none"]


def read_stack(
    ldata: LongData,
    gene: str,
    *,
    sample_col: str = "sample_name",
    groupby: Optional[str] = None,
    cluster_by: ClusterBy = "intron_chain",
    max_reads_per_cluster: int = 75,
    max_clusters_per_group: Optional[int] = None,
    min_reads_per_group: int = 1,
    max_groups: Optional[int] = None,
    row_height_per_read: float = 0.025,
    block_linewidth: float = 0.1,
    mapper: Optional[GenomicMapper] = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    collapse_introns: bool = True,
    pad: int = 50,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 1,
    palette: str = "stallion",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """One row per long read; coloured by intron-chain cluster.

    Parameters
    ----------
    ldata
        Container with BAM provenance and a catalog containing ``gene``.
    gene
        Gene whose reads are drawn.
    sample_col
        Column in ``ldata.obs`` naming which BAM each cell came from.
    groupby
        ``obs`` column; reads are stacked in one block per group.
        ``None`` pools every cell.
    cluster_by
        How reads are ordered within a group. ``"intron_chain"`` groups
        reads sharing a splice pattern, which is what makes distinct
        isoforms visible as bands rather than noise.
    max_reads_per_cluster
        Cap on drawn reads per cluster — a plotting cap, not a filter
        on the analysis.
    max_clusters_per_group, min_reads_per_group, max_groups
        Further caps: keep only the largest clusters, drop groups with
        too few reads, and keep only the largest groups. ``None``
        leaves the corresponding cap off.
    row_height_per_read
        Vertical space per read row; shrink it for deep pileups.
    block_linewidth
        Outline width of each aligned block.
    mapper
        Pre-built :class:`GenomicMapper` to share an x-axis with other
        panels. ``None`` derives one from the gene.
    intron_mode, intron_scale, target_gap_width, collapse_introns, pad
        Intron-compression controls forwarded to that mapper —
        ``"scale"`` shrinks introns by ``intron_scale``, ``"clamp"``
        caps each at ``target_gap_width`` bp, ``pad`` widens the span.
    cb_tag, ub_tag, min_mapq
        BAM tags carrying the cell barcode and UMI, and the
        mapping-quality floor.
    min_intron_size
        Minimum CIGAR ``N`` length to treat as an intron (block split);
        shorter skips stay within a block. Default ``1`` (split every N).
    palette
        Named :func:`ggtracks.track_palettes` palette for cluster
        colours.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path; sizing matches what the
        notebook renders. There is no ``show=``: the ``ggplot`` is
        always returned and renders itself once as the cell result.

    Returns
    -------
    ggplot2_py.ggplot
    """
    if min_reads_per_group < 1:
        raise ValueError(f"pl.read_stack: min_reads_per_group={min_reads_per_group}; must be ≥ 1.")
    if max_groups is not None and max_groups < 1:
        raise ValueError(f"pl.read_stack: max_groups={max_groups}; must be ≥ 1 or None.")
    if row_height_per_read <= 0:
        raise ValueError(f"pl.read_stack: row_height_per_read={row_height_per_read}; must be > 0.")
    if max_clusters_per_group is not None and max_clusters_per_group < 1:
        raise ValueError(f"pl.read_stack: max_clusters_per_group={max_clusters_per_group}; must be ≥ 1 or None.")
    require_pysam()
    require_catalog(ldata, "pl.read_stack")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValueError(f"pl.read_stack: gene={gene!r} not in catalog.")
    if mapper is None:
        mapper = mapper_from_gene(
            cat, gene, intron_mode=intron_mode, intron_scale=intron_scale,
            target_gap_width=target_gap_width, collapse_introns=collapse_introns, pad=pad,
        )

    panels = _resolve_panels(ldata, sample_col=sample_col, groupby=groupby)
    labels = [p["label"] for p in panels]
    if not labels:
        raise ValueError("pl.read_stack: no groups to plot.")

    gene_row = cat.genes.loc[gene]
    chrom_user = str(gene_row["chrom"])
    g_start, g_end = mapper.genomic_extent

    rows_per_label: dict[str, list[dict]] = {}
    for panel in panels:
        label = panel["label"]
        reads: list[dict] = []
        for path, panel_cells in panel["bam_to_cells"].items():
            bam_bc_to_cell = build_bam_bc_to_cell_from_obs(ldata.obs, cells=panel_cells)
            reads.extend(_collect_reads(
                path=Path(path), chrom_user=chrom_user, g_start=g_start, g_end=g_end,
                bam_bc_to_cell=bam_bc_to_cell, cb_tag=cb_tag, ub_tag=ub_tag,
                min_mapq=min_mapq, min_intron_size=min_intron_size,
            ))
        clustered = _cluster_reads(reads, by=cluster_by)
        if max_clusters_per_group is not None and cluster_by != "none":
            clustered = _keep_top_clusters(clustered, max_clusters_per_group)
        rows_per_label[label] = _cap_per_cluster(clustered, max_reads_per_cluster)

    surviving = [
        lab for lab in labels if len(rows_per_label[lab]) >= min_reads_per_group
    ]
    if max_groups is not None and len(surviving) > max_groups:
        surviving = sorted(
            surviving, key=lambda lab: -len(rows_per_label[lab]),
        )[:max_groups]
        order = {lab: i for i, lab in enumerate(labels)}
        surviving.sort(key=lambda lab: order[lab])
    labels = surviving
    if not labels:
        raise ValueError(
            f"pl.read_stack: no group reached min_reads_per_group={min_reads_per_group} "
            f"at gene {gene!r}. Lower the threshold or drop groupby."
        )
    if sum(len(rows_per_label[lab]) for lab in labels) == 0:
        raise ValueError(f"pl.read_stack: no reads found at {gene!r} across all groups.")

    return _assemble_read_stack(
        rows_per_label, labels, mapper, gene, cluster_by,
        row_height_per_read=row_height_per_read, palette=palette,
        block_linewidth=block_linewidth, base_size=base_size, save=save,
    )


def _assemble_read_stack(
    rows_per_label, labels, mapper, gene, cluster_by,
    *, row_height_per_read, palette, save, base_size=PUB_BASE_SIZE,
    block_linewidth=0.1,
):
    """Tidy the collected reads into block/intron frames and build the ggplot."""
    # stable cluster -> colour label across all panels
    cluster_label: dict = {}
    def _clab(cid):
        if cid not in cluster_label:
            cluster_label[cid] = f"c{len(cluster_label) + 1}"
        return cluster_label[cid]

    block_rows, intron_rows = [], []
    panel_heights = []
    for label in labels:
        rows = rows_per_label[label]
        panel_heights.append(max(row_height_per_read * len(rows) + 0.2, 0.35))
        for y_idx, r in enumerate(rows):
            clab = _clab(r["cluster_id"])
            strand = "-" if r.get("is_reverse") else "+"
            blocks = sorted(r["blocks"])
            for (bs, be) in blocks:
                block_rows.append({"panel": label, "y": float(y_idx), "xstart": bs,
                                   "xend": be, "cluster": clab})
            for i in range(len(blocks) - 1):
                intron_rows.append({"panel": label, "y": float(y_idx),
                                    "xstart": blocks[i][1], "xend": blocks[i + 1][0],
                                    "strand": strand})

    block_df = pd.DataFrame(block_rows)
    intron_df = pd.DataFrame(intron_rows)
    cats = labels
    block_df["panel"] = pd.Categorical(block_df["panel"], categories=cats, ordered=True)
    if not intron_df.empty:
        intron_df["panel"] = pd.Categorical(intron_df["panel"], categories=cats, ordered=True)

    n_clusters = len(cluster_label)
    fill_values = dict(zip(
        [f"c{i+1}" for i in range(n_clusters)],
        track_palettes(palette, n=n_clusters),
    ))

    p = (
        gg.ggplot()
        + geom_range(gg.aes(xstart="xstart", xend="xend", y="y", fill="cluster"),
                     data=block_df, height=0.8, linewidth=block_linewidth)
    )
    if not intron_df.empty:
        p = p + geom_intron(
            gg.aes(xstart="xstart", xend="xend", y="y"),
            data=intron_df, inherit_aes=False, arrow=None, linewidth=0.3,
        )
    p = (
        p
        + scale_x_genomic(mapper)
        + gg.scale_fill_manual(values=fill_values, name=f"cluster ({cluster_by})", guide="none")
        + ggh4x.facet_grid2(rows="panel", scales="free_y")
        + ggh4x.force_panelsizes(rows=panel_heights)
        + gg.labs(title=f"{gene} — read stack ({cluster_by})", x="Genomic position", y="")
        + theme_tracks(base_size)
        + gg.theme(axis_text_y=gg.element_blank(), axis_ticks_y=gg.element_blank())
    )
    return finalize_gg(p, save=save, height=natural_height(p) + sum(panel_heights))


# ---------------------------------------------------------------------------
# Collection pipeline (preserved; only block extraction switched to (E))
# ---------------------------------------------------------------------------

def _resolve_panels(ldata, *, sample_col, groupby):
    slices = resolve_bam_slices(ldata, sample_col=sample_col)
    if not slices:
        return []
    if groupby is None:
        return [{"label": slc.sample_name, "bam_to_cells": {slc.path: list(slc.cells)}}
                for slc in slices]
    obs = gene_modality(ldata).obs
    if groupby not in obs.columns:
        raise ValueError(f"pl.read_stack: groupby={groupby!r} not in gene.obs.columns.")
    cell_to_path = {c: slc.path for slc in slices for c in slc.cells}
    panel_buf: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for cell, lab in zip(obs.index, obs[groupby].astype(str)):
        path = cell_to_path.get(cell)
        if path is not None:
            panel_buf[lab][path].append(cell)
    return [{"label": lab, "bam_to_cells": dict(by_path)} for lab, by_path in panel_buf.items()]


def _collect_reads(*, path, chrom_user, g_start, g_end, bam_bc_to_cell,
                   cb_tag, ub_tag, min_mapq, min_intron_size=1):
    """One BAM pass: per-read aligned blocks (CIGAR-N only) + intron-chain key."""
    with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
        chrom_map = bh.chrom_map([chrom_user])
        bam_chrom = chrom_map.get(chrom_user)
        if bam_chrom is None:
            return []
        af = bh.af
        seen_umi: dict[tuple[str, str], int] = {}
        out: list[dict] = []
        for read in af.fetch(bam_chrom, max(0, g_start - 1), g_end):
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            if read.mapping_quality < min_mapq:
                continue
            try:
                bc_raw = read.get_tag(cb_tag)
            except KeyError:
                continue
            cell = bam_bc_to_cell.get(bc_raw)
            if cell is None:
                continue
            try:
                umi = read.get_tag(ub_tag)
            except KeyError:
                umi = ""
            if umi:
                key = (cell, umi)
                if key in seen_umi:
                    continue
                seen_umi[key] = 1
            blocks = aligned_blocks(read, min_intron_size=min_intron_size)  # (E): split on N only
            if not blocks:
                continue
            introns = tuple((blocks[i][1], blocks[i + 1][0]) for i in range(len(blocks) - 1))
            out.append({
                "cell": cell, "umi": umi, "blocks": blocks,
                "tss": blocks[0][0] if not read.is_reverse else blocks[-1][1],
                "polya": blocks[-1][1] if not read.is_reverse else blocks[0][0],
                "intron_chain": introns, "is_reverse": read.is_reverse,
            })
        return out


def _cluster_reads(reads, *, by, window=25):
    if not reads:
        return reads
    if by == "intron_chain":
        for r in reads:
            r["cluster_id"] = r["intron_chain"]
    elif by == "tss":
        for r in reads:
            r["cluster_id"] = round(r["tss"] / window) * window
    elif by == "polya":
        for r in reads:
            r["cluster_id"] = round(r["polya"] / window) * window
    elif by == "none":
        for r in reads:
            r["cluster_id"] = 0
    else:
        raise ValueError(
            f"pl.read_stack: cluster_by={by!r}; expected 'intron_chain', 'tss', 'polya', or 'none'."
        )
    cluster_sizes: dict = defaultdict(int)
    for r in reads:
        cluster_sizes[r["cluster_id"]] += 1
    reads.sort(key=lambda r: (-cluster_sizes[r["cluster_id"]], hash(r["cluster_id"]), r["blocks"][0][0]))
    return reads


def _keep_top_clusters(reads, k):
    if not reads:
        return reads
    sizes: dict = defaultdict(int)
    for r in reads:
        sizes[r["cluster_id"]] += 1
    top = {cid for cid, _ in sorted(sizes.items(), key=lambda kv: -kv[1])[:k]}
    return [r for r in reads if r["cluster_id"] in top]


def _cap_per_cluster(reads, n_max):
    counts: dict = defaultdict(int)
    out: list[dict] = []
    for r in reads:
        if counts[r["cluster_id"]] >= n_max:
            continue
        counts[r["cluster_id"]] += 1
        out.append(r)
    return out
