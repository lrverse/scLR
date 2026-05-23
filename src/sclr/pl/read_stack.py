"""Per-read alignment stack (the ScisorWiz canonical figure).

One row per long read. For each read we draw its aligned blocks
(CIGAR M/=/X spans) as horizontal rectangles in display coordinates;
intronic spans (CIGAR N) are NOT drawn — the gap visually encodes
splicing. Reads are clustered by **intron chain** (default — captures
the splice-form), **TSS** (5' end), or **polyA** (3' end), and sorted
within cluster so visually similar reads stack contiguously.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Literal, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from sclr._exceptions import ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.core.coords import GenomicMapper
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_fig, require_catalog


ClusterBy = Literal["intron_chain", "tss", "polya", "none"]


def read_stack(
    ldata: LongData,
    gene: str,
    bam_paths: str | Path | dict[str, str | Path],
    *,
    groupby: Optional[str] = None,
    cluster_by: ClusterBy = "intron_chain",
    max_reads_per_cluster: int = 75,
    max_clusters_per_group: Optional[int] = None,
    min_reads_per_group: int = 1,
    max_groups: Optional[int] = None,
    row_height_per_read: float = 0.04,
    mapper: Optional[GenomicMapper] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    pad: int = 50,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    color: Optional[dict[str, str]] = None,
    cluster_palette: str = "tab10",
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save: str | Path | None = None,
    fig: Optional[Figure] = None,
) -> Figure:
    """One row per long read; colors by intron-chain cluster.

    Parameters
    ----------
    ldata
        :class:`LongData` with a catalog (for gene bounds + mapper).
    gene
        Gene ID.
    bam_paths
        Path or ``{label -> path}`` dict; see :func:`pl.coverage`.
    groupby
        Column in ``ldata.gene.obs`` to partition a single BAM by.
        Ignored when ``bam_paths`` is a dict (which already encodes
        groups).
    cluster_by
        ``"intron_chain"`` (default) — group reads by their intron set
        (i.e. same splice form). Most informative for isoform structure.
        ``"tss"`` / ``"polya"`` — group by 5' / 3' end (rounded to
        ``cluster_window`` bp). ``"none"`` — no clustering; sort by
        genomic start.
    max_reads_per_cluster
        Cap reads per group (or per intron chain when ``groupby`` is
        None and clustering is by chain). Reads are sampled WITHOUT
        replacement; we keep the first N in encounter order for
        reproducibility.
    max_clusters_per_group
        Per panel (group), cap the number of distinct intron-chain
        clusters drawn. Top clusters are kept by size. ``None``
        (default) draws every cluster. Use this on full-length cDNA
        data where a single cell type can spawn hundreds of singleton
        intron chains — pruning to e.g. ``5`` keeps the panel readable.
        Ignored when ``cluster_by='none'``.
    min_reads_per_group
        Drop groups whose total read count (after de-duplication and
        per-cluster capping) is below this threshold. Default 1
        — i.e., empty groups are silently dropped but otherwise all
        groups are kept. Raise to e.g. ``10`` to suppress sparse
        groups whose panels would be almost blank.
    max_groups
        Optional cap on the total number of group panels rendered;
        the largest ``max_groups`` groups (by surviving read count)
        are kept. ``None`` (default) keeps every group that passes
        ``min_reads_per_group``.
    row_height_per_read
        Vertical inches contributed per read row to the auto-computed
        figure height. Default ``0.04``. Lower values (e.g. ``0.025``)
        produce a more compact figure when many groups are present;
        higher values produce a more spacious view per read. Ignored
        when an explicit ``figsize`` (or ``fig=``) is supplied.
    mapper, intron_scale, collapse_introns, pad
        Coordinate-mapping options.
    color
        ``{cluster_label_or_group_label -> color}``. When omitted,
        ``cluster_palette`` is sampled.
    cluster_palette
        matplotlib palette name for auto-coloring intron-chain clusters.
    figsize
        Explicit ``(width, height)`` in inches. ``None`` (default)
        auto-computes height from the surviving per-group row counts
        — pass ``figsize`` to override (avoid ``fig.set_size_inches``
        after the function returns; that resizes the laid-out
        gridspec and squashes the rows into illegible bands).

    Returns
    -------
    matplotlib.figure.Figure
    """
    if min_reads_per_group < 1:
        raise ValidationError(
            f"pl.read_stack: min_reads_per_group={min_reads_per_group}; "
            "must be ≥ 1."
        )
    if max_groups is not None and max_groups < 1:
        raise ValidationError(
            f"pl.read_stack: max_groups={max_groups}; must be ≥ 1 or None."
        )
    if row_height_per_read <= 0:
        raise ValidationError(
            f"pl.read_stack: row_height_per_read={row_height_per_read}; "
            "must be > 0."
        )
    if max_clusters_per_group is not None and max_clusters_per_group < 1:
        raise ValidationError(
            f"pl.read_stack: max_clusters_per_group={max_clusters_per_group}; "
            "must be ≥ 1 or None."
        )
    require_pysam()
    require_catalog(ldata, "pl.read_stack")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValidationError(f"pl.read_stack: gene={gene!r} not in catalog.")
    if mapper is None:
        mapper = cat.coords.from_gene(
            gene, intron_scale=intron_scale,
            collapse_introns=collapse_introns, pad=pad,
        )

    bam_label_to_path, cells_per_label = _resolve_groups(
        ldata, bam_paths, groupby=groupby,
    )
    labels = list(bam_label_to_path.keys())
    if not labels:
        raise ValidationError("pl.read_stack: no groups to plot.")

    gene_row = cat.genes.loc[gene]
    chrom_user = str(gene_row["chrom"])
    g_start, g_end = mapper.genomic_extent

    rows_per_label: dict[str, list[dict]] = {}
    for label in labels:
        path = bam_label_to_path[label]
        cells = cells_per_label.get(label)
        bam_bc_to_cell = (
            build_bam_bc_to_cell(cells, strip_regex=bc_strip_regex)
            if cells is not None
            else build_bam_bc_to_cell(
                list(ldata.gene.obs_names), strip_regex=bc_strip_regex
            )
        )
        reads = _collect_reads(
            path=path,
            chrom_user=chrom_user, g_start=g_start, g_end=g_end,
            bam_bc_to_cell=bam_bc_to_cell,
            cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
        )
        clustered = _cluster_reads(reads, by=cluster_by)
        if max_clusters_per_group is not None and cluster_by != "none":
            clustered = _keep_top_clusters(
                clustered, max_clusters_per_group,
            )
        capped = _cap_per_cluster(clustered, max_reads_per_cluster)
        rows_per_label[label] = capped

    # Filter sparse / empty groups (post-dedup, post-cap counts).
    surviving = [
        label for label in labels
        if len(rows_per_label[label]) >= min_reads_per_group
    ]
    # When max_groups is set, keep the largest by surviving-read count.
    if max_groups is not None and len(surviving) > max_groups:
        surviving = sorted(
            surviving, key=lambda l: -len(rows_per_label[l]),
        )[:max_groups]
        # Preserve original ordering across the survivors for stable
        # panel layout.
        original_order = {l: i for i, l in enumerate(labels)}
        surviving.sort(key=lambda l: original_order[l])
    labels = surviving
    if not labels:
        raise ValidationError(
            f"pl.read_stack: no group reached min_reads_per_group="
            f"{min_reads_per_group} at gene {gene!r}. Lower the threshold "
            "or drop groupby."
        )

    n = max(len(labels), 1)
    rows_total = sum(len(rows_per_label[l]) for l in labels)
    if rows_total == 0:
        raise ValidationError(
            f"pl.read_stack: no reads found at {gene!r} across all groups."
        )
    panel_heights = [
        max(row_height_per_read * len(rows_per_label[l]) + 0.3, 0.5)
        for l in labels
    ]
    fig_height = sum(panel_heights) + 0.3
    fig_width = 8.0
    if figsize is not None:
        fig_width, fig_height = float(figsize[0]), float(figsize[1])
    if fig is None:
        fig, axes = plt.subplots(
            n, 1, figsize=(fig_width, fig_height),
            sharex=True,
            gridspec_kw={"height_ratios": panel_heights},
        )
        if n == 1:
            axes = [axes]
    else:
        axes = fig.subplots(
            n, 1, sharex=True,
            gridspec_kw={"height_ratios": panel_heights},
        )
        if n == 1:
            axes = [axes]
    cmap = plt.get_cmap(cluster_palette)
    for ax, label in zip(axes, labels):
        rows = rows_per_label[label]
        if not rows:
            ax.set_title(f"{label} (no reads)", fontsize=8)
            ax.set_yticks([])
            continue
        cluster_color: dict = {}
        next_color_id = 0
        for y_idx, r in enumerate(rows):
            cid = r["cluster_id"]
            if cid not in cluster_color:
                if color is not None and cid in color:
                    cluster_color[cid] = color[cid]
                else:
                    cluster_color[cid] = cmap(next_color_id % cmap.N)
                    next_color_id += 1
            c = cluster_color[cid]
            for b_start, b_end in r["blocks"]:
                d0 = mapper.to_display(b_start)
                d1 = mapper.to_display(b_end)
                ax.add_patch(Rectangle(
                    (min(d0, d1), y_idx - 0.4),
                    abs(d1 - d0), 0.8,
                    facecolor=c, edgecolor="none",
                ))
            # Thin connector between blocks (the "intron line").
            if len(r["blocks"]) >= 2:
                left = mapper.to_display(min(b[0] for b in r["blocks"]))
                right = mapper.to_display(max(b[1] for b in r["blocks"]))
                ax.plot([left, right], [y_idx, y_idx],
                        color=c, linewidth=0.3, alpha=0.4, zorder=0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.invert_yaxis()
        ax.set_yticks([])
        ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlim(mapper.display_extent)
    disp, gen = mapper.tick_positions(n=5)
    axes[-1].set_xticks(disp)
    axes[-1].set_xticklabels([f"{int(g):,}" for g in gen], fontsize=7)
    axes[-1].set_xlabel(
        "Genomic position (intron-compressed)"
        if mapper.intron_scale < 1.0 else "Genomic position"
    )
    fig.suptitle(f"{gene} — read stack (cluster_by={cluster_by})")

    return _finalize_fig(fig, show=show, save=save)


def _resolve_groups(
    ldata: LongData,
    bam_paths,
    *,
    groupby: Optional[str],
) -> tuple[dict[str, Path], dict[str, list[str]]]:
    """Mirror of :func:`pl.coverage._resolve_clusters`."""
    if isinstance(bam_paths, dict):
        if groupby is not None:
            raise ValidationError(
                "pl.read_stack: pass EITHER bam_paths dict OR "
                "(single path, groupby) — not both."
            )
        return ({str(k): Path(v) for k, v in bam_paths.items()}, {})
    if groupby is None:
        return {"all": Path(bam_paths)}, {}
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"pl.read_stack: groupby={groupby!r} not in gene.obs.columns."
        )
    groups = ldata.gene.obs[groupby].astype(str)
    by_label: dict[str, list[str]] = defaultdict(list)
    for cell, lab in zip(ldata.gene.obs_names, groups):
        by_label[lab].append(cell)
    return {lab: Path(bam_paths) for lab in by_label}, dict(by_label)


def _collect_reads(
    *,
    path: Path,
    chrom_user: str, g_start: int, g_end: int,
    bam_bc_to_cell: dict[str, str],
    cb_tag: str, ub_tag: str,
    min_mapq: int,
) -> list[dict]:
    """One full pass: collect per-read alignment blocks + intron chain key."""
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
            blocks = read.get_blocks()
            if not blocks:
                continue
            introns = tuple(
                (blocks[i][1], blocks[i + 1][0])
                for i in range(len(blocks) - 1)
            )
            out.append({
                "cell": cell,
                "umi": umi,
                "blocks": blocks,
                "tss": blocks[0][0] if not read.is_reverse else blocks[-1][1],
                "polya": blocks[-1][1] if not read.is_reverse else blocks[0][0],
                "intron_chain": introns,
                "is_reverse": read.is_reverse,
            })
        return out


def _cluster_reads(
    reads: list[dict], *, by: ClusterBy, window: int = 25,
) -> list[dict]:
    """Annotate each read with a ``cluster_id`` and stable-sort by it."""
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
        raise ValidationError(
            f"pl.read_stack: cluster_by={by!r}; "
            f"expected 'intron_chain', 'tss', 'polya', or 'none'."
        )
    # Sort: larger clusters first, then within each cluster by 5' position.
    cluster_sizes: dict = defaultdict(int)
    for r in reads:
        cluster_sizes[r["cluster_id"]] += 1
    reads.sort(
        key=lambda r: (-cluster_sizes[r["cluster_id"]], hash(r["cluster_id"]),
                       r["blocks"][0][0])
    )
    return reads


def _keep_top_clusters(reads: list[dict], k: int) -> list[dict]:
    """Drop reads whose cluster_id is not among the top-``k`` largest."""
    if not reads:
        return reads
    sizes: dict = defaultdict(int)
    for r in reads:
        sizes[r["cluster_id"]] += 1
    top = set(
        cid for cid, _ in sorted(
            sizes.items(), key=lambda kv: -kv[1],
        )[:k]
    )
    return [r for r in reads if r["cluster_id"] in top]


def _cap_per_cluster(reads: list[dict], n_max: int) -> list[dict]:
    """Keep the first ``n_max`` reads per cluster_id (preserving sort order)."""
    counts: dict = defaultdict(int)
    out: list[dict] = []
    for r in reads:
        if counts[r["cluster_id"]] >= n_max:
            continue
        counts[r["cluster_id"]] += 1
        out.append(r)
    return out
