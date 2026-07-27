"""Per-cluster BAM coverage tracks.

Stacks one density panel per cluster above the transcript ideogram
(:func:`sclr.pl.tracks`), sharing the same x-axis via
:class:`~ggtracks.GenomicMapper` for intron compression.

Junction-spanning reads count toward every bin they OVERLAP (trackplot
convention; sashimi handles the junctions separately). Per-UMI dedup is
applied at the visualization level when a UMI tag is available.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal, Optional

import numpy as np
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
from ggtracks import scale_x_genomic, theme_tracks, PUB_BASE_SIZE
from ggtracks import finalize_gg, natural_height


Normalize = Optional[Literal["cpm", "max"]]


def coverage(
    ldata: LongData,
    gene: str,
    *,
    groupby: Optional[str] = None,
    sample_col: str = "sample_name",
    mapper: Optional[GenomicMapper] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    pad: int = 50,
    n_bins: int = 400,
    normalize: Normalize = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    color: Optional[dict[str, str]] = None,
    same_y: bool = False,
    intron_mode: Literal["scale", "clamp"] = "scale",
    target_gap_width: int = 100,
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Per-cluster BAM coverage panels above the gene model.

    BAM paths are resolved from ``ldata.bams`` and the per-cell sample
    tag in ``ldata.obs[sample_col]``. Two usage modes:

    1. **``groupby`` is None** — one panel per BAM in ``ldata.bams``,
       labeled by ``sample_name``.

    2. **``groupby`` is a column on** ``ldata.mod["gene"].obs`` — cells
       are partitioned by that column; each cluster panel aggregates
       reads from whichever BAM the cluster's cells map to (via
       ``obs[sample_col]``).

    Parameters
    ----------
    ldata
        Target :class:`LongData` with a catalog and ``ldata.bams`` set.
    gene
        Gene ID (must be in ``ldata.catalog.genes.index``).
    groupby
        Column in ``ldata.mod["gene"].obs`` to partition cells by.
        When ``None`` (default), one panel per sample is drawn.
    sample_col
        Column on ``ldata.obs`` carrying the per-cell sample tag.
        Default ``"sample_name"``.
    mapper, intron_scale, collapse_introns
        Display-coordinate mapper. When ``mapper`` is None one is
        built from the gene's exons. Share a mapper across plots
        for x-axis consistency.
    pad
        Bp of padding on each side of the gene span when building
        the default mapper. Useful when reads overshoot annotated
        TSS / polyA.
    n_bins
        Number of bins along the DISPLAY axis. The display axis is
        already intron-compressed, so 400 bins typically map to
        2–10 genomic bp per exonic bin.
    normalize
        ``"cpm"`` (default) — counts / total_reads_in_panel × 1e6.
        ``"max"`` — max-normalize per panel to [0, 1].
        ``None`` — raw counts.
    cb_tag, ub_tag, min_mapq
        See :func:`sclr.bam.recover_editing_from_bam`.
    color
        ``{cluster_label -> matplotlib color}``. When None, matplotlib
        cycles through ``tab10``.
    same_y
        When True, all panels share the same y-axis range. When False
        (default) each panel is auto-scaled (``free_y`` facets).
    intron_mode, target_gap_width
        Intron-compression style forwarded to the mapper.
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
    require_pysam()
    require_catalog(ldata, "pl.coverage")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValueError(f"pl.coverage: gene={gene!r} not in catalog.")
    if mapper is None:
        mapper = mapper_from_gene(cat,
            gene, intron_mode=intron_mode, intron_scale=intron_scale,
            target_gap_width=target_gap_width,
            collapse_introns=collapse_introns, pad=pad,
        )

    bam_label_to_path, cells_per_label = _resolve_clusters(
        ldata, sample_col=sample_col, groupby=groupby,
    )
    labels = list(bam_label_to_path.keys())

    gene_row = cat.genes.loc[gene]
    chrom_user = str(gene_row["chrom"])
    g_start, g_end = mapper.genomic_extent

    d_min, d_max = mapper.display_extent
    bin_edges_disp = np.linspace(d_min, d_max, n_bins + 1)
    bin_centers_disp = 0.5 * (bin_edges_disp[:-1] + bin_edges_disp[1:])

    densities: dict[str, np.ndarray] = {}
    metrics: dict[str, dict] = {}
    for label in labels:
        path = bam_label_to_path[label]
        bam_bc_to_cell = build_bam_bc_to_cell_from_obs(
            ldata.obs, cells=cells_per_label.get(label),
        )
        density, m = _compute_coverage_single_bam(
            path=path,
            chrom_user=chrom_user,
            g_start=g_start, g_end=g_end,
            mapper=mapper,
            bin_edges_disp=bin_edges_disp,
            bam_bc_to_cell=bam_bc_to_cell,
            cb_tag=cb_tag, ub_tag=ub_tag,
            min_mapq=min_mapq,
        )
        densities[label] = density
        metrics[label] = m

    if normalize == "cpm":
        for label, arr in densities.items():
            total = arr.sum()
            if total > 0:
                densities[label] = arr / total * 1e6
    elif normalize == "max":
        for label, arr in densities.items():
            m = arr.max()
            if m > 0:
                densities[label] = arr / m
    elif normalize is not None:
        raise ValueError(
            f"pl.coverage: normalize={normalize!r}; expected 'cpm', 'max', or None."
        )

    # ---- assemble grammar plot (data authored in genomic coords) ----
    n_panels = max(len(labels), 1)
    bin_centers_gen = mapper.to_genomic_array(bin_centers_disp)
    cov_rows, badge_rows = [], []
    for label in labels:
        depth = np.asarray(densities[label], dtype=float)
        cov_rows.append(pd.DataFrame({"panel": label, "x": bin_centers_gen, "depth": depth}))
        lo = float(np.floor(np.nanmin(depth))) if depth.size else 0.0
        hi = float(np.ceil(np.nanmax(depth))) if depth.size else 0.0
        badge_rows.append({"panel": label, "xpos": 0.01, "ypos": 0.9,
                           "label": f"[{lo:g}-{hi:g}]"})
    cov_df = pd.concat(cov_rows, ignore_index=True)
    badge_df = pd.DataFrame(badge_rows)
    cov_df["panel"] = pd.Categorical(cov_df["panel"], categories=labels, ordered=True)
    badge_df["panel"] = pd.Categorical(badge_df["panel"], categories=labels, ordered=True)

    fill_values = color if color is not None else None
    yscale = "fixed" if same_y else "free_y"
    ylab = "coverage" if normalize is None else str(normalize)
    p = (
        gg.ggplot()
        + gg.geom_area(gg.aes(x="x", y="depth", fill="panel"), data=cov_df, alpha=0.85)
        + gg.geom_abs_text(gg.aes(xpos="xpos", ypos="ypos", label="label"),
                           data=badge_df, inherit_aes=False, hjust=0.0, size=2.6)
        + scale_x_genomic(mapper)
        + ggh4x.facet_grid2(rows="panel", scales=yscale,
                            labeller=gg.label_wrap_gen(width=13))
        + gg.guides(fill="none")
        + gg.labs(title=gene, x="Genomic position", y=ylab)
        + theme_tracks(base_size)
    )
    if fill_values:
        p = p + gg.scale_fill_manual(values=fill_values)
    return finalize_gg(p, save=save, height=natural_height(p) + 0.5 * n_panels)


def _resolve_clusters(
    ldata: LongData,
    *,
    sample_col: str,
    groupby: Optional[str],
) -> tuple[dict[str, Path], dict[str, list[str]]]:
    """Resolve the per-cluster (label → BAM, cells) view from ``ldata.bams``.

    When ``groupby`` is None, one panel per sample (``sample_name``)
    is produced. When ``groupby`` is a column on
    ``ldata.mod["gene"].obs``, cells are partitioned by that column;
    each cluster pulls reads from whichever BAM the cluster's cells
    belong to via ``obs[sample_col]``.
    """
    slices = resolve_bam_slices(ldata, sample_col=sample_col)
    if not slices:
        raise ValueError(
            "pl.coverage: ldata.bams is empty. Call "
            "ldata.add_bam(path, sample_name=...) first."
        )
    if groupby is None:
        return (
            {slc.sample_name: Path(slc.path) for slc in slices},
            {slc.sample_name: list(slc.cells) for slc in slices},
        )
    if groupby not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"pl.coverage: groupby={groupby!r} not in gene.obs.columns."
        )
    cell_to_sample: dict[str, str] = {}
    sample_to_path: dict[str, str] = {}
    for slc in slices:
        sample_to_path[slc.sample_name] = slc.path
        for c in slc.cells:
            cell_to_sample[c] = slc.sample_name
    groups = gene_modality(ldata).obs[groupby].astype(str)
    by_label: dict[str, list[str]] = defaultdict(list)
    label_to_sample: dict[str, str] = {}
    for cell, lab in zip(gene_modality(ldata).obs_names, groups):
        sample = cell_to_sample.get(cell)
        if sample is None:
            continue  # cell has no sample tag → silently skip
        by_label[lab].append(cell)
        if lab in label_to_sample and label_to_sample[lab] != sample:
            raise ValueError(
                f"pl.coverage: cluster {lab!r} (groupby={groupby!r}) "
                f"contains cells from multiple samples "
                f"({label_to_sample[lab]!r} and {sample!r}); each "
                f"cluster must belong to a single BAM. Stratify by "
                f"sample first, or pass groupby=None for one panel "
                f"per sample."
            )
        label_to_sample[lab] = sample
    return (
        {lab: Path(sample_to_path[sample]) for lab, sample in label_to_sample.items()},
        dict(by_label),
    )


def _compute_coverage_single_bam(
    *,
    path: Path,
    chrom_user: str,
    g_start: int,
    g_end: int,
    mapper: GenomicMapper,
    bin_edges_disp: np.ndarray,
    bam_bc_to_cell: dict[str, str],
    cb_tag: str,
    ub_tag: str,
    min_mapq: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """One full pass over the BAM region producing a display-binned density."""
    n_bins = len(bin_edges_disp) - 1
    counts = np.zeros(n_bins, dtype=np.float64)
    metrics: dict[str, int] = defaultdict(int)
    seen_umis: set[tuple[str, str]] = set()

    with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
        bam_chrom_map = bh.chrom_map([chrom_user])
        bam_chrom = bam_chrom_map.get(chrom_user)
        if bam_chrom is None:
            metrics["chrom_not_in_bam"] = 1
            return counts, dict(metrics)
        af = bh.af
        for read in af.fetch(bam_chrom, max(0, g_start - 1), g_end):
            metrics["reads_total"] += 1
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                metrics["reads_skipped_flag"] += 1
                continue
            if read.mapping_quality < min_mapq:
                metrics["reads_skipped_mapq"] += 1
                continue
            try:
                bc_raw = read.get_tag(cb_tag)
            except KeyError:
                metrics["reads_no_bc"] += 1
                continue
            cell = bam_bc_to_cell.get(bc_raw)
            if cell is None:
                metrics["reads_bc_filtered"] += 1
                continue
            try:
                umi = read.get_tag(ub_tag)
            except KeyError:
                umi = ""
            # Per-UMI dedup at the visualization level — we count each
            # molecule once into the bins it spans. PCR copies of the
            # same UMI would otherwise inflate the panels.
            if umi:
                key = (cell, umi)
                if key in seen_umis:
                    metrics["reads_umi_dup"] += 1
                    continue
                seen_umis.add(key)
            _accumulate_read_blocks(
                read=read, mapper=mapper,
                bin_edges_disp=bin_edges_disp,
                counts=counts,
            )
            metrics["reads_counted"] += 1
    return counts, dict(metrics)


def _accumulate_read_blocks(
    *,
    read,
    mapper: GenomicMapper,
    bin_edges_disp: np.ndarray,
    counts: np.ndarray,
) -> None:
    """Distribute one read's aligned blocks across display bins.

    Blocks are extracted with :func:`sclr.bam.aligned_blocks` — split on
    CIGAR ``N`` only, so a ``D`` deletion stays within a block (unlike
    ``get_blocks``, which would fragment the read and leave a spurious
    coverage dip). Intronic (``N``) gaps are NOT counted toward coverage.
    """
    n_bins = len(counts)
    blocks = aligned_blocks(read, min_intron_size=1)
    for b_start, b_end in blocks:
        d0 = mapper.to_display(b_start)
        d1 = mapper.to_display(b_end)
        # b_start can map past b_end in display if both are clamped to
        # the same boundary; protect.
        if d1 < d0:
            d0, d1 = d1, d0
        lo = int(np.searchsorted(bin_edges_disp, d0, side="right") - 1)
        hi = int(np.searchsorted(bin_edges_disp, d1, side="left"))
        lo = max(lo, 0)
        hi = min(hi, n_bins - 1)
        if hi < lo:
            continue
        counts[lo : hi + 1] += 1.0
