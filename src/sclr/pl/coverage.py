"""Per-cluster BAM coverage tracks.

DESIGN §9.3. Stacks one density panel per cluster above the
transcript ideogram (:func:`sclr.pl.tracks`), sharing the same x-axis
via :class:`~sclr.core.coords.GenomicMapper` for intron compression.

The coverage primitive is BAM-driven:

  1. Open each cluster's BAM (per-cluster file → indexed by cluster
     label) OR use ``groupby=`` to assign cells from a single BAM to
     groups via ``ldata.gene.obs[groupby]``.
  2. For each read passing CB/UMI/MAPQ filters, count it toward the
     bin (in DISPLAY coordinates) that its 5'-most aligned position
     falls into. Junction-spanning reads count toward every bin they
     OVERLAP — this is the trackplot convention; sashimi handles the
     junctions separately.
  3. CPM normalize per-cluster by default; ``normalize=None`` to keep
     raw counts.

Per DESIGN Principle 4 the count is per-UMI majority vote when a UMI
tag is available; otherwise per-read. (Coverage tracks are visual —
PCR-duplicate inflation is not as costly here as in per-cell rate
matrices, but per-UMI is still preferred when possible.)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Literal, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._exceptions import ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.core.coords import GenomicMapper
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_fig, require_catalog


Normalize = Optional[Literal["cpm", "max"]]


def coverage(
    ldata: LongData,
    gene: str,
    bam_paths: str | Path | dict[str, str | Path],
    *,
    groupby: Optional[str] = None,
    mapper: Optional[GenomicMapper] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    pad: int = 50,
    n_bins: int = 400,
    normalize: Normalize = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    color: Optional[dict[str, str]] = None,
    same_y: bool = False,
    show: bool = True,
    save: str | Path | None = None,
    fig: Optional[Figure] = None,
) -> Figure:
    """Per-cluster BAM coverage panels above the gene model.

    Two usage modes:

    1. **``bam_paths`` is a dict** ``{cluster_label -> path}`` —
       one BAM per cluster (typical for sicelore aggregated outputs
       split by celltype, or per-flowcell BAMs labeled by sample).
       Cluster panels are drawn in dict-iteration order.

    2. **``bam_paths`` is a single path** AND ``groupby`` is supplied
       — cells from one BAM are partitioned by
       ``ldata.gene.obs[groupby]``; one panel per group. The CB tag
       is matched to ``obs_names`` via :func:`build_bam_bc_to_cell`.

    Parameters
    ----------
    ldata
        Target :class:`LongData` with a catalog.
    gene
        Gene ID (must be in ``ldata.catalog.genes.index``).
    bam_paths
        Single path OR ``{label -> path}`` dict; see modes above.
    groupby
        Column in ``ldata.gene.obs`` to partition a single BAM by.
        Only used when ``bam_paths`` is a single path.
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
    cb_tag, ub_tag, bc_strip_regex, min_mapq
        See :func:`sclr.bam.recover_editing_from_bam`.
    color
        ``{cluster_label -> matplotlib color}``. When None, matplotlib
        cycles through ``tab10``.
    same_y
        When True, all panels share the same y-axis range. When False
        (default) each panel is auto-scaled.
    fig
        Existing figure to attach to (useful for composite plots).
        When None, one is created with size ``(8, 0.8*n + 0.4)``.
    show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.figure.Figure
    """
    require_pysam()
    require_catalog(ldata, "pl.coverage")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValidationError(f"pl.coverage: gene={gene!r} not in catalog.")
    if mapper is None:
        mapper = cat.coords.from_gene(
            gene, intron_scale=intron_scale,
            collapse_introns=collapse_introns, pad=pad,
        )

    # Resolve dict-style vs single-path-with-groupby.
    bam_label_to_path, cells_per_label = _resolve_clusters(
        ldata, bam_paths, groupby=groupby,
    )
    labels = list(bam_label_to_path.keys())

    # Gene span in genomic coords.
    gene_row = cat.genes.loc[gene]
    chrom_user = str(gene_row["chrom"])
    g_start, g_end = mapper.genomic_extent

    # Build a single set of display bin edges.
    d_min, d_max = mapper.display_extent
    bin_edges_disp = np.linspace(d_min, d_max, n_bins + 1)
    bin_edges_gen = mapper.to_genomic_array(bin_edges_disp)
    bin_centers_disp = 0.5 * (bin_edges_disp[:-1] + bin_edges_disp[1:])

    densities: dict[str, np.ndarray] = {}
    metrics: dict[str, dict] = {}
    for label in labels:
        path = bam_label_to_path[label]
        bam_bc_to_cell = _build_bc_lookup(
            cells_per_label.get(label),
            ldata=ldata,
            strip_regex=bc_strip_regex,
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
        raise ValidationError(
            f"pl.coverage: normalize={normalize!r}; expected 'cpm', 'max', or None."
        )

    # Plot ----------------------------------------------------------------
    n = max(len(labels), 1)
    if fig is None:
        fig, axes = plt.subplots(n, 1, figsize=(8, 0.8 * n + 0.4),
                                 sharex=True, sharey=same_y)
        if n == 1:
            axes = [axes]
    else:
        axes = fig.subplots(n, 1, sharex=True, sharey=same_y)
        if n == 1:
            axes = [axes]
    color_cycler = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, ax) in enumerate(zip(labels, axes)):
        c = (color or {}).get(label, color_cycler[i % len(color_cycler)])
        ax.fill_between(bin_centers_disp, 0, densities[label], color=c, alpha=0.8)
        ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
    axes[-1].set_xlim(mapper.display_extent)
    disp, gen = mapper.tick_positions(n=5)
    axes[-1].set_xticks(disp)
    axes[-1].set_xticklabels([f"{int(g):,}" for g in gen], fontsize=7)
    axes[-1].set_xlabel(
        "Genomic position (intron-compressed)"
        if mapper.intron_scale < 1.0 else "Genomic position"
    )
    fig.suptitle(gene)
    fig._sclr_coverage_metrics = metrics  # type: ignore[attr-defined]

    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_clusters(
    ldata: LongData,
    bam_paths,
    *,
    groupby: Optional[str],
) -> tuple[dict[str, Path], dict[str, list[str]]]:
    """Resolve (bam_paths, groupby) into a uniform per-cluster view.

    Returns ``(label_to_path, label_to_cells_or_None)``. ``cells`` is
    ``None`` when no cell partition is needed (separate BAM per label).
    """
    if isinstance(bam_paths, dict):
        if groupby is not None:
            raise ValidationError(
                "pl.coverage: pass EITHER `bam_paths` as a {label: path} "
                "dict OR `bam_paths` as a single path with `groupby`. "
                "Both at once is ambiguous."
            )
        return ({str(k): Path(v) for k, v in bam_paths.items()},
                {})
    # Single path with groupby.
    if groupby is None:
        # Single panel, label = "all".
        return {"all": Path(bam_paths)}, {}
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"pl.coverage: groupby={groupby!r} not in gene.obs.columns."
        )
    groups = ldata.gene.obs[groupby].astype(str)
    by_label: dict[str, list[str]] = defaultdict(list)
    for cell, lab in zip(ldata.gene.obs_names, groups):
        by_label[lab].append(cell)
    return (
        {lab: Path(bam_paths) for lab in by_label},
        dict(by_label),
    )


def _build_bc_lookup(
    cells_or_none: Optional[list[str]],
    *,
    ldata: LongData,
    strip_regex: str,
) -> dict[str, str]:
    """Build a BC lookup constrained to a single cluster's cells (or all)."""
    if cells_or_none is None:
        # No partition needed — match BAM reads against ALL cells.
        return build_bam_bc_to_cell(
            list(ldata.gene.obs_names), strip_regex=strip_regex
        )
    return build_bam_bc_to_cell(cells_or_none, strip_regex=strip_regex)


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
            # Bin: spread the read's alignment blocks across display bins.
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

    Each aligned block (CIGAR ops M/=/X — get_blocks() returns these)
    contributes 1 unit to every bin it covers. This is the trackplot
    convention; intronic gaps are NOT counted toward coverage.
    """
    n_bins = len(counts)
    blocks = read.get_blocks()
    for b_start, b_end in blocks:
        d0 = mapper.to_display(b_start)
        d1 = mapper.to_display(b_end)
        # b_start can map past b_end in display if both are clamped to
        # the same boundary; protect.
        if d1 < d0:
            d0, d1 = d1, d0
        # Find affected bins.
        lo = int(np.searchsorted(bin_edges_disp, d0, side="right") - 1)
        hi = int(np.searchsorted(bin_edges_disp, d1, side="left"))
        lo = max(lo, 0)
        hi = min(hi, n_bins - 1)
        if hi < lo:
            continue
        counts[lo : hi + 1] += 1.0
