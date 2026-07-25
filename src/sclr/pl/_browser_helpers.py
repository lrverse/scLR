"""Private helpers shared by :func:`sclr.pl.tracks` (side bar + n_reads
extensions) and :func:`sclr.pl.browser` (multi-panel IGV-style composite).

Each helper takes an :class:`Axes` + a
:class:`~ggtracks.GenomicMapper` + a data source and draws ONE
panel. None of them touch :func:`matplotlib.pyplot.show` or create
their own figure — the caller is responsible for layout.

Helpers are organised by panel family:

- **Side bar** (``_compute_side_bar_matrix``, ``_draw_side_bar``):
  per-transcript per-group abundance mini-heatmap.
- **N reads** (``_compute_n_reads_per_tx``, ``_draw_n_reads_annotation``):
  per-transcript read-count annotation on the tracks panel.
- **Sashimi arcs panel** (``_draw_arcs_panel``): combined junction
  arcs on a single axes (browser-friendly; not per-group multi-panel).
- **Coverage panel** (``_draw_coverage_panel``): per-cluster BAM
  coverage overlaid on a single axes.
- **Site peaks** (``draw_site_peaks_panel``): per-site lollipops for
  APA / TSS / TES modalities (all share the same per-site contract).
- **Editing / m6A dots** (``_draw_site_dots_panel``): per-site dots
  coloured by mean ratio; used for both ``editing`` and ``m6a``
  modalities (they share the same per-site contract).
- **BED track** (``_draw_bed_panel``): generic BED interval renderer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from ggtracks import GenomicMapper
from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._utils import ordered_categories


# ---------------------------------------------------------------------------
# Side bar (per-transcript per-group abundance)
# ---------------------------------------------------------------------------


_SideBarKind = Literal["proportion", "counts", "logcounts"]


def compute_side_bar_matrix(
    ldata: LongData,
    *,
    tx_ids: Sequence[str],
    kind: _SideBarKind,
    groupby: str,
    layer: Optional[str],
) -> pd.DataFrame:
    """Per-group × per-transcript abundance.

    Reuses :func:`sclr.tl.celltype_isoform_matrix` for the aggregation.

    Returns a DataFrame indexed by group label with one column per
    requested ``tx_id`` (preserving order). Missing transcripts (not in
    ``mod['transcript']``) are filled with 0 / NaN.
    """
    if "transcript" not in ldata.mod:
        raise ValueError(
            "_compute_side_bar_matrix: ldata has no transcript modality."
        )
    if groupby not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"_compute_side_bar_matrix: groupby={groupby!r} not in "
            f"ldata.mod['gene'].obs.columns."
        )

    from sclr.tl.region import celltype_isoform_matrix

    if kind == "proportion":
        df = celltype_isoform_matrix(
            ldata, celltype_key=groupby, agg="mean_psi",
            layer=layer, write=False,
        )
    elif kind in ("counts", "logcounts"):
        df = celltype_isoform_matrix(
            ldata, celltype_key=groupby, agg="sum",
            layer=layer, write=False,
        )
        if kind == "logcounts":
            df = np.log1p(df)
    else:
        raise ValueError(
            f"_compute_side_bar_matrix: kind={kind!r}; expected one of "
            "'proportion', 'counts', 'logcounts'."
        )

    # Subset to requested tx_ids in given order; missing → NaN.
    present = [t for t in tx_ids if t in df.columns]
    out = df.reindex(columns=list(tx_ids))
    # Preserve group order from ldata.mod['gene'].obs[groupby] categorical
    # ordering if available (else lexicographic by default).
    group_order = [
        str(g) for g in ordered_categories(gene_modality(ldata).obs[groupby])
        if str(g) in out.index.astype(str).tolist()
    ]
    if group_order:
        out = out.reindex(index=group_order)
    return out


def draw_side_bar(
    ax: Axes,
    *,
    matrix: pd.DataFrame,
    tx_ids: Sequence[str],
    kind: _SideBarKind,
    cmap: str = "viridis",
    annotate: bool = False,
) -> None:
    """Render the side-bar mini-heatmap.

    Layout: rows = transcripts (aligned with main tracks y-axis),
    columns = groups. ``matrix`` is (groups × transcripts); we transpose
    to (transcripts × groups) for display.
    """
    # transpose so transcripts are rows
    M = matrix.reindex(columns=list(tx_ids)).T.to_numpy(dtype=float)
    finite = M[np.isfinite(M)]
    if finite.size == 0:
        vmin, vmax = 0.0, 1.0
    elif kind == "proportion":
        vmin, vmax = 0.0, 1.0
    else:
        vmin = 0.0
        vmax = float(finite.max()) if finite.max() > 0 else 1.0

    im = ax.imshow(
        M, cmap=cmap, vmin=vmin, vmax=vmax,
        interpolation="nearest", aspect="auto",
    )

    group_labels = [str(g) for g in matrix.index]
    ax.set_xticks(range(len(group_labels)))
    ax.set_xticklabels(group_labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(tx_ids)))
    ax.set_yticklabels([])  # transcript labels live on the main tracks axes
    # Light grid between cells
    ax.set_xticks(np.arange(-0.5, len(group_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tx_ids), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    if annotate:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                val = M[i, j]
                if not np.isfinite(val):
                    continue
                bg = im.cmap(im.norm(val))
                lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
                color = "white" if lum < 0.5 else "black"
                if kind == "proportion":
                    txt = f"{val:.2f}"
                else:
                    txt = f"{int(round(val))}" if val < 10000 else f"{val:.1e}"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=6, color=color)

    # Tiny colorbar attached to ax_side itself (right side, narrow)
    cbar = ax.figure.colorbar(
        im, ax=ax, fraction=0.10, pad=0.04, shrink=0.6,
    )
    label = {
        "proportion": "mean proportion",
        "counts": "Σ reads",
        "logcounts": "log1p(Σ reads)",
    }[kind]
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label(label, fontsize=7)


# ---------------------------------------------------------------------------
# N reads annotation (text on the right edge of the tracks axes)
# ---------------------------------------------------------------------------


def compute_n_reads_per_tx(
    ldata: LongData,
    *,
    tx_ids: Sequence[str],
    layer: Optional[str],
) -> pd.Series:
    """Sum per-transcript reads across all cells (or use a specified layer)."""
    if "transcript" not in ldata.mod:
        raise ValueError(
            "_compute_n_reads_per_tx: ldata has no transcript modality."
        )
    tx_ad = ldata.mod['transcript']
    if layer is None:
        X = tx_ad.X
    else:
        if layer not in tx_ad.layers:
            raise ValueError(
                f"_compute_n_reads_per_tx: layer {layer!r} not found in "
                f"mod['transcript'].layers (have: {list(tx_ad.layers)!r})."
            )
        X = tx_ad.layers[layer]
    if sp.issparse(X):
        totals = np.asarray(X.sum(axis=0)).ravel()
    else:
        totals = np.asarray(X).sum(axis=0)
    s = pd.Series(totals, index=tx_ad.var_names, dtype=float)
    return s.reindex(list(tx_ids))


def draw_n_reads_annotation(
    ax: Axes,
    *,
    n_reads: pd.Series,
    tx_ids: Sequence[str],
    fmt: str = "{:,d}",
    color: str = "dimgray",
    fontsize: float = 7.5,
) -> None:
    """Place a right-aligned read-count label past the right edge of each
    transcript row."""
    # We use axes-fraction transform so the text always sits just past
    # the right edge regardless of zoom. va='center' to align with row.
    from matplotlib.transforms import blended_transform_factory

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for i, tid in enumerate(tx_ids):
        n = n_reads.get(tid, np.nan)
        if not np.isfinite(n):
            continue
        try:
            txt = fmt.format(int(round(n)))
        except (ValueError, TypeError):
            txt = str(n)
        ax.text(
            1.005, i, txt, transform=trans,
            ha="left", va="center", fontsize=fontsize, color=color,
            clip_on=False,
        )


# ---------------------------------------------------------------------------
# Sashimi arcs (combined, single-axes panel)
# ---------------------------------------------------------------------------


def draw_arcs_panel(
    ax: Axes,
    *,
    ldata: LongData,
    gene: str,
    mapper: GenomicMapper,
    min_junction_reads: int = 5,
    color: str = "steelblue",
    arc_alpha: float = 0.85,
    annotate_counts: bool = True,
    max_count_labels: int = 18,
) -> None:
    """Combined junction arcs on one axes (no per-group split).

    Use :func:`sclr.pl.sashimi` directly when you need per-group panels.
    """
    from sclr.pl.junction import (
        _annotate_arc_count, _draw_arc, _junctions_for_gene,
        _scaled_arc_height,
    )

    if "junction" not in ldata.mod:


        raise ValueError("pl.browser[sashimi]" + f" requires modality {'junction'!r}.")
    jc_ad = ldata.mod['junction']
    jct_gene = _junctions_for_gene(ldata, gene)
    if len(jct_gene) == 0:
        ax.text(0.5, 0.5, "(no junctions for this gene)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_axis_off()
        return

    # Total per-junction read count across all cells.
    jc_var_names = jc_ad.var_names.astype(str)
    name_to_col = {n: i for i, n in enumerate(jc_var_names)}
    X = jc_ad.X
    if sp.issparse(X):
        totals = np.asarray(X.sum(axis=0)).ravel()
    else:
        totals = np.asarray(X).sum(axis=0)
    junction_counts: dict[str, float] = {}
    for jid in jct_gene.index.astype(str):
        col = name_to_col.get(jid)
        if col is None:
            continue
        junction_counts[jid] = float(totals[col])

    # Filter by min read support.
    junction_counts = {
        jid: c for jid, c in junction_counts.items() if c >= min_junction_reads
    }
    if not junction_counts:
        ax.text(0.5, 0.5, "(no junctions pass min_junction_reads)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_axis_off()
        return

    # Build display coords + spans for height scaling.
    j_records: list[tuple[str, float, float, float, float]] = []
    for jid, count in junction_counts.items():
        row = jct_gene.loc[jid]
        # Catalog junctions are 1-based intronic inclusive;
        # arcs anchor at the upstream-exon end (= intron_start - 1)
        # and downstream-exon start (= intron_end + 1) in genomic coords.
        s_gen = int(row["start"]) - 1   # last base of upstream exon
        e_gen = int(row["end"]) + 1     # first base of downstream exon
        s_disp = mapper.to_display(float(s_gen))
        e_disp = mapper.to_display(float(e_gen))
        if s_disp > e_disp:
            s_disp, e_disp = e_disp, s_disp
        j_records.append((jid, s_disp, e_disp, float(count), e_gen - s_gen))

    max_count = max(c for _, _, _, c, _ in j_records)
    max_span_disp = max(abs(e - s) for _, s, e, _, _ in j_records)
    if max_span_disp <= 0:
        max_span_disp = 1.0
    min_lw, max_lw = 0.5, 4.5

    # Draw arcs (smallest first → biggest on top).
    j_records.sort(key=lambda r: r[3])
    for jid, s_disp, e_disp, count, _ in j_records:
        rel = (count / max_count) if max_count > 0 else 0.0
        h = _scaled_arc_height(s_disp, e_disp, max_span=max_span_disp, support=rel)
        lw = min_lw + (max_lw - min_lw) * rel
        _draw_arc(
            ax, s_disp, e_disp, h,
            color=color, linewidth=lw, alpha=arc_alpha, outline=True,
        )

    if annotate_counts and len(j_records) <= max_count_labels:
        # Annotate only the strongest fraction so labels don't clutter.
        for jid, s_disp, e_disp, count, _ in j_records:
            if count < 0.1 * max_count:
                continue
            rel = (count / max_count) if max_count > 0 else 0.0
            h = _scaled_arc_height(
                s_disp, e_disp, max_span=max_span_disp, support=rel,
            )
            _annotate_arc_count(
                ax, s_disp, e_disp, h, count,
                color=color, fontsize=6.5,
            )

    ax.set_ylim(0, 1.1)
    ax.set_xlim(mapper.display_extent)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks([])
    ax.set_ylabel("junction arcs", fontsize=7, rotation=0,
                  ha="right", va="center")


# ---------------------------------------------------------------------------
# Coverage panel (per-cluster BAM coverage overlaid on one axes)
# ---------------------------------------------------------------------------


def draw_coverage_panel(
    ax: Axes,
    *,
    ldata: LongData,
    gene: str,
    mapper: GenomicMapper,
    sample_col: str = "sample_name",
    groupby: Optional[str] = None,
    n_bins: int = 400,
    normalize: Optional[Literal["cpm", "max"]] = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    palette: Optional[dict[str, str]] = None,
    alpha: float = 0.45,
) -> None:
    """Overlay per-cluster BAM coverage densities on one axes.

    Resolves BAM paths from ``ldata.bams`` via ``obs[sample_col]`` and
    delegates to :func:`sclr.pl.coverage`'s computation helper so the
    density math is identical, but renders all curves on a single
    axes (rather than the per-cluster panel stack ``pl.coverage`` makes).
    """
    from sclr.bam import resolve_bam_slices
    from sclr.bam import build_bam_bc_to_cell_from_obs
    from sclr.pl.coverage import _compute_coverage_single_bam

    cat = ldata.catalog
    gene_row = cat.genes.loc[gene]
    chrom_user = str(gene_row["chrom"])
    g_start = int(gene_row["start"])
    g_end = int(gene_row["end"])

    slices = resolve_bam_slices(ldata, sample_col=sample_col)
    if not slices:
        raise ValueError(
            "_draw_coverage_panel: ldata.bams resolved to zero BAM slices."
        )

    # Partition cells into labelled clusters. Without groupby a single
    # "all" cluster collects every cell in ldata.mod['gene'].
    gene_obs = gene_modality(ldata).obs
    if groupby is None:
        cells_per_label: dict[str, list[str]] = {
            "all": list(gene_obs.index)
        }
    else:
        if groupby not in gene_obs.columns:
            raise ValueError(
                f"_draw_coverage_panel: groupby={groupby!r} not in "
                "ldata.mod['gene'].obs.columns."
            )
        groups = gene_obs[groupby].astype(str)
        cells_per_label = {}
        for cell, lab in zip(gene_obs.index, groups):
            cells_per_label.setdefault(lab, []).append(cell)

    bin_edges_disp = np.linspace(
        mapper.display_extent[0], mapper.display_extent[1], n_bins + 1,
    )
    bin_centers_disp = 0.5 * (bin_edges_disp[:-1] + bin_edges_disp[1:])

    densities: dict[str, np.ndarray] = {}
    for label, cells_for_label in cells_per_label.items():
        cell_set = set(cells_for_label)
        density_acc = np.zeros(n_bins, dtype=np.float64)
        for slc in slices:
            slice_cells = [c for c in slc.cells if c in cell_set]
            if not slice_cells:
                continue
            bc_lookup = build_bam_bc_to_cell_from_obs(
                ldata.obs, cells=slice_cells,
            )
            density, _ = _compute_coverage_single_bam(
                path=Path(slc.path),
                chrom_user=chrom_user, g_start=g_start, g_end=g_end,
                mapper=mapper, bin_edges_disp=bin_edges_disp,
                bam_bc_to_cell=bc_lookup,
                cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
            )
            density_acc += density
        densities[label] = density_acc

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
            f"_draw_coverage_panel: normalize={normalize!r}; "
            "expected 'cpm', 'max', or None."
        )

    palette = palette or {}
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, arr) in enumerate(densities.items()):
        c = palette.get(label, color_cycle[i % len(color_cycle)])
        ax.fill_between(bin_centers_disp, 0, arr, color=c, alpha=alpha, label=label)
    if len(densities) > 1:
        ax.legend(
            fontsize=6.5, frameon=False, ncol=min(len(densities), 5),
            loc="upper right",
        )
    ax.set_xlim(mapper.display_extent)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ylabel = "CPM" if normalize == "cpm" else (
        "fraction of max" if normalize == "max" else "reads / bin"
    )
    ax.set_ylabel(ylabel, fontsize=7, rotation=0, ha="right", va="center")


# ---------------------------------------------------------------------------
# Generic site dot track (works for editing + m6a — same per-site contract)
# ---------------------------------------------------------------------------


def draw_site_dots_panel(
    ax: Axes,
    *,
    ldata: LongData,
    gene: str,
    mapper: GenomicMapper,
    modality: str,
    pos_col: str = "pos",
    gene_id_col: str = "gene_id",
    ratio_layer: Optional[str] = None,
    cmap: str = "magma",
    label: Optional[str] = None,
) -> None:
    """Draw per-site dots coloured by mean ratio across cells.

    Used by both ``editing`` and ``m6a`` modalities (the contract is
    identical — dense float32 ratio with NaN, per-site genomic coord
    in ``var``).
    """
    if modality not in ldata.mod:
        raise ValueError(
            f"_draw_site_dots_panel: modality {modality!r} not present."
        )
    mod = ldata.mod[modality]
    if pos_col not in mod.var.columns:
        raise ValueError(
            f"_draw_site_dots_panel: modality {modality!r} var has no "
            f"{pos_col!r} column."
        )

    cat = ldata.catalog
    gene_row = cat.genes.loc[gene]
    gene_chrom = str(gene_row["chrom"])
    g_start = int(gene_row["start"])
    g_end = int(gene_row["end"])

    var = mod.var
    if gene_id_col in var.columns:
        in_gene = (
            (var[gene_id_col].astype(str) == gene)
            | (
                # locus-fallback: by chrom+position when gene_id is empty
                (var.get("chrom", pd.Series("", index=var.index)).astype(str) == gene_chrom)
                & (var.get(pos_col).astype(int).between(g_start, g_end))
            )
        )
    else:
        chrom_col = var.get("chrom", pd.Series("", index=var.index)).astype(str)
        in_gene = (chrom_col == gene_chrom) & var[pos_col].astype(int).between(g_start, g_end)

    sub = var[in_gene]
    if sub.empty:
        ax.text(0.5, 0.5, f"(no {modality} sites in gene)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_yticks([])
        ax.set_xlim(mapper.display_extent)
        return

    # Mean ratio per site across cells where ratio is observable.
    if ratio_layer is None:
        X = mod.X
    else:
        if ratio_layer not in mod.layers:
            raise ValueError(
                f"_draw_site_dots_panel: ratio_layer {ratio_layer!r} not "
                f"in mod[{modality!r}].layers (have: {list(mod.layers)!r})."
            )
        X = mod.layers[ratio_layer]
    if sp.issparse(X):
        Xd = np.asarray(X.toarray(), dtype=float)
    else:
        Xd = np.asarray(X, dtype=float)
    site_idx = {n: i for i, n in enumerate(mod.var_names.astype(str))}
    ratios = []
    disp_positions = []
    for site_name, row in sub.iterrows():
        col = site_idx.get(str(site_name))
        if col is None:
            continue
        col_vals = Xd[:, col]
        finite = col_vals[np.isfinite(col_vals)]
        if finite.size == 0:
            continue
        ratios.append(float(finite.mean()))
        disp_positions.append(mapper.to_display(float(row[pos_col])))
    if not disp_positions:
        ax.text(0.5, 0.5, f"(no {modality} sites with coverage)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_yticks([])
        ax.set_xlim(mapper.display_extent)
        return

    cm = plt.get_cmap(cmap)
    ax.scatter(
        disp_positions, [0.5] * len(disp_positions),
        c=ratios, cmap=cm, vmin=0.0, vmax=1.0,
        s=36, edgecolors="black", linewidths=0.4, zorder=3,
    )
    # Tiny inline colorbar to the right.
    sm = plt.cm.ScalarMappable(cmap=cm,
                                norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.04, pad=0.01)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label(label or "mean ratio", fontsize=7)

    ax.set_xlim(mapper.display_extent)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel(label or modality, fontsize=7, rotation=0,
                  ha="right", va="center")


# ---------------------------------------------------------------------------
# Site-peak lollipops (APA / TSS / TES — same per-site contract)
# ---------------------------------------------------------------------------


def draw_site_peaks_panel(
    ax: Axes,
    *,
    ldata: LongData,
    gene: str,
    mapper: GenomicMapper,
    modality: str,
    position_col: str,
    gene_id_col: str = "gene_id",
    color: str = "darkorange",
    label: Optional[str] = None,
) -> None:
    """Draw per-site lollipops (vertical line + dot) with height ∝ total
    read count across cells. Used by the ``apa_peaks`` / ``tss_peaks`` /
    ``tes_peaks`` panels of :func:`sclr.pl.browser` — same data shape
    across the three modalities, only the position column changes.
    """
    if modality not in ldata.mod:
        raise ValueError(
            f"_draw_site_peaks_panel: modality {modality!r} not present."
        )
    mod = ldata.mod[modality]
    var = mod.var
    if position_col not in var.columns:
        raise ValueError(
            f"_draw_site_peaks_panel: modality {modality!r} var has no "
            f"{position_col!r} column."
        )

    if gene_id_col in var.columns:
        sub = var[var[gene_id_col].astype(str) == gene]
    else:
        sub = var.iloc[[]]
    label_text = label or modality.upper()
    if sub.empty:
        ax.text(0.5, 0.5, f"(no {label_text} sites in gene)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_yticks([])
        ax.set_xlim(mapper.display_extent)
        return

    X = mod.X
    if sp.issparse(X):
        totals = np.asarray(X.sum(axis=0)).ravel()
    else:
        totals = np.asarray(X).sum(axis=0)
    site_idx = {n: i for i, n in enumerate(mod.var_names.astype(str))}

    heights = []
    disp_positions = []
    for site_name, row in sub.iterrows():
        col = site_idx.get(str(site_name))
        if col is None:
            continue
        heights.append(float(totals[col]))
        disp_positions.append(mapper.to_display(float(row[position_col])))
    if not disp_positions:
        ax.text(0.5, 0.5, f"(no {label_text} sites with read support)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_yticks([])
        ax.set_xlim(mapper.display_extent)
        return

    max_h = max(heights) if heights else 1.0
    rel = [h / max_h if max_h > 0 else 0.0 for h in heights]
    # Lollipops
    for x, r in zip(disp_positions, rel):
        ax.plot([x, x], [0, r], color=color, linewidth=1.2, zorder=2)
    ax.scatter(
        disp_positions, rel, s=28, color=color,
        edgecolors="black", linewidths=0.4, zorder=3,
    )
    ax.set_xlim(mapper.display_extent)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel(label_text, fontsize=7, rotation=0, ha="right", va="center")


# ---------------------------------------------------------------------------
# BED track (generic intervals)
# ---------------------------------------------------------------------------


def draw_bed_panel(
    ax: Axes,
    *,
    bed_path: "str | Path",
    gene: str,
    ldata: LongData,
    mapper: GenomicMapper,
    color: str = "purple",
    label: str = "BED",
) -> None:
    """Draw intervals from a BED file that overlap the gene region as
    rectangles on the panel.

    Supports BED3 / BED4 / BED6+ (only chrom / start / end / optional name
    are used). Strand is ignored. Coordinates are 0-based half-open (BED).
    """
    p = Path(bed_path)
    if not p.exists():
        raise ValueError(f"_draw_bed_panel: BED file not found: {p}")
    cat = ldata.catalog
    gene_row = cat.genes.loc[gene]
    chrom = str(gene_row["chrom"])
    g_start = int(gene_row["start"])  # 1-based inclusive
    g_end = int(gene_row["end"])

    rows: list[tuple[int, int, str]] = []
    with p.open() as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            c = parts[0]
            if c != chrom:
                continue
            try:
                s = int(parts[1]) + 1  # BED 0-based start → 1-based inclusive
                e = int(parts[2])      # BED end is 0-based exclusive == 1-based inclusive end
            except ValueError:
                continue
            # Overlap with gene region
            if e < g_start or s > g_end:
                continue
            name = parts[3] if len(parts) >= 4 else ""
            rows.append((s, e, name))

    if not rows:
        ax.text(0.5, 0.5, f"(no {label} intervals in gene)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="gray")
        ax.set_yticks([])
        ax.set_xlim(mapper.display_extent)
        return

    for s, e, name in rows:
        ds = mapper.to_display(float(s))
        de = mapper.to_display(float(e + 1))
        ax.add_patch(Rectangle(
            (ds, 0.25), de - ds, 0.5,
            facecolor=color, edgecolor="black",
            linewidth=0.3, alpha=0.85,
        ))
    ax.set_xlim(mapper.display_extent)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel(label, fontsize=7, rotation=0, ha="right", va="center")
