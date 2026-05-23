"""Per-gene alt-TSS / alt-TES visualization.

:func:`tss_arch` renders, for one gene, vertical bars at each TSS (or
TES) peak's genomic position; bar height ∝ total read support; and
optionally stacks the bar by per-cluster usage when ``groupby`` is
given. The x-axis is intron-compressed via
:class:`~sclr.core.coords.GenomicMapper` so a transcript-axis ``pl.tracks``
panel can share it directly.

For the multi-track IGV-style view (sashimi + coverage + tracks +
tss peaks + ...), call :func:`sclr.pl.browser` with
``panels=("tss_peaks", "tracks", ...)`` instead. ``tss_arch`` is the
focused single-Axes companion that shows one end-modality with
per-cluster decomposition — easier to read for one gene than a
multi-panel browser.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes

from sclr._constants import TES, TSS
from sclr._exceptions import ValidationError
from sclr.core.coords import GenomicMapper
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    ordered_categories,
    require_catalog,
)


__all__ = ["tss_arch"]


def tss_arch(
    ldata: LongData,
    gene: str,
    *,
    modality: Literal["tss", "tes"] = TSS,
    groupby: Optional[str] = None,
    mapper: Optional[GenomicMapper] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    palette: PaletteSpec = "omicverse28",
    color: Optional[str] = None,
    normalize: Literal["counts", "proportion"] = "counts",
    annotate_n: bool = True,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Per-gene alt-TSS / alt-TES bar plot at genomic positions.

    Parameters
    ----------
    ldata
        :class:`LongData` with a catalog and a ``mod[modality]``
        (built via :func:`sclr.bam.recover_tss_tes_from_bam`).
    gene
        Gene ID; must be in ``ldata.catalog.genes.index``.
    modality
        ``"tss"`` (default) or ``"tes"``.
    groupby
        Optional ``ldata.gene.obs`` column. When given, each bar
        stacks per-group contributions coloured by ``palette``. When
        ``None``, a single bar per peak coloured by ``color`` (or the
        first palette colour).
    mapper
        Shared :class:`GenomicMapper`. ``None`` (default) builds one
        from the gene's exon union via
        ``catalog.coords.from_gene(gene)``.
    intron_scale, collapse_introns
        Forwarded to ``catalog.coords.from_gene`` when ``mapper`` is
        not supplied.
    palette
        Palette spec for the per-group stack colours.
    color
        Fallback single colour when ``groupby`` is ``None``. Defaults
        to the first palette colour (or ``"seagreen"`` for TSS /
        ``"indianred"`` for TES).
    normalize
        ``"counts"`` (default) — bar heights are absolute read counts.
        ``"proportion"`` — each bar is normalised so per-gene siblings
        sum to 1 across all peaks for this gene (uses
        ``layers['proportion']`` when present, else computes on the fly).
    annotate_n
        Write the total read count above each bar.
    ax
        Existing axes; None creates a new figure.
    show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    CatalogError
        ``ldata`` has no catalog.
    ValidationError
        ``modality`` not in ``{"tss", "tes"}``, ``gene`` not in
        catalog, modality absent from ``ldata.mod``, ``groupby``
        not in ``ldata.gene.obs``, ``normalize`` not recognised.
    """
    if modality not in (TSS, TES):
        raise ValidationError(
            f"pl.tss_arch: modality={modality!r}; expected {TSS!r} or {TES!r}."
        )
    if normalize not in ("counts", "proportion"):
        raise ValidationError(
            f"pl.tss_arch: normalize={normalize!r}; "
            "expected 'counts' or 'proportion'."
        )
    require_catalog(ldata, "tss_arch")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValidationError(
            f"pl.tss_arch: gene={gene!r} not in catalog.genes."
        )
    if modality not in ldata.mod:
        raise ValidationError(
            f"pl.tss_arch: ldata.mod[{modality!r}] not present. Build it "
            f"via lr.bam.recover_tss_tes_from_bam(ldata, bam_paths, "
            f"end='{'5p' if modality == TSS else '3p'}')."
        )
    if groupby is not None and groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"pl.tss_arch: groupby={groupby!r} not in ldata.gene.obs.columns."
        )

    mod = ldata.mod[modality]
    pos_col = "tss_position" if modality == TSS else "tes_position"
    if pos_col not in mod.var.columns:
        raise ValidationError(
            f"pl.tss_arch: mod[{modality!r}].var has no {pos_col!r} column."
        )

    sub = mod.var[mod.var["gene_id"].astype(str) == str(gene)]
    if sub.empty:
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 2.0))
        ax.text(
            0.5, 0.5, f"(no {modality.upper()} peaks for {gene})",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=9, color="gray",
        )
        ax.set_axis_off()
        return _finalize_ax(ax, show=show, save=save)

    # Build mapper if missing.
    if mapper is None:
        mapper = cat.coords.from_gene(
            gene, intron_scale=intron_scale, collapse_introns=collapse_introns,
        )

    # Pull counts for these peaks.
    site_names = list(sub.index.astype(str))
    var_idx = {n: i for i, n in enumerate(mod.var_names.astype(str))}
    col_idx = [var_idx[n] for n in site_names if n in var_idx]
    X = mod.X
    if sp.issparse(X):
        counts_dense = np.asarray(X[:, col_idx].toarray(), dtype=np.float64)
    else:
        counts_dense = np.asarray(X[:, col_idx], dtype=np.float64)

    # Display x-positions per peak.
    positions = sub[pos_col].astype(int).to_numpy()
    disp_x = np.asarray([mapper.to_display(float(p)) for p in positions])

    if ax is None:
        _, ax = plt.subplots(figsize=(max(5.0, 0.4 * len(positions) + 3), 3.5))

    # Auto-width: a fraction of the smallest gap between adjacent peaks
    # (or 0.5% of the display span if there's only one peak).
    if len(disp_x) > 1:
        gaps = np.diff(np.sort(disp_x))
        gaps = gaps[gaps > 0]
        bar_width = float(min(gaps) * 0.35) if gaps.size else 0.5
    else:
        x0, x1 = mapper.display_extent
        bar_width = (x1 - x0) * 0.005

    # ------------------------------------------------------------------
    # Grouped (stacked) vs single-color bars
    # ------------------------------------------------------------------
    if groupby is None:
        peak_totals = counts_dense.sum(axis=0)
        if normalize == "proportion":
            tot = peak_totals.sum()
            peak_totals = peak_totals / tot if tot > 0 else peak_totals
        default_color = "seagreen" if modality == TSS else "indianred"
        bar_color = color or default_color
        ax.bar(
            disp_x, peak_totals,
            width=bar_width, color=bar_color,
            edgecolor="black", linewidth=0.4,
        )
        if annotate_n:
            ymax = float(peak_totals.max()) if len(peak_totals) else 1.0
            for x, h in zip(disp_x, peak_totals):
                if h <= 0:
                    continue
                ax.text(
                    x, h + 0.03 * ymax, _fmt_count(h, normalize),
                    ha="center", va="bottom", fontsize=6.5, color="black",
                )
    else:
        groups = ldata.gene.obs[groupby].astype(str).to_numpy()
        group_labels = [str(g) for g in ordered_categories(
            ldata.gene.obs[groupby]
        )]
        # cells × peaks: split by group, sum
        per_group = np.zeros(
            (len(group_labels), counts_dense.shape[1]), dtype=np.float64,
        )
        for i, g in enumerate(group_labels):
            mask = (groups == g)
            if mask.any():
                per_group[i] = counts_dense[mask].sum(axis=0)

        if normalize == "proportion":
            col_sums = per_group.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                per_group = np.where(
                    col_sums > 0, per_group / col_sums, 0.0,
                )

        color_map = resolve_palette(group_labels, palette)
        bottoms = np.zeros(counts_dense.shape[1])
        for i, g in enumerate(group_labels):
            ax.bar(
                disp_x, per_group[i], bottom=bottoms,
                width=bar_width, color=color_map[g],
                edgecolor="white", linewidth=0.3,
                label=g,
            )
            bottoms += per_group[i]
        if annotate_n and normalize == "counts":
            ymax = float(bottoms.max()) if len(bottoms) else 1.0
            for x, h in zip(disp_x, bottoms):
                if h <= 0:
                    continue
                ax.text(
                    x, h + 0.03 * ymax, _fmt_count(h, normalize),
                    ha="center", va="bottom", fontsize=6.5, color="black",
                )
        ax.legend(
            loc="center left", bbox_to_anchor=(1.0, 0.5),
            fontsize=7, frameon=False, title=groupby,
        )

    # Axis cosmetics
    ax.set_xlim(mapper.display_extent)
    disp_ticks, gen_ticks = mapper.tick_positions(n=5)
    ax.set_xticks(disp_ticks)
    ax.set_xticklabels([f"{int(g):,}" for g in gen_ticks], fontsize=7)
    ax.set_xlabel(
        "Genomic position (intron-compressed)"
        if mapper.intron_scale < 1.0 else "Genomic position"
    )
    ax.set_ylabel(
        "Σ reads" if normalize == "counts" else "fraction within gene",
        fontsize=8,
    )
    label = "TSS" if modality == TSS else "TES"
    ax.set_title(f"{gene} — alt-{label} usage", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _finalize_ax(ax, show=show, save=save)


def _fmt_count(v: float, normalize: str) -> str:
    if normalize == "proportion":
        return f"{v:.2f}"
    if v >= 1000:
        return f"{v / 1000:.1f}k"
    return f"{int(round(v))}"
