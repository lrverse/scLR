"""Per-gene alt-"tss" / alt-"tes" visualization.

:func:`tss_arch` renders, for one gene, vertical bars at each "tss" (or
"tes") peak's genomic position; bar height ∝ total read support; and
optionally stacks the bar by per-cluster usage when ``groupby`` is
given. The x-axis is intron-compressed via
:class:`~ggtracks.GenomicMapper` so a transcript-axis ``pl.tracks``
panel can share it directly.

For the multi-track IGV-style view (sashimi + coverage + tracks +
tss peaks + ...), call :func:`sclr.pl.browser` with
``panels=("tss_peaks", "tracks", ...)`` instead. ``tss_arch`` is the
focused single-Axes companion that shows one end-modality with
per-cluster decomposition — easier to read for one gene than a
multi-panel browser.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

import ggplot2_py as gg
from grid_py import Unit

from ggtracks import GenomicMapper
from sclr.pl._coords import mapper_from_gene
from lrdata import LongData
from sclr._resolvers import gene_modality
from ggtracks import scale_x_genomic, track_palettes, theme_tracks, PUB_BASE_SIZE
from ggtracks import finalize_gg, natural_height
from sclr.pl._utils import (
    ordered_categories,
    require_catalog,
)


__all__ = ["tss_arch"]


def tss_arch(
    ldata: LongData,
    gene: str,
    *,
    modality: Literal["tss", "tes"] = "tss",
    groupby: Optional[str] = None,
    mapper: Optional[GenomicMapper] = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    collapse_introns: bool = True,
    palette: str = "ggtracks",
    color: Optional[str] = None,
    normalize: Literal["counts", "proportion"] = "counts",
    annotate_n: bool = True,
    base_size: float = PUB_BASE_SIZE,
    save: Union[str, Path, None] = None,
):
    """Per-gene alt-TSS / alt-TES usage track (Biobabel grammar).

    Each peak is a stick (``geom_segment`` 0→usage) topped by a dot at its
    genomic position over ``scale_x_genomic``; height is the read count or
    (``normalize="proportion"``) the per-peak fraction. With ``groupby``
    each peak's per-group usage is coloured by group. Returns a ``ggplot``.

    Parameters
    ----------
    ldata
        Container with the chosen modality and a catalog.
    gene
        Gene to draw, as a ``gene_id``.
    modality
        ``"tss"`` for 5′ starts or ``"tes"`` for 3′ ends; anything else
        raises.
    groupby
        ``obs`` column colouring each peak's usage by group. ``None``
        pools all cells into a single series.
    mapper
        Pre-built :class:`GenomicMapper` to share an x-axis with other
        panels. ``None`` derives one from the gene span.
    intron_mode, intron_scale, target_gap_width, collapse_introns
        Intron-compression controls, so the peaks are not squeezed into
        a corner by long introns.
    palette
        ggtracks palette for the groups.
    color
        Single colour, used when ``groupby`` is ``None``.
    normalize
        ``"counts"`` plots read counts; ``"proportion"`` plots each
        peak's share of the gene's total, which is what makes two genes
        of different depth comparable. Anything else raises.
    annotate_n
        Print the read count behind each series.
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
    if modality not in ("tss", "tes"):
        raise ValueError(f"pl.tss_arch: modality={modality!r}; expected 'tss' or 'tes'.")
    if normalize not in ("counts", "proportion"):
        raise ValueError(f"pl.tss_arch: normalize={normalize!r}; expected 'counts' or 'proportion'.")
    require_catalog(ldata, "tss_arch")
    cat = ldata.catalog
    if gene not in cat.genes.index:
        raise ValueError(f"pl.tss_arch: gene={gene!r} not in catalog.genes.")
    if modality not in ldata.mod:
        raise ValueError(f"pl.tss_arch: ldata.mod[{modality!r}] not present.")
    if groupby is not None and groupby not in gene_modality(ldata).obs.columns:
        raise ValueError(f"pl.tss_arch: groupby={groupby!r} not in ldata.mod['gene'].obs.columns.")
    mod = ldata.mod[modality]
    pos_col = "tss_position" if modality == "tss" else "tes_position"
    if pos_col not in mod.var.columns:
        raise ValueError(f"pl.tss_arch: mod[{modality!r}].var has no {pos_col!r} column.")
    sub = mod.var[mod.var["gene_id"].astype(str) == str(gene)]
    if sub.empty:
        raise ValueError(f"pl.tss_arch: no {modality.upper()} peaks for gene {gene!r}.")
    if mapper is None:
        mapper = mapper_from_gene(
            cat, gene, intron_mode=intron_mode, intron_scale=intron_scale,
            target_gap_width=target_gap_width, collapse_introns=collapse_introns,
        )

    site_names = list(sub.index.astype(str))
    var_idx = {n: i for i, n in enumerate(mod.var_names.astype(str))}
    col_idx = [var_idx[n] for n in site_names if n in var_idx]
    X = mod.X
    counts = (np.asarray(X[:, col_idx].toarray(), float)
              if sp.issparse(X) else np.asarray(X[:, col_idx], float))
    positions = sub[pos_col].astype(int).to_numpy()

    rows = []
    if groupby is None:
        tot = counts.sum(axis=0)
        if normalize == "proportion":
            s = tot.sum()
            tot = tot / s if s > 0 else tot
        for j, pp in enumerate(positions):
            rows.append({"pos": int(pp), "y0": 0.0, "height": float(tot[j]), "group": modality})
    else:
        groups = gene_modality(ldata).obs[groupby].astype(str).to_numpy()
        labels = [str(g) for g in ordered_categories(gene_modality(ldata).obs[groupby])]
        per = np.zeros((len(labels), counts.shape[1]))
        for i, g in enumerate(labels):
            m = (groups == g)
            if m.any():
                per[i] = counts[m].sum(axis=0)
        if normalize == "proportion":
            cs = per.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                per = np.where(cs > 0, per / cs, 0.0)
        for i, g in enumerate(labels):
            for j, pp in enumerate(positions):
                if per[i, j] <= 0:
                    continue
                rows.append({"pos": int(pp), "y0": 0.0, "height": float(per[i, j]), "group": g})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"pl.tss_arch: no {modality.upper()} usage to plot for {gene!r}.")

    label = "TSS" if modality == "tss" else "TES"
    ylab = "usage proportion" if normalize == "proportion" else "read count"
    p = gg.ggplot(df)
    if groupby is None:
        col = color or ("seagreen" if modality == "tss" else "indianred")
        p = (
            p
            + gg.geom_segment(gg.aes(x="pos", xend="pos", y="y0", yend="height"),
                              colour=col, linewidth=0.9)
            + gg.geom_point(gg.aes(x="pos", y="height"), colour=col, size=1.6)
        )
    else:
        levels = list(dict.fromkeys(df["group"]))
        p = (
            p
            + gg.geom_segment(gg.aes(x="pos", xend="pos", y="y0", yend="height", colour="group"),
                              linewidth=0.7, alpha=0.85)
            + gg.geom_point(gg.aes(x="pos", y="height", colour="group"), size=1.3)
            + gg.scale_colour_manual(
                values=dict(zip(levels, track_palettes(palette, n=len(levels)))), name=groupby)
        )
    p = (
        p
        + scale_x_genomic(mapper)
        + gg.labs(title=f"{gene} — alt-{label} usage", x="Genomic position", y=ylab)
        + theme_tracks(base_size)
    )
    # A group colour legend can have one entry per cell type; on a short
    # wide track a right-side legend overflows the panel, so move it below
    # in columns and grow the canvas to hold the legend rows.
    extra_h = 0.0
    if groupby is not None:
        n_grp = int(df["group"].nunique())
        ncol = min(4, max(1, n_grp))
        nrow = int(np.ceil(n_grp / ncol))
        # Compact bottom legend (small keys + text) so the panel keeps most of
        # the figure; a group colour legend can have one entry per cell type.
        p = (
            p
            + gg.theme(
                legend_position="bottom",
                legend_key_size=Unit(0.5, "lines"),
                legend_text=gg.element_text(size=gg.rel(0.8)),
                legend_title=gg.element_text(size=gg.rel(0.85)),
            )
            + gg.guides(colour=gg.guide_legend(ncol=ncol, override_aes={"size": 1.5}))
        )
        extra_h = 0.16 * nrow + 0.2
    return finalize_gg(p, save=save, height=natural_height(p) + 1.5 + extra_h)


def _fmt_count(v: float, normalize: str) -> str:
    if normalize == "proportion":
        return f"{v:.2f}"
    if v >= 1000:
        return f"{v / 1000:.1f}k"
    return f"{int(round(v))}"
