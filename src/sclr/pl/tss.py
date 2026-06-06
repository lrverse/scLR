"""Per-gene alt-"tss" / alt-"tes" visualization.

:func:`tss_arch` renders, for one gene, vertical bars at each "tss" (or
"tes") peak's genomic position; bar height ∝ total read support; and
optionally stacks the bar by per-cluster usage when ``groupby`` is
given. The x-axis is intron-compressed via
:class:`~lrdata._core.coords.GenomicMapper` so a transcript-axis ``pl.tracks``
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

import ggplot2_py as gg

from lrdata._core.coords import GenomicMapper
from lrdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._grammar import scale_x_genomic, track_palettes
from sclr.pl._grammar._render import finalize_gg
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
    modality: Literal["tss", "tes"] = "tss",
    groupby: Optional[str] = None,
    mapper: Optional[GenomicMapper] = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    collapse_introns: bool = True,
    palette: str = "stallion",
    color: Optional[str] = None,
    normalize: Literal["counts", "proportion"] = "counts",
    annotate_n: bool = True,
    show: bool = True,
    save: Union[str, Path, None] = None,
):
    """Per-gene alt-TSS / alt-TES usage track (Biobabel grammar).

    Each peak is a stick (``geom_segment`` 0→usage) topped by a dot at its
    genomic position over ``scale_x_genomic``; height is the read count or
    (``normalize="proportion"``) the per-peak fraction. With ``groupby``
    each peak's per-group usage is coloured by group. Returns a ``ggplot``.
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
    if groupby is not None and groupby not in ldata.mod["gene"].obs.columns:
        raise ValueError(f"pl.tss_arch: groupby={groupby!r} not in ldata.mod['gene'].obs.columns.")
    mod = ldata.mod[modality]
    pos_col = "tss_position" if modality == "tss" else "tes_position"
    if pos_col not in mod.var.columns:
        raise ValueError(f"pl.tss_arch: mod[{modality!r}].var has no {pos_col!r} column.")
    sub = mod.var[mod.var["gene_id"].astype(str) == str(gene)]
    if sub.empty:
        raise ValueError(f"pl.tss_arch: no {modality.upper()} peaks for gene {gene!r}.")
    if mapper is None:
        mapper = GenomicMapper.from_gene(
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
        groups = ldata.mod["gene"].obs[groupby].astype(str).to_numpy()
        labels = [str(g) for g in ordered_categories(ldata.mod["gene"].obs[groupby])]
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
                              colour=col, linewidth=1.4)
            + gg.geom_point(gg.aes(x="pos", y="height"), colour=col, size=2.4)
        )
    else:
        levels = list(dict.fromkeys(df["group"]))
        p = (
            p
            + gg.geom_segment(gg.aes(x="pos", xend="pos", y="y0", yend="height", colour="group"),
                              linewidth=1.2, alpha=0.85)
            + gg.geom_point(gg.aes(x="pos", y="height", colour="group"), size=2.0)
            + gg.scale_colour_manual(
                values=dict(zip(levels, track_palettes(palette, n=len(levels)))), name=groupby)
        )
    p = (
        p
        + scale_x_genomic(mapper)
        + gg.labs(title=f"{gene} — alt-{label} usage", x="Genomic position", y=ylab)
        + gg.theme_bw()
    )
    return finalize_gg(p, show=show, save=save, height=2.8)


def _fmt_count(v: float, normalize: str) -> str:
    if normalize == "proportion":
        return f"{v:.2f}"
    if v >= 1000:
        return f"{v / 1000:.1f}k"
    return f"{int(round(v))}"
