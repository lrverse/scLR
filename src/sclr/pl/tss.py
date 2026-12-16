"""Per-gene alternative TSS / TES usage sticks over the gene model's x axis."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import ggplot2_py as gg
import numpy as np
import pandas as pd
from ggtracks import (
    FEATURE_COLOURS,
    PUB_BASE_SIZE,
    GenomicMapper,
    finalize_gg,
    natural_height,
    scale_x_genomic,
    theme_tracks,
    track_palettes,
)
from grid_py import Unit
from lrdata import LongData

from sclr._resolvers import dense_subframe
from sclr.pl._coords import mapper_from_gene
from sclr.pl._utils import get_obs_column, ordered_categories

__all__ = ["tss_arch"]


def tss_arch(
    ldata: LongData,
    gene: str,
    *,
    modality: Literal["tss", "tes"] = "tss",
    groupby: str | None = None,
    mapper: GenomicMapper | None = None,
    palette: str = "ggtracks",
    normalize: Literal["counts", "proportion"] = "counts",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Usage of each TSS / TES peak of one gene as a stick topped by a dot.

    Parameters
    ----------
    ldata
        Container with the chosen modality and a catalog.
    gene
        Gene id in ``catalog.genes``.
    modality
        ``"tss"`` (5′ starts) or ``"tes"`` (3′ ends).
    groupby
        ``obs`` column; one stick per group per peak, coloured by group.
    mapper
        Shared :class:`~ggtracks.GenomicMapper`; ``None`` builds one from the gene.
    palette
        ggtracks palette for the groups.
    normalize
        ``"counts"`` plots reads; ``"proportion"`` plots each peak's share of
        the gene total (without ``groupby``) or each group's share of the
        peak (with ``groupby``).
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    if modality not in ("tss", "tes"):
        msg = f"modality={modality!r}; expected 'tss' or 'tes'."
        raise ValueError(msg)
    if normalize not in ("counts", "proportion"):
        msg = f"normalize={normalize!r}; expected 'counts' or 'proportion'."
        raise ValueError(msg)
    if ldata.catalog is None:
        msg = "ldata.catalog is required."
        raise ValueError(msg)
    cat = ldata.catalog
    if gene not in cat.genes.index:
        msg = f"gene {gene!r} not in catalog."
        raise ValueError(msg)
    mod = ldata.require(modality)
    sites = mod.var[mod.var["gene_id"].astype(str) == str(gene)]
    if sites.empty:
        msg = f"no {modality.upper()} peaks for gene {gene!r}."
        raise ValueError(msg)
    if mapper is None:
        mapper = mapper_from_gene(cat, gene)

    counts = dense_subframe(mod, mod.X, list(sites.index))
    if groupby is None:
        usage = counts.sum().to_frame(modality).T
    else:
        groups = get_obs_column(ldata, groupby)
        labels = [str(g) for g in ordered_categories(groups)]
        usage = counts.groupby(groups.astype(str).to_numpy()).sum().reindex(labels, fill_value=0.0)
    if normalize == "proportion":
        denom = usage.sum(axis=0) if groupby is not None else usage.to_numpy().sum()
        usage = usage.div(denom, axis=1).fillna(0.0)
    df = usage.melt(ignore_index=False, var_name="site", value_name="height")
    df = df[df["height"] > 0].reset_index(names="group")
    if df.empty:
        msg = f"no {modality.upper()} usage to plot for {gene!r}."
        raise ValueError(msg)
    df["pos"] = sites[f"{modality}_position"].astype(int).reindex(df["site"]).to_numpy()
    df["y0"] = 0.0

    label = modality.upper()
    if groupby is not None:
        levels = list(dict.fromkeys(df["group"]))
        df["group"] = pd.Categorical(df["group"], categories=levels, ordered=True)
    p = gg.ggplot(df)
    if groupby is None:
        col = FEATURE_COLOURS["signal" if modality == "tss" else "accent"]
        p = (
            p
            + gg.geom_segment(gg.aes(x="pos", xend="pos", y="y0", yend="height"),
                              colour=col, linewidth=0.9)
            + gg.geom_point(gg.aes(x="pos", y="height"), colour=col, size=1.6)
        )
    else:
        p = (
            p
            + gg.geom_segment(gg.aes(x="pos", xend="pos", y="y0", yend="height", colour="group"),
                              linewidth=0.7, alpha=0.85)
            + gg.geom_point(gg.aes(x="pos", y="height", colour="group"), size=1.3)
            + gg.scale_colour_manual(
                values=dict(zip(levels, track_palettes(palette, n=len(levels)), strict=False)), name=groupby)
        )
    p = (
        p
        + scale_x_genomic(mapper)
        + gg.labs(title=f"{gene} — alt-{label} usage", x="Genomic position",
                  y="usage proportion" if normalize == "proportion" else "read count")
        + theme_tracks(base_size)
    )
    extra_h = 0.0
    if groupby is not None:
        # The legend goes below the panel in up to four columns.
        n_grp = int(df["group"].nunique())
        ncol = min(4, max(1, n_grp))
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
        extra_h = 0.16 * int(np.ceil(n_grp / ncol)) + 0.2
    return finalize_gg(p, save=save, height=natural_height(p) + 1.5 + extra_h)
