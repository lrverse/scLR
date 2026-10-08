"""Protein-domain bars in amino-acid coordinates, one row per transcript."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import ggplot2_py as gg
import numpy as np
import pandas as pd
from ggtracks import (
    PUB_BASE_SIZE,
    base_x_scale,
    finalize_gg,
    geom_range,
    natural_height,
    theme_tracks,
    track_palettes,
)
from lrdata import LongData


def protein_domains(
    ldata: LongData,
    transcripts: Sequence[str],
    domains: pd.DataFrame,
    *,
    palette: str = "ggtracks",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Domain boxes over a CDS-length backbone per transcript.

    Parameters
    ----------
    ldata
        Container whose catalog carries a ``cds`` table (backbone lengths).
    transcripts
        Transcripts to draw, top to bottom.
    domains
        Table with columns ``tx_id``, ``name``, ``start_aa``, ``end_aa``
        (1-based inclusive amino-acid positions), e.g. from InterPro / Pfam.
    palette
        ggtracks palette for the domain fills.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    cat = ldata.catalog
    if cat is None or cat.cds is None or cat.cds.empty:
        msg = "the catalog has no CDS table; amino-acid spans need one."
        raise ValueError(msg)
    tx = [str(t) for t in transcripts]
    cds = cat.cds[cat.cds["tx_id"].astype(str).isin(tx)]
    aa_len = ((cds["end"] - cds["start"] + 1).groupby(cds["tx_id"].astype(str)).sum() // 3).clip(lower=1)
    missing = [t for t in tx if t not in aa_len.index]
    if missing:
        msg = f"no CDS rows in catalog.cds for {missing!r}."
        raise ValueError(msg)
    aa_len = aa_len.reindex(tx)

    dom = domains[domains["tx_id"].astype(str).isin(tx)]
    lim = aa_len.reindex(dom["tx_id"].astype(str)).to_numpy()
    s = dom["start_aa"].astype(int).to_numpy()
    e = dom["end_aa"].astype(int).to_numpy()
    ok = (s > 0) & (e >= s)
    dd = pd.DataFrame({
        "xstart": np.clip(s[ok], 1, lim[ok]),
        "xend": np.clip(e[ok], 1, lim[ok]) + 1,
        "y": dom["tx_id"].astype(str).to_numpy()[ok],
        "domain": dom["name"].astype(str).to_numpy()[ok],
    })
    bb = pd.DataFrame({"x": 1, "xend": aa_len.to_numpy() + 1, "y": tx})
    for d in (bb, dd):
        d["y"] = pd.Categorical(d["y"], categories=tx[::-1], ordered=True)
    levels = list(dict.fromkeys(dd["domain"]))

    p = (
        gg.ggplot()
        + gg.geom_segment(gg.aes(x="x", xend="xend", y="y", yend="y"), data=bb,
                          colour="lightgray", linewidth=0.6)
    )
    if len(dd):
        p = p + geom_range(gg.aes(xstart="xstart", xend="xend", y="y", fill="domain"),
                           data=dd, height=0.6)
    p = (
        p
        + base_x_scale()
        + gg.scale_fill_manual(values=dict(zip(levels, track_palettes(palette, n=len(levels)), strict=False)),
                               name="domain")
        + gg.labs(title="Protein domains", x="Amino acid position", y="")
        + theme_tracks(base_size)
    )
    return finalize_gg(p, save=save, height=natural_height(p) + 0.26 * len(tx))
