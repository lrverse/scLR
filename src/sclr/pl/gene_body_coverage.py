"""5′→3′ gene-body coverage meta-profile from :func:`sclr.pp.coverage_profile`.

A flat curve means uniform body coverage; rising to the right means 3′ bias.
"""

from __future__ import annotations

from pathlib import Path

import ggplot2_py as gg
import numpy as np
from ggtracks import (
    FEATURE_COLOURS,
    PUB_BASE_SIZE,
    finalize_gg,
    natural_height,
    theme_tracks,
    track_palettes,
)
from lrdata import LongData


def gene_body_coverage(
    ldata: LongData,
    *,
    key: str = "coverage_profile",
    detailed: bool = False,
    normalize: str = "per_tx",
    palette: str = "ggtracks",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Mean coverage along the transcript body, pooled or per length quartile.

    Parameters
    ----------
    ldata
        Container whose ``uns[key]`` holds the :func:`sclr.pp.coverage_profile`
        table.
    key
        ``uns`` key of that table.
    detailed
        One curve per transcript-length quartile instead of a single mean.
    normalize
        ``"per_tx"`` scales each transcript to its own total before averaging;
        ``"raw"`` averages depth.
    palette
        ggtracks palette for the quartile curves.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
    """
    if key not in ldata.uns:
        msg = f"ldata.uns[{key!r}] not found; run sclr.pp.coverage_profile first."
        raise ValueError(msg)
    coverage_df = ldata.uns[key]
    if coverage_df.empty:
        msg = f"ldata.uns[{key!r}] is empty; did pp.coverage_profile keep any transcripts?"
        raise ValueError(msg)
    if normalize not in ("per_tx", "raw"):
        msg = f"normalize={normalize!r}; expected 'per_tx' or 'raw'."
        raise ValueError(msg)

    per_tx = coverage_df.pivot_table(index="tx_id", columns="bin", values="depth", fill_value=0)
    if normalize == "per_tx":
        per_tx = per_tx.div(per_tx.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    ylab = "Norm. coverage" if normalize == "per_tx" else "Mean depth"

    if detailed:
        q = coverage_df.drop_duplicates("tx_id").set_index("tx_id")["length_quartile"]
        q = q.reindex(per_tx.index)
        keep = q > 0
        curves = per_tx[keep].groupby(("Q" + q[keep].astype(int).astype(str)).to_numpy()).mean()
        df = curves.melt(ignore_index=False, var_name="bin", value_name="coverage")
        df = df.reset_index(names="quartile")
        levels = list(curves.index)
        p = (
            gg.ggplot(df, gg.aes(x="bin", y="coverage", colour="quartile"))
            + gg.geom_line()
            + gg.scale_colour_manual(values=dict(zip(levels, track_palettes(palette, n=len(levels)), strict=False)),
                                     name="length quartile")
        )
    else:
        df = per_tx.mean().rename("coverage").reset_index()
        p = gg.ggplot(df, gg.aes(x="bin", y="coverage")) + gg.geom_line(colour=FEATURE_COLOURS["signal"])
    p = (
        p
        + gg.labs(title="Gene-body coverage", x="Position along transcript (5' → 3')", y=ylab)
        + theme_tracks(base_size)
    )
    return finalize_gg(p, save=save, height=natural_height(p) + 1.5)
