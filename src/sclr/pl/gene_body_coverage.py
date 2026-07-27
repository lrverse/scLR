"""5'→3' gene-body coverage plot — FLAMES-equivalent QC.

Aggregates a per-transcript binned coverage table (produced by
:func:`sclr.pp.coverage_profile`) into a single curve (or one curve
per length quartile). Reads ``ldata.uns["coverage_profile"]`` by
default; ``coverage_df=`` lets the user pass a saved table.

Interpretation
--------------
A flat curve across bin 0 → bin n-1 means uniform body coverage.
A monotonically increasing curve toward the right indicates strong
3' bias (typical of poly-A primed Smart-seq / 10x / Visium).
A monotonically decreasing curve (peak at bin 0) indicates 5' bias.
Length-stratified curves (``detailed=True``) reveal whether short
transcripts are uniformly covered while long ones are 3'-biased — the
typical long-read-on-fragmented-RNA picture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import ggplot2_py as gg

from lrdata import LongData
from ggtracks import track_palettes, theme_tracks, PUB_BASE_SIZE
from ggtracks import finalize_gg, natural_height


def gene_body_coverage(
    ldata: Optional[LongData] = None,
    *,
    coverage_df: Optional[pd.DataFrame] = None,
    key: str = "coverage_profile",
    detailed: bool = False,
    normalize: str = "per_tx",
    line_color: str = "steelblue",
    quartile_palette: str = "stallion",
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """5'→3' gene-body coverage meta-profile (Biobabel grammar).

    Aggregates :func:`pp.coverage_profile`'s per-transcript binned table
    into a mean curve (``geom_line``) over the relative gene-body position
    (bin 0 = 5' → bin n-1 = 3'); with ``detailed=True`` one curve per
    transcript-length quartile. Returns a composable ``ggplot``. This is a
    meta-gene profile (relative position x), not a genomic-coordinate track.

    Parameters
    ----------
    ldata
        Container whose ``uns[key]`` holds the
        :func:`sclr.pp.coverage_profile` table. Optional — pass
        ``coverage_df`` instead to plot a table you already have, e.g.
        one pooled across samples.
    coverage_df
        The long-form coverage table directly. Takes precedence over
        ``ldata``; one of the two is required.
    key
        ``uns`` key holding the table when reading from ``ldata``.
    detailed
        Draw one curve per transcript-length quartile instead of a
        single mean. Use it to check whether a 3′ bias is uniform or
        driven only by long transcripts.
    normalize
        ``"per_tx"`` (default) divides each transcript's profile by its
        own total, so every transcript contributes equally and the
        curve shows *shape*; ``"raw"`` keeps depth, letting
        highly-covered transcripts dominate. Anything else raises.
    line_color
        Colour of the single mean curve; ignored when ``detailed``.
    quartile_palette
        ggtracks palette for the quartile curves when ``detailed``.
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
    if coverage_df is None:
        if ldata is None:
            raise ValueError(
                "pl.gene_body_coverage: pass either ldata (with uns[key]) or coverage_df."
            )
        if key not in ldata.uns:
            raise ValueError(
                f"pl.gene_body_coverage: ldata.uns[{key!r}] not found. "
                f"Run `pp.coverage_profile(ldata)` first."
            )
        coverage_df = ldata.uns[key]
    if not isinstance(coverage_df, pd.DataFrame) or coverage_df.empty:
        raise ValueError(
            "pl.gene_body_coverage: coverage_df is empty — did "
            "pp.coverage_profile yield any transcripts above `min_counts`?"
        )
    required = ("tx_id", "bin", "depth")
    missing = [c for c in required if c not in coverage_df.columns]
    if missing:
        raise ValueError(f"pl.gene_body_coverage: coverage_df missing columns {missing}.")
    if normalize not in ("per_tx", "raw"):
        raise ValueError(
            f"pl.gene_body_coverage: normalize={normalize!r}; expected 'per_tx' or 'raw'."
        )

    n_bins = int(coverage_df["bin"].max()) + 1
    x = np.arange(n_bins)
    per_tx = coverage_df.pivot_table(index="tx_id", columns="bin", values="depth", fill_value=0)
    if normalize == "per_tx":
        row_sums = per_tx.sum(axis=1).replace(0, np.nan)
        per_tx_n = per_tx.div(row_sums, axis=0).fillna(0.0)
    else:
        per_tx_n = per_tx

    ylab = "Norm. coverage" if normalize == "per_tx" else "Mean depth"

    if detailed:
        if "length_quartile" not in coverage_df.columns:
            raise ValueError(
                "pl.gene_body_coverage: detailed=True needs the "
                "'length_quartile' column on coverage_df."
            )
        tx_q = coverage_df.drop_duplicates("tx_id").set_index("tx_id")["length_quartile"]
        quartiles = sorted([q for q in tx_q.unique() if q > 0])
        rows = []
        for q in quartiles:
            curve = per_tx_n.loc[tx_q[tx_q == q].index].mean(axis=0)
            for b in x:
                rows.append({"bin": int(b), "coverage": float(curve.get(b, 0.0)),
                             "quartile": f"Q{int(q)}"})
        df = pd.DataFrame(rows)
        levels = [f"Q{int(q)}" for q in quartiles]
        p = (
            gg.ggplot(df, gg.aes(x="bin", y="coverage", colour="quartile"))
            + gg.geom_line()
            + gg.scale_colour_manual(
                values=dict(zip(levels, track_palettes(quartile_palette, n=len(levels)))),
                name="length quartile")
        )
    else:
        curve = per_tx_n.mean(axis=0)
        df = pd.DataFrame({"bin": x, "coverage": [float(curve.get(b, 0.0)) for b in x]})
        p = gg.ggplot(df, gg.aes(x="bin", y="coverage")) + gg.geom_line(colour=line_color)

    p = (
        p
        + gg.labs(title="Gene-body coverage",
                  x="Position along transcript (5' → 3')", y=ylab)
        + theme_tracks(base_size)
    )
    return finalize_gg(p, save=save, height=natural_height(p) + 1.5)
