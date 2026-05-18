"""5'→3' gene-body coverage plot — the FLAMESv2 / Allos QC.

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_ax


def gene_body_coverage(
    ldata: Optional[LongData] = None,
    *,
    coverage_df: Optional[pd.DataFrame] = None,
    key: str = "coverage_profile",
    detailed: bool = False,
    normalize: str = "per_tx",
    line_color: str = "steelblue",
    quartile_palette: str = "viridis",
    ax: Optional[Axes] = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Axes:
    """Draw the 5'→3' gene-body coverage curve.

    Parameters
    ----------
    ldata
        :class:`LongData` whose ``uns[key]`` carries the table written
        by :func:`pp.coverage_profile`. Required unless ``coverage_df``
        is supplied directly.
    coverage_df
        Pre-computed DataFrame; overrides ``ldata.uns[key]``.
    key
        ``uns`` key under which ``pp.coverage_profile`` wrote the table.
    detailed
        When True, plot one curve per ``length_quartile`` (1..4).
        When False (default), aggregate into a single curve.
    normalize
        ``"per_tx"`` (default) — first divide each transcript's bin
        counts by its row sum (each transcript contributes a unit
        distribution), then average across transcripts. Cleanly
        removes transcript-abundance effects.
        ``"raw"`` — sum counts per bin without per-tx normalization.
    line_color
        Color for the single-curve mode.
    quartile_palette
        Matplotlib palette for ``detailed=True`` lines.
    ax
        Existing axes. When None, ``(6, 3.5)`` figure is created.
    show, save
        Standard finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if coverage_df is None:
        if ldata is None:
            raise ValidationError(
                "pl.gene_body_coverage: pass either ldata (with uns[key]) "
                "or coverage_df."
            )
        if key not in ldata.uns:
            raise ValidationError(
                f"pl.gene_body_coverage: ldata.uns[{key!r}] not found. "
                f"Run `pp.coverage_profile(ldata, bam_paths=...)` first."
            )
        coverage_df = ldata.uns[key]
    if not isinstance(coverage_df, pd.DataFrame) or coverage_df.empty:
        raise ValidationError(
            "pl.gene_body_coverage: coverage_df is empty — did "
            "pp.coverage_profile yield any transcripts above `min_counts`?"
        )

    required = ("tx_id", "bin", "count")
    missing = [c for c in required if c not in coverage_df.columns]
    if missing:
        raise ValidationError(
            f"pl.gene_body_coverage: coverage_df missing columns {missing}."
        )
    if normalize not in ("per_tx", "raw"):
        raise ValidationError(
            f"pl.gene_body_coverage: normalize={normalize!r}; "
            f"expected 'per_tx' or 'raw'."
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))

    n_bins = int(coverage_df["bin"].max()) + 1
    x = np.arange(n_bins)

    if normalize == "per_tx":
        # Normalize each tx's row so it sums to 1; then average across tx.
        per_tx = coverage_df.pivot_table(
            index="tx_id", columns="bin", values="count", fill_value=0,
        )
        row_sums = per_tx.sum(axis=1).replace(0, np.nan)
        per_tx_n = per_tx.div(row_sums, axis=0).fillna(0.0)
    else:
        per_tx_n = coverage_df.pivot_table(
            index="tx_id", columns="bin", values="count", fill_value=0,
        )

    if detailed:
        if "length_quartile" not in coverage_df.columns:
            raise ValidationError(
                "pl.gene_body_coverage: detailed=True needs the "
                "'length_quartile' column on coverage_df."
            )
        tx_q = (
            coverage_df.drop_duplicates("tx_id").set_index("tx_id")["length_quartile"]
        )
        cmap = plt.get_cmap(quartile_palette)
        quartiles = sorted([q for q in tx_q.unique() if q > 0])
        for i, q in enumerate(quartiles):
            tx_ids = tx_q[tx_q == q].index
            mean_curve = per_tx_n.loc[tx_ids].mean(axis=0)
            color = cmap(i / max(len(quartiles) - 1, 1))
            ax.plot(x, mean_curve.values, label=f"Q{q}", color=color)
        ax.legend(title="length quartile", fontsize=7)
    else:
        mean_curve = per_tx_n.mean(axis=0)
        ax.plot(x, mean_curve.values, color=line_color)

    ax.set_xlabel("Position along transcript (5' → 3')")
    ax.set_ylabel(
        "Mean per-tx normalized coverage" if normalize == "per_tx"
        else "Raw counts per bin"
    )
    ax.set_xlim(0, n_bins - 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Gene-body coverage")
    return _finalize_ax(ax, show=show, save=save)
