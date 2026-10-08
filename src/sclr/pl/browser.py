"""IGV-style genome browser over one intron-compressed x axis.

Gene model, sashimi and coverage panels are stacked by :func:`ggtracks.plot_tracks`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import ggplot2_py as gg
import pandas as pd
from ggtracks import (
    PUB_BASE_SIZE,
    GenomicMapper,
    Track,
    geom_junction,
    plot_tracks,
    rank_transcripts,
)
from lrdata import LongData

from sclr.pl._coords import gene_features, mapper_from_gene
from sclr.pl.coverage import coverage_tracks
from sclr.pl.junction import _group_counts, _junction_df, _junctions_for_gene
from sclr.pl.tracks import _transcript_model_layers

_VALID_PANELS = ("tracks", "sashimi", "coverage")


def _gene_model_track(cat, gene) -> tuple[list, float]:
    """Gene-model layers on numeric rows (longest isoform on top) and the panel height."""
    feat = gene_features(cat, cat.transcripts_of_gene(gene))
    order = rank_transcripts(feat, by="length")
    rank = pd.Series(range(len(order), 0, -1), index=order, dtype=float)
    feat["y"] = feat["tx_id"].map(rank)
    feat["track"] = "gene model"
    return _transcript_model_layers(feat), max(0.16 * len(order) + 0.2, 0.4)


def _sashimi_track(ldata, gene, groupby, *, min_junction_reads, arc_height_max=0.9):
    """Junction-arc layers plus a ``geom_blank`` that trains y up to the arc apex."""
    counts = _group_counts(ldata, list(_junctions_for_gene(ldata, gene).index), groupby)
    df = _junction_df(ldata.catalog, counts, min_junction_reads=min_junction_reads)
    df = df.assign(y=0.0, track="sashimi")
    blank = pd.DataFrame({"x": [df["xstart"].iloc[0]], "y": [arc_height_max * 1.1],
                          "track": ["sashimi"]})
    return [
        geom_junction(gg.aes(xstart="xstart", xend="xend", y="y", count="count", colour="count"),
                      data=df, height_by="count", arc_height_max=arc_height_max,
                      orientation="top"),
        gg.geom_blank(gg.aes(x="x", y="y"), data=blank),
    ]


def browser(  # noqa: PLR0913
    ldata: LongData,
    gene_id: str,
    *,
    panels: Sequence[str] = ("sashimi", "tracks"),
    groupby: str | None = None,
    mapper: GenomicMapper | None = None,
    min_junction_reads: int = 5,
    coverage_n_bins: int = 400,
    coverage_normalize: Literal["cpm", "max"] | None = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    base_size: float = PUB_BASE_SIZE,
    save: str | Path | None = None,
):
    """Stacked genome browser for ``gene_id``.

    Parameters
    ----------
    ldata
        Container with a catalog; ``"sashimi"`` also needs a ``junction``
        modality and ``"coverage"`` needs ``ldata.bams``.
    gene_id
        Gene id in ``catalog.genes``.
    panels
        Subset / order (top → bottom) of ``"tracks"``, ``"sashimi"``,
        ``"coverage"``.
    groupby
        ``mod["gene"].obs`` column splitting cells; required by the
        sashimi and coverage panels.
    mapper
        Shared :class:`~ggtracks.GenomicMapper`; ``None`` builds one from
        the gene (see :func:`sclr.pl.mapper_from_gene`).
    min_junction_reads
        Sashimi: hide junctions whose largest per-group count is below this.
    coverage_n_bins, coverage_normalize
        Coverage: bins across the drawn span, and ``"cpm"`` / ``"max"`` /
        ``None`` per-group scaling. All coverage tracks share one y range.
    cb_tag, ub_tag, min_mapq
        BAM barcode / UMI tags and mapping-quality floor for coverage.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path.

    Returns
    -------
    ggplot2_py.ggplot
        One plot faceted by panel.
    """
    panel_list = list(panels)
    unknown = [p for p in panel_list if p not in _VALID_PANELS]
    if unknown:
        msg = f"unknown panel(s) {unknown!r}; valid: {list(_VALID_PANELS)!r}."
        raise ValueError(msg)
    if ldata.catalog is None:
        msg = "ldata.catalog is required."
        raise ValueError(msg)
    cat = ldata.catalog
    if gene_id not in cat.genes.index:
        msg = f"gene {gene_id!r} not in catalog."
        raise ValueError(msg)
    if ("sashimi" in panel_list or "coverage" in panel_list) and groupby is None:
        msg = "panels 'sashimi' / 'coverage' require groupby=<obs column>."
        raise ValueError(msg)
    if mapper is None:
        mapper = mapper_from_gene(cat, gene_id)

    tracks: list[Track] = []
    for key in panel_list:
        if key == "coverage":
            tracks.extend(coverage_tracks(
                ldata, gene_id, mapper, groupby=groupby, sample_col="sample_name",
                n_bins=coverage_n_bins, normalize=coverage_normalize,
                cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
            ))
        elif key == "sashimi":
            layers = _sashimi_track(ldata, gene_id, groupby, min_junction_reads=min_junction_reads)
            tracks.append(Track("sashimi", layers, height=0.6,
                                new_scale="colour" if tracks else None,
                                y_breaks=[0.0], y_labels=[""]))
        else:
            layers, h = _gene_model_track(cat, gene_id)
            tracks.append(Track("gene model", layers, height=h,
                                new_scale="fill" if tracks else None))
    return plot_tracks(tracks, mapper, title=gene_id, base_size=base_size, save=save)
