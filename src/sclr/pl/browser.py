"""Multi-track IGV-style genome browser — composed on the Biobabel grammar.

``pl.browser`` stacks per-gene tracks into a single faceted ggplot over a
**shared** intron-compressed genomic x (one :class:`GenomicMapper`), with
an independent fill/colour legend per track (``new_scale_*``) and
per-track panel heights (``force_panelsizes``). It is assembled by
:func:`ggtracks.plot_tracks`.

Supported panels:

* ``"tracks"``   — gene model (CDS/UTR boxes + strand-arrow introns),
* ``"sashimi"``  — per-group junction arcs (height ∝ count),
* ``"coverage"`` — per-group BAM coverage areas (needs ``ldata.bams``).

Each panel is also available standalone as a composable ggplot
(:func:`sclr.pl.tracks` / :func:`sclr.pl.sashimi` / :func:`sclr.pl.coverage`);
pass them one shared ``GenomicMapper`` to align them yourself, or use
``pl.browser`` to do it for you.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

import ggplot2_py as gg

from ggtracks import FEATURE_COLOURS, GenomicMapper
from sclr.pl._coords import mapper_from_gene
from lrdata import LongData
from sclr.pl._utils import require_catalog
from ggtracks import (
    Track, plot_tracks, geom_range, geom_intron, geom_junction, to_intron,
    track_palettes, PUB_BASE_SIZE,
)
from sclr.pl.tracks import _exon_length
from sclr.pl.junction import _junctions_for_gene, _group_counts, _junction_df

_FEATURE_FILL = {"CDS": FEATURE_COLOURS["cds"], "UTR": FEATURE_COLOURS["exon"],
                 "exon": FEATURE_COLOURS["signal"]}
_VALID_PANELS = ("tracks", "sashimi", "coverage")
_DEFAULT_PANELS = ("sashimi", "tracks")


def _gene_model_track(cat, gene, *, height_per_tx=0.35):
    """Gene-model layers (numeric y rank) + track height."""
    tx_ids = sorted(
        cat.transcripts.index[cat.transcripts["gene_id"] == gene],
        key=lambda t: _exon_length(cat, t), reverse=True,
    )
    full, utr, intr = [], [], []
    for rank, tx in enumerate(tx_ids, start=1):
        ex = cat.get_exons(tx)
        if ex.empty:
            continue
        strand = str(ex["strand"].iloc[0]) if "strand" in ex.columns else "+"
        cds = cat.get_cds(tx)
        coding = cds is not None and not cds.empty
        if coding:
            for _, c in cds.iterrows():
                full.append({"xstart": int(c["start"]), "xend": int(c["end"]) + 1,
                             "y": float(rank), "feature": "CDS", "track": "gene model"})
            for _, u in cat.get_utr(tx).iterrows():
                utr.append({"xstart": int(u["start"]), "xend": int(u["end"]) + 1,
                            "y": float(rank), "feature": "UTR", "track": "gene model"})
        else:
            for _, e in ex.iterrows():
                full.append({"xstart": int(e["start"]), "xend": int(e["end"]) + 1,
                             "y": float(rank), "feature": "exon", "track": "gene model"})
        boxes = pd.DataFrame({"xstart": ex["start"].astype(int).to_numpy(),
                              "xend": ex["end"].astype(int).to_numpy() + 1})
        it = to_intron(boxes)
        if not it.empty:
            for _, r in it.iterrows():
                intr.append({"xstart": int(r["xstart"]), "xend": int(r["xend"]),
                             "y": float(rank), "strand": strand, "track": "gene model"})
    full_df, utr_df, intr_df = pd.DataFrame(full), pd.DataFrame(utr), pd.DataFrame(intr)
    layers = []
    if not utr_df.empty:
        layers.append(geom_range(gg.aes(xstart="xstart", xend="xend", y="y", fill="feature"),
                                 data=utr_df, height=0.25, colour="white", linewidth=0.3))
    if not full_df.empty:
        layers.append(geom_range(gg.aes(xstart="xstart", xend="xend", y="y", fill="feature"),
                                 data=full_df, height=0.5, colour="white", linewidth=0.3))
    if not intr_df.empty:
        layers.append(geom_intron(gg.aes(xstart="xstart", xend="xend", y="y", strand="strand"),
                                  data=intr_df, inherit_aes=False, colour=FEATURE_COLOURS["intron"]))
    present = {f for d in (full_df, utr_df) if not d.empty for f in d["feature"].unique()}
    layers.append(gg.scale_fill_manual(
        values={k: v for k, v in _FEATURE_FILL.items() if k in present}, name="feature",
    ))
    n_tx = max(len(tx_ids), 1)
    return layers, max(0.16 * n_tx + 0.2, 0.4)


def _sashimi_track(ldata, gene, groupby, *, min_junction_reads, arc_height_max=0.9):
    """Junction-arc layers + a geom_blank to expand the panel y-range to the apex."""
    cat = ldata.catalog
    eligible, group_labels, matrix = _group_counts(
        ldata, list(_junctions_for_gene(ldata, gene).index), groupby
    )
    df = _junction_df(cat, eligible, group_labels, matrix, min_junction_reads=min_junction_reads)
    df = df.assign(y=0.0, track="sashimi")
    # geom_blank trains the panel y to include the arc apex (arcs are built in
    # draw_panel, after scale training, so the baseline y=0 alone is too small).
    blank = pd.DataFrame({"x": [df["xstart"].iloc[0]], "y": [arc_height_max * 1.1],
                          "track": ["sashimi"]})
    layers = [
        geom_junction(gg.aes(xstart="xstart", xend="xend", y="y", count="count", colour="count"),
                      data=df, height_by="count", arc_height_max=arc_height_max, orientation="top"),
        gg.geom_blank(gg.aes(x="x", y="y"), data=blank),
    ]
    return layers, 0.6


def _coverage_track(ldata, gene, groupby, mapper, *, n_bins, normalize, cb_tag, ub_tag,
                    min_mapq, shared_y=True):
    """Per-group coverage-area layers (reuses the coverage compute pipeline).

    With ``shared_y`` every group's track carries the same y limits — the
    tracks show one gene and are read against each other, so per-facet free
    y would equalise their apparent depth — stated once as an IGV-style
    ``[0-N]`` range badge instead of per-facet tick labels.
    """
    from sclr.pl.coverage import _resolve_clusters, _compute_coverage_single_bam
    from sclr.bam import build_bam_bc_to_cell_from_obs
    cat = ldata.catalog
    bam_label_to_path, cells_per_label = _resolve_clusters(ldata, sample_col="sample_name", groupby=groupby)
    labels = list(bam_label_to_path)
    chrom = str(cat.genes.loc[gene, "chrom"])
    g_start, g_end = mapper.genomic_extent
    d_min, d_max = mapper.display_extent
    edges = np.linspace(d_min, d_max, n_bins + 1)
    centers_gen = mapper.to_genomic_array(0.5 * (edges[:-1] + edges[1:]))
    rows = []
    for label in labels:
        bc = build_bam_bc_to_cell_from_obs(ldata.obs, cells=cells_per_label.get(label))
        dens, _ = _compute_coverage_single_bam(
            path=bam_label_to_path[label], chrom_user=chrom, g_start=g_start, g_end=g_end,
            mapper=mapper, bin_edges_disp=edges, bam_bc_to_cell=bc,
            cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
        )
        dens = np.asarray(dens, float)
        if normalize == "cpm" and dens.sum() > 0:
            dens = dens / dens.sum() * 1e6
        rows.append(pd.DataFrame({"x": centers_gen, "depth": dens, "grp": str(label),
                                  "track": str(label)}))
    cov = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    y_kwargs = {}
    if shared_y and len(cov):
        ymax = float(cov["depth"].max())
        if ymax > 0:
            y_kwargs = dict(y_limits=(0.0, ymax * 1.02), y_breaks=[0.0],
                            y_labels=[""])
    tracks = []
    for i, (label, colour) in enumerate(zip(labels, track_palettes("ggtracks", n=len(labels)))):
        sub = cov[cov["track"] == str(label)]
        tracks.append(Track(
            str(label),
            [gg.geom_area(gg.aes(x="x", y="depth", fill="grp"), data=sub, alpha=0.85),
             gg.scale_fill_manual(values={str(label): colour}, guide="none")],
            height=0.5, new_scale="fill",
            # the shared range is one fact — badge it once, on the first track
            range_label=bool(y_kwargs) and i == 0, **y_kwargs,
        ))
    return tracks


def browser(
    ldata: LongData,
    gene_id: str,
    *,
    panels: Sequence[str] = _DEFAULT_PANELS,
    groupby: Optional[str] = None,
    mapper: Optional[GenomicMapper] = None,
    intron_mode: Literal["scale", "clamp"] = "scale",
    intron_scale: float = 0.15,
    target_gap_width: int = 100,
    collapse_introns: bool = True,
    pad: int = 0,
    min_junction_reads: int = 5,
    coverage_n_bins: int = 400,
    coverage_normalize: Optional[Literal["cpm", "max"]] = "cpm",
    coverage_shared_y: bool = True,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    base_size: float = PUB_BASE_SIZE,
    save: Union[str, Path, None] = None,
):
    """Stacked genome browser for ``gene_id`` on the Biobabel grammar.

    Returns a single composable ``ggplot``: each requested panel is a
    facet row over one shared intron-compressed genomic x, with its own
    fill/colour legend.

    Parameters
    ----------
    ldata
        Container with a catalog; ``"sashimi"`` additionally needs a
        ``junction`` modality and ``"coverage"`` needs BAM provenance.
    gene_id
        Gene to draw, as an id present in ``catalog.genes``.
    panels
        Subset/order of ``{"tracks", "sashimi", "coverage"}`` (top→bottom).
    groupby
        ``mod["gene"].obs`` column splitting cells into groups (required
        for ``"sashimi"`` and ``"coverage"``).
    mapper
        Pre-built :class:`GenomicMapper`. ``None`` derives one from the
        gene, which is what makes every panel share an x-axis.
    intron_mode, intron_scale, target_gap_width, collapse_introns, pad
        Intron-compression controls used to build that mapper —
        ``"scale"`` shrinks introns by ``intron_scale``, ``"clamp"``
        caps each at ``target_gap_width`` bp, and ``pad`` widens the
        drawn span beyond the gene. Ignored when ``mapper`` is given.
    min_junction_reads
        Sashimi panel: hide junctions below this pooled count.
    coverage_n_bins
        Coverage panel: number of bins across the drawn span.
    coverage_normalize
        Coverage panel: ``"cpm"`` (default) makes groups of different
        depth comparable, ``"max"`` scales each group to its own peak,
        ``None`` plots raw depth.
    coverage_shared_y
        Coverage panel: share one y range across the group tracks and
        state it as an IGV-style ``[0-N]`` badge instead of per-facet
        tick labels (default). The tracks show one gene side by side,
        so per-facet free y would equalise their apparent depth.
        ``False`` restores free y with ordinary ticks.
    cb_tag, ub_tag, min_mapq
        BAM tags and mapping-quality floor for the coverage panel.
    base_size
        ggtracks base font size.
    save
        Write the figure to this path; sizing matches what the
        notebook renders. There is no ``show=``: the ``ggplot`` is
        always returned and renders itself once as the cell result.

    Returns
    -------
    GGPlot
        One composable plot, faceted by panel.
    """
    panel_list = list(panels)
    unknown = [p for p in panel_list if p not in _VALID_PANELS]
    if unknown:
        raise ValueError(
            f"pl.browser: unknown panel(s) {unknown!r}. Valid: {sorted(_VALID_PANELS)!r}."
        )
    require_catalog(ldata, "browser")
    cat = ldata.catalog
    if gene_id not in cat.genes.index:
        raise ValueError(f"pl.browser: gene {gene_id!r} not in catalog.genes.")
    if mapper is None:
        mapper = mapper_from_gene(
            cat, gene_id, intron_mode=intron_mode, intron_scale=intron_scale,
            target_gap_width=target_gap_width, collapse_introns=collapse_introns, pad=pad,
        )
    if ("sashimi" in panel_list or "coverage" in panel_list) and groupby is None:
        raise ValueError("pl.browser: panels 'sashimi'/'coverage' require groupby=<obs column>.")

    tracks: list[Track] = []
    for key in panel_list:
        new_scale = "fill" if tracks else None  # fresh fill/colour per track block
        if key == "coverage":
            cov_tracks = _coverage_track(
                ldata, gene_id, groupby, mapper, n_bins=coverage_n_bins,
                normalize=coverage_normalize, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
                shared_y=coverage_shared_y,
            )
            tracks.extend(cov_tracks)
        elif key == "sashimi":
            layers, h = _sashimi_track(ldata, gene_id, groupby, min_junction_reads=min_junction_reads)
            # arc height is layout, not data — y ticks on a sashimi row are noise
            tracks.append(Track("sashimi", layers, height=h,
                                new_scale="colour" if tracks else None,
                                y_breaks=[0.0], y_labels=[""]))
        elif key == "tracks":
            layers, h = _gene_model_track(cat, gene_id)
            tracks.append(Track("gene model", layers, height=h, new_scale=new_scale))

    if not tracks:
        raise ValueError("pl.browser: no tracks to draw.")
    order = [t.name for t in tracks]
    return plot_tracks(tracks, mapper, track_order=order, title=gene_id,
                       base_size=base_size, save=save)
