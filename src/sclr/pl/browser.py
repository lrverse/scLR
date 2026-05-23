"""Multi-track IGV-style genomic browser for a single gene.

Stacks panels vertically with a **shared intron-compressed x-axis**.
The available panels are (in default top→bottom order):

  ``"sashimi"``         — combined junction arcs (one axis, no per-group
                           split — call :func:`sclr.pl.sashimi` directly
                           for the multi-panel per-group sashimi)
  ``"coverage"``        — per-cluster BAM coverage densities, overlaid
                           on one axes (when ``groupby`` or a
                           ``{label: bam_path}`` dict is provided)
  ``"apa_peaks"``       — polyA-site lollipops from ``mod['apa']``
  ``"tss_peaks"``       — alt-TSS lollipops from ``mod['tss']``
  ``"tes_peaks"``       — alt-TES lollipops from ``mod['tes']``
  ``"editing_dots"``    — dot track of A-to-I sites from ``mod['editing']``
  ``"m6a_dots"``        — dot track of m6A sites from ``mod['m6a']``
                           (the modality is not yet a part of v0.1; the
                           panel auto-renders when the modality is
                           present and is requested)
  ``"tracks"``          — annotation tracks via :func:`sclr.pl.tracks`
  ``"rbp_bed"``         — interval rectangles from an external BED file
  ``"protein_domains"`` — domain rectangles via :func:`sclr.pl.protein_domains`

Validation contract (no silent skip)
------------------------------------
Every requested panel must have its data dependency satisfied:

* ``"coverage"`` requires ``bam_paths``;
* ``"sashimi"`` requires ``mod['junction']``;
* ``"apa_peaks"`` requires ``mod[apa_modality]``;
* ``"tss_peaks"`` requires ``mod[tss_modality]``;
* ``"tes_peaks"`` requires ``mod[tes_modality]``;
* ``"editing_dots"`` requires ``mod[editing_modality]``;
* ``"m6a_dots"`` requires ``mod[m6a_modality]``;
* ``"rbp_bed"`` requires ``rbp_bed=`` path argument;
* ``"protein_domains"`` requires ``domains_df=`` argument.

When a requested panel is missing its data, :func:`browser` raises
:class:`~sclr._exceptions.ValidationError` with a precise hint — it
does **not** silently drop the panel.

Side bar in the browser
-----------------------
The per-cluster side bar (added to :func:`pl.tracks` in this release)
is NOT enabled here in v0.1 because it would require a 2-column
gridspec that interferes with the shared x-axis. To get the side bar,
call :func:`pl.tracks` standalone alongside :func:`pl.browser`, OR
pass ``tracks_kwargs={"side_bar": ..., "side_bar_groupby": ...}``
which is accepted but currently raises a clear ``ValidationError``
explaining the v0.1 limitation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from sclr._constants import EDITING, JUNCTION, TES, TSS
from sclr._exceptions import CatalogError, ValidationError
from sclr.core.coords import GenomicMapper
from sclr.core.longdata import LongData
from sclr.pl._browser_helpers import (
    draw_arcs_panel,
    draw_bed_panel,
    draw_coverage_panel,
    draw_site_dots_panel,
    draw_site_peaks_panel,
)
from sclr.pl._utils import _finalize_fig, require_catalog


__all__ = ["browser"]


_PanelKey = Literal[
    "sashimi", "coverage", "tracks",
    "apa_peaks", "tss_peaks", "tes_peaks",
    "editing_dots", "m6a_dots",
    "protein_domains", "rbp_bed",
]
_DEFAULT_PANELS: tuple[_PanelKey, ...] = ("sashimi", "coverage", "tracks")
_VALID_PANELS = {
    "sashimi", "coverage", "tracks",
    "apa_peaks", "tss_peaks", "tes_peaks",
    "editing_dots", "m6a_dots",
    "protein_domains", "rbp_bed",
}


def browser(
    ldata: LongData,
    gene_id: str,
    *,
    panels: Sequence[str] = _DEFAULT_PANELS,
    groupby: Optional[str] = None,
    bam_paths: Optional[
        "str | Path | Mapping[str, str | Path] | Iterable[str | Path]"
    ] = None,
    transcripts: Optional[Sequence[str]] = None,
    intron_scale: float = 0.15,
    collapse_introns: bool = True,
    height_ratios: Optional[Mapping[str, float]] = None,
    figsize: Optional[tuple[float, float]] = None,
    apa_modality: str = "apa",
    editing_modality: str = EDITING,
    m6a_modality: str = "m6a",
    tss_modality: str = TSS,
    tes_modality: str = TES,
    rbp_bed: Optional[Union[str, Path]] = None,
    rbp_label: str = "RBP",
    domains_df: Optional[pd.DataFrame] = None,
    tracks_kwargs: Optional[Mapping[str, Any]] = None,
    sashimi_min_junction_reads: int = 5,
    coverage_n_bins: int = 400,
    coverage_normalize: Optional[Literal["cpm", "max"]] = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> dict[str, "Axes | None"]:
    """Render a multi-panel IGV-style genome browser for ``gene_id``.

    Parameters
    ----------
    ldata
        :class:`LongData` (must have a catalog).
    gene_id
        Gene to plot; must be in ``ldata.catalog.genes.index``.
    panels
        Ordered tuple of panel keys to stack from top to bottom. Default
        ``("sashimi", "coverage", "tracks")``. See module docstring for
        the full list and per-panel data requirements.
    groupby
        ``ldata.gene.obs`` column used to colour / partition the
        coverage and sashimi panels. ``None`` aggregates across all
        cells.
    bam_paths
        BAM file(s) for the coverage / sashimi panels. Single path,
        iterable, or ``{label: path}`` dict. **Required** when
        ``"coverage"`` is in ``panels``.
    transcripts
        Subset of transcript IDs for the tracks panel.
    intron_scale, collapse_introns
        Display-coordinate compression knobs shared by every panel.
    height_ratios
        Override per-panel heights (any subset). Defaults are tuned for
        readability.
    figsize
        Override the auto-computed figure size.
    apa_modality, editing_modality, m6a_modality
        Modality keys to read for the respective dot/peak tracks.
    rbp_bed
        BED file path for the ``"rbp_bed"`` panel.
    rbp_label
        Y-label / panel label for the BED track.
    domains_df
        Pre-built protein-domain table for the ``"protein_domains"``
        panel.
    tracks_kwargs
        Extra keyword arguments forwarded to :func:`pl.tracks`. The
        side_bar family is intentionally rejected in v0.1 — see module
        docstring for why.
    sashimi_min_junction_reads, coverage_n_bins, coverage_normalize
        Per-panel knobs.
    cb_tag, ub_tag, bc_strip_regex, min_mapq
        Forwarded to coverage when used.
    show, save
        Standard finalize hooks.

    Returns
    -------
    dict[str, matplotlib.axes.Axes]
        Mapping panel-key → :class:`Axes` for every requested panel.
        Caller can retrieve any single panel and decorate it further.

    Raises
    ------
    CatalogError
        ``ldata`` has no catalog.
    ValidationError
        Unknown panel key; ``gene_id`` not in catalog; explicit panel
        requested without its required data; ``side_bar`` family forwarded
        through ``tracks_kwargs``.
    """
    panel_list = list(panels)
    unknown = [p for p in panel_list if p not in _VALID_PANELS]
    if unknown:
        raise ValidationError(
            f"pl.browser: unknown panel(s) {unknown!r}. Valid keys: "
            f"{sorted(_VALID_PANELS)!r}."
        )
    if len(panel_list) != len(set(panel_list)):
        raise ValidationError(
            f"pl.browser: duplicate panels in {panel_list!r}; each panel "
            "key must appear at most once."
        )

    require_catalog(ldata, "browser")
    cat = ldata.catalog
    if gene_id not in cat.genes.index:
        raise ValidationError(
            f"pl.browser: gene_id={gene_id!r} not in catalog.genes."
        )

    # Reject side_bar in tracks_kwargs (v0.1 limitation, surface loudly).
    tk = dict(tracks_kwargs or {})
    if any(k in tk for k in ("side_bar", "side_bar_groupby", "side_bar_layer",
                              "side_bar_cmap", "side_bar_width",
                              "side_bar_annotate")):
        raise ValidationError(
            "pl.browser: side_bar=... cannot be forwarded through "
            "tracks_kwargs in v0.1 (would conflict with the shared "
            "x-axis layout). Call pl.tracks(side_bar=...) standalone "
            "instead, alongside this browser figure."
        )

    # Per-panel data validation BEFORE we touch any axes.
    _validate_panels_have_data(
        panel_list,
        ldata=ldata, bam_paths=bam_paths,
        apa_modality=apa_modality, editing_modality=editing_modality,
        m6a_modality=m6a_modality,
        tss_modality=tss_modality, tes_modality=tes_modality,
        rbp_bed=rbp_bed, domains_df=domains_df,
    )

    # Build the shared mapper once.
    mapper = cat.coords.from_gene(
        gene_id, intron_scale=intron_scale, collapse_introns=collapse_introns,
    )

    # Resolve per-panel heights.
    tx_ids_for_height = _resolve_transcripts_for_browser(
        ldata, gene_id, transcripts,
    )
    height_map = _default_heights(
        panel_list,
        n_transcripts=len(tx_ids_for_height),
        domains_df=domains_df,
    )
    if height_ratios:
        height_map = dict(height_map)
        height_map.update(height_ratios)
    heights = [height_map[p] for p in panel_list]

    # Build figure.
    if figsize is None:
        total_h = sum(heights) + 0.7
        figsize = (10.0, total_h)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        len(panel_list), 1, figure=fig,
        height_ratios=heights, hspace=0.15,
    )
    panel_axes: dict[str, Axes] = {}
    prev_ax: Optional[Axes] = None
    for i, panel in enumerate(panel_list):
        sharex = prev_ax if prev_ax is not None else None
        ax = fig.add_subplot(gs[i], sharex=sharex)
        panel_axes[panel] = ax
        prev_ax = ax

        if panel == "sashimi":
            draw_arcs_panel(
                ax, ldata=ldata, gene=gene_id, mapper=mapper,
                min_junction_reads=sashimi_min_junction_reads,
            )
        elif panel == "coverage":
            draw_coverage_panel(
                ax, ldata=ldata, gene=gene_id, mapper=mapper,
                bam_paths=bam_paths, groupby=groupby,
                n_bins=coverage_n_bins, normalize=coverage_normalize,
                cb_tag=cb_tag, ub_tag=ub_tag,
                bc_strip_regex=bc_strip_regex, min_mapq=min_mapq,
            )
        elif panel == "apa_peaks":
            draw_site_peaks_panel(
                ax, ldata=ldata, gene=gene_id, mapper=mapper,
                modality=apa_modality,
                position_col="polya_position",
                label="APA", color="darkorange",
            )
        elif panel == "tss_peaks":
            draw_site_peaks_panel(
                ax, ldata=ldata, gene=gene_id, mapper=mapper,
                modality=tss_modality,
                position_col="tss_position",
                label="TSS", color="seagreen",
            )
        elif panel == "tes_peaks":
            draw_site_peaks_panel(
                ax, ldata=ldata, gene=gene_id, mapper=mapper,
                modality=tes_modality,
                position_col="tes_position",
                label="TES", color="indianred",
            )
        elif panel == "editing_dots":
            draw_site_dots_panel(
                ax, ldata=ldata, gene=gene_id, mapper=mapper,
                modality=editing_modality, label="editing",
            )
        elif panel == "m6a_dots":
            draw_site_dots_panel(
                ax, ldata=ldata, gene=gene_id, mapper=mapper,
                modality=m6a_modality, label="m6A",
            )
        elif panel == "tracks":
            from sclr.pl.tracks import tracks as _tracks
            _tracks(
                ldata, gene_id,
                transcripts=transcripts,
                mapper=mapper,
                ax=ax, show=False, save=None,
                **tk,
            )
        elif panel == "protein_domains":
            from sclr.pl.protein_domains import protein_domains as _pd
            # protein_domains has its own mapper/ax kwargs.
            _pd(
                ldata, transcripts=tx_ids_for_height,
                domains=domains_df, mapper=mapper,
                ax=ax, show=False, save=None,
            )
        elif panel == "rbp_bed":
            draw_bed_panel(
                ax, bed_path=rbp_bed, gene=gene_id, ldata=ldata,
                mapper=mapper, label=rbp_label,
            )

    # Strip x-axis labels/ticks on all but the bottom panel.
    bottom_idx = len(panel_list) - 1
    disp_ticks, gen_ticks = mapper.tick_positions(n=5)
    for i, panel in enumerate(panel_list):
        ax = panel_axes[panel]
        ax.set_xlim(mapper.display_extent)
        if i != bottom_idx:
            ax.tick_params(axis="x", which="both", labelbottom=False)
            ax.set_xlabel("")
        else:
            ax.set_xticks(disp_ticks)
            ax.set_xticklabels([f"{int(g):,}" for g in gen_ticks], fontsize=7)
            ax.set_xlabel(
                "Genomic position (intron-compressed)"
                if mapper.intron_scale < 1.0 else "Genomic position"
            )

    fig.suptitle(gene_id, fontsize=12, fontweight="bold", y=0.995)
    _finalize_fig(fig, show=show, save=save)
    return panel_axes


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_transcripts_for_browser(
    ldata: LongData,
    gene: str,
    transcripts: Optional[Sequence[str]],
) -> list[str]:
    """Mirror :func:`pl._utils.resolve_transcripts_for_gene` without raising
    when the transcript modality is empty — browser's tracks panel is the
    only consumer."""
    from sclr.pl._utils import resolve_transcripts_for_gene
    return resolve_transcripts_for_gene(ldata, gene, transcripts)


def _default_heights(
    panel_list: Sequence[str],
    *,
    n_transcripts: int,
    domains_df: Optional[pd.DataFrame],
) -> dict[str, float]:
    """Per-panel default height (in inches)."""
    return {
        "sashimi": 1.6,
        "coverage": 1.4,
        "apa_peaks": 0.7,
        "tss_peaks": 0.7,
        "tes_peaks": 0.7,
        "editing_dots": 0.6,
        "m6a_dots": 0.6,
        "tracks": max(0.32 * n_transcripts + 0.5, 1.2),
        "protein_domains": max(
            0.25 * (len(domains_df["tx_id"].unique()) if domains_df is not None
                    and "tx_id" in domains_df.columns else 1) + 0.4,
            0.8,
        ),
        "rbp_bed": 0.6,
    }


def _validate_panels_have_data(
    panel_list: Sequence[str],
    *,
    ldata: LongData,
    bam_paths,
    apa_modality: str,
    editing_modality: str,
    m6a_modality: str,
    tss_modality: str,
    tes_modality: str,
    rbp_bed: Optional[Union[str, Path]],
    domains_df: Optional[pd.DataFrame],
) -> None:
    """Raise ValidationError if a requested panel lacks its data dependency.

    No silent skip — the user explicitly asked for this panel, so absence
    should surface as a clear error.
    """
    if "coverage" in panel_list and bam_paths is None:
        raise ValidationError(
            "pl.browser: panel 'coverage' requires bam_paths=. "
            "Pass a BAM path / dict / iterable, or drop the panel from "
            "`panels=`."
        )
    if "sashimi" in panel_list and JUNCTION not in ldata.mod:
        raise ValidationError(
            "pl.browser: panel 'sashimi' requires mod['junction']. Build "
            "it via lr.bam.derive_junction_matrix(ldata, bam_paths) or use "
            "a reader that emits a native junction matrix (e.g. read_sicelore)."
        )
    if "apa_peaks" in panel_list and apa_modality not in ldata.mod:
        raise ValidationError(
            f"pl.browser: panel 'apa_peaks' requires mod[{apa_modality!r}]. "
            "Build it via lr.bam.recover_apa_from_bam(ldata, bam_paths, sites) "
            "or lr.read_scalpel(...)."
        )
    if "tss_peaks" in panel_list and tss_modality not in ldata.mod:
        raise ValidationError(
            f"pl.browser: panel 'tss_peaks' requires mod[{tss_modality!r}]. "
            "Build it via lr.bam.recover_tss_tes_from_bam(ldata, bam_paths, "
            "end='5p')."
        )
    if "tes_peaks" in panel_list and tes_modality not in ldata.mod:
        raise ValidationError(
            f"pl.browser: panel 'tes_peaks' requires mod[{tes_modality!r}]. "
            "Build it via lr.bam.recover_tss_tes_from_bam(ldata, bam_paths, "
            "end='3p')."
        )
    if "editing_dots" in panel_list and editing_modality not in ldata.mod:
        raise ValidationError(
            f"pl.browser: panel 'editing_dots' requires mod[{editing_modality!r}]. "
            "Build it via lr.bam.recover_editing_from_bam(...)."
        )
    if "m6a_dots" in panel_list and m6a_modality not in ldata.mod:
        raise ValidationError(
            f"pl.browser: panel 'm6a_dots' requires mod[{m6a_modality!r}] "
            "(not yet a built-in modality; provide it yourself)."
        )
    if "rbp_bed" in panel_list and rbp_bed is None:
        raise ValidationError(
            "pl.browser: panel 'rbp_bed' requires rbp_bed=<path to BED file>."
        )
    if "protein_domains" in panel_list and domains_df is None:
        raise ValidationError(
            "pl.browser: panel 'protein_domains' requires domains_df=<DataFrame> "
            "(see pl.protein_domains for the schema)."
        )
