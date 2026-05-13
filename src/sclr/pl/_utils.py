"""Shared helpers for :mod:`sclr.pl`.

``matplotlib`` and ``seaborn`` are hard dependencies (see ``pyproject.toml``);
no lazy-import dance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._constants import TRANSCRIPT
from sclr._exceptions import CatalogError, ModalityMissingError, ValidationError
from sclr.core.longdata import LongData


def _finalize_ax(
    ax: Axes,
    *,
    show: bool,
    save: Union[str, Path, None],
) -> Axes:
    """Apply save= / show= side effects and return the axes."""
    if save is not None:
        ax.figure.savefig(str(save), bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    return ax


def _finalize_fig(
    fig: Figure,
    *,
    show: bool,
    save: Union[str, Path, None],
) -> Figure:
    if save is not None:
        fig.savefig(str(save), bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    return fig


def resolve_transcripts_for_gene(
    ldata: LongData,
    gene: str,
    transcripts: Optional[Sequence[str]],
) -> list[str]:
    """Resolve which transcripts to draw for ``gene``.

    If ``transcripts`` is given, validate and pass through. Otherwise pick
    from the catalog (preferred) or from ``mod["transcript"].var['gene_id']``.

    Order matters for visual reproducibility — we sort the result.
    """
    if transcripts is not None:
        tx_list = list(transcripts)
        if not tx_list:
            raise ValidationError(
                f"pl.tracks: explicit transcripts list is empty for gene {gene!r}."
            )
        return tx_list

    # Prefer catalog
    if ldata.has_catalog:
        cat = ldata.catalog
        if gene not in cat.genes.index:
            raise ValidationError(
                f"pl.tracks: gene {gene!r} not in catalog.genes."
            )
        tx_list = sorted(
            cat.transcripts.index[cat.transcripts["gene_id"] == gene].tolist()
        )
        if not tx_list:
            raise ValidationError(
                f"pl.tracks: catalog has gene {gene!r} but no transcripts "
                f"reference it."
            )
        return tx_list

    # Fall back to transcript modality
    if not ldata.has_transcripts:
        raise CatalogError(
            f"pl.tracks: no catalog and no transcript modality — cannot "
            f"resolve transcripts for gene {gene!r}."
        )
    tx_ad = ldata.tx
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "pl.tracks: transcript modality lacks var['gene_id']; either "
            "attach a catalog or populate the column."
        )
    tx_list = sorted(
        tx_ad.var.index[tx_ad.var["gene_id"] == gene].tolist()
    )
    if not tx_list:
        raise ValidationError(
            f"pl.tracks: no transcripts in mod['transcript'] reference gene "
            f"{gene!r}."
        )
    return tx_list


def require_catalog(ldata: LongData, caller: str) -> None:
    """Raise CatalogError if the catalog is missing — for tracks-using plots."""
    if not ldata.has_catalog:
        raise CatalogError(
            f"pl.{caller} needs ldata.catalog to resolve exon coordinates; "
            f"attach one via `ldata.catalog = TranscriptCatalog.from_gtf(...)`."
        )


def require_transcript_modality(ldata: LongData, caller: str) -> None:
    """Raise ModalityMissingError when the transcript modality is needed."""
    ldata.require(TRANSCRIPT, _caller=f"pl.{caller}")


def get_groupby_values(ldata: LongData, groupby: str) -> pd.Series:
    """Fetch ``ldata.gene.obs[groupby]`` with a friendly error if absent."""
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"groupby={groupby!r} not in ldata.gene.obs.columns; available: "
            f"{list(ldata.gene.obs.columns)[:8]}..."
        )
    return ldata.gene.obs[groupby]
