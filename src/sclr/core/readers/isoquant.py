"""``sclr.read_*`` reader — isoquant."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog
from sclr.core._reader_utils import (
    _autodetect_isoquant_prefix,
    _build_long_data,
    _load_isoquant_kind,
)


def read_isoquant(
    path: str | Path,
    *,
    prefix: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Read IsoQuant single-cell output (linear TSV OR MTX triplet).

    Expected layouts (under ``path``)::

        # Default (≤ 100 groups): 3-column linear TSV
        <prefix>.gene_grouped_counts.linear.tsv[.gz]
        <prefix>.transcript_grouped_counts.linear.tsv[.gz]

        # Optional MTX triplet (when --counts_format mtx is used, or
        # when more than 100 groups force MTX):
        <prefix>.gene_grouped_counts.matrix.mtx[.gz]
        <prefix>.gene_grouped_counts.features.tsv[.gz]
        <prefix>.gene_grouped_counts.barcodes.tsv[.gz]
        <prefix>.transcript_grouped_counts.matrix.mtx[.gz]
        <prefix>.transcript_grouped_counts.features.tsv[.gz]
        <prefix>.transcript_grouped_counts.barcodes.tsv[.gz]

    The reader **prefers** linear TSV when present (IsoQuant's default
    output), and **falls back** to MTX automatically. Both formats
    survive auto-detection of the sample prefix.

    Parameters
    ----------
    path
        IsoQuant output directory.
    prefix
        Sample prefix. If None, auto-detected by looking at either
        ``*.gene_grouped_counts.linear.tsv[.gz]`` or
        ``*.gene_grouped_counts.matrix.mtx[.gz]``.
    gtf, build_catalog
        See :func:`read_flames`. IsoQuant does not ship a GTF in the
        output directory; pass it explicitly via ``gtf=``.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData` per the scLR Reader
        Contract; see :func:`read_flames` for full semantics.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"IsoQuant output directory not found: {path}")

    if prefix is None:
        prefix = _autodetect_isoquant_prefix(path)

    gene_ad = _load_isoquant_kind(path, prefix, "gene")
    mods: dict[str, AnnData] = {"gene": gene_ad}
    tx_ad = _load_isoquant_kind(path, prefix, "transcript")
    mods["transcript"] = tx_ad

    gtf_resolved = Path(gtf) if gtf is not None else None

    return _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_isoquant",
    )
