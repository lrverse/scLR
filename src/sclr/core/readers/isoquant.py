"""``sclr.read_isoquant``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _find_triplet,
    _gz,
    _long_to_anndata,
)


def _autodetect_prefix(path: Path) -> str:
    prefixes = sorted({
        p.name.split(".gene_grouped_counts.")[0]
        for p in path.glob("*.gene_grouped_counts.*")
    })
    if not prefixes:
        msg = f"no *.gene_grouped_counts.* files under {path}"
        raise FileNotFoundError(msg)
    if len(prefixes) > 1:
        msg = f"multiple IsoQuant prefixes under {path}: {prefixes!r}; pass prefix="
        raise ValueError(msg)
    return prefixes[0]


def _load_kind(path: Path, prefix: str, kind: str) -> AnnData:
    """One grouped-counts table: linear TSV when present, else the MTX triplet."""
    base = f"{prefix}.{kind}_grouped_counts"
    tsv = _find(path, *_gz(f"{base}.linear.tsv"))
    if tsv is not None:
        df = pd.read_csv(tsv, sep="\t")
        df.columns = ["feature_id", "group_id", "count"]
        return _long_to_anndata(
            df, cell_col="group_id", feature_col="feature_id", count_col="count",
        )
    return _find_triplet(
        path, _gz(f"{base}.matrix.mtx"), _gz(f"{base}.barcodes.tsv"),
        _gz(f"{base}.features.tsv"), what=f"IsoQuant {kind}",
    )


def read_isoquant(
    path: str | Path,
    *,
    prefix: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read IsoQuant single-cell output (linear TSV or MTX triplet).

    Expects ``<prefix>.{gene,transcript}_grouped_counts.linear.tsv[.gz]``
    or the matching ``.matrix.mtx`` / ``.features.tsv`` / ``.barcodes.tsv``
    triplets under ``path``.

    Parameters
    ----------
    path
        IsoQuant output directory.
    prefix
        Sample prefix; auto-detected when exactly one is present.
    gtf, build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities.
    """
    path = Path(path)
    prefix = prefix or _autodetect_prefix(path)
    return _build_long_data(
        {"gene": _load_kind(path, prefix, "gene"),
         "transcript": _load_kind(path, prefix, "transcript")},
        catalog=catalog, build_catalog=build_catalog, gtf=gtf,
        bam_path=bam_path, sample_name=sample_name, sample_col=sample_col,
    )
