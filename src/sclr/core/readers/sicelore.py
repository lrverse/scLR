"""``sclr.read_*`` reader — sicelore."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog
from sclr.core._reader_utils import load_upstream_qc_sidecar
from sclr.core._reader_utils import (
    _build_long_data,
)


_SICELORE_LABELS: dict[str, str] = {
    "genematrix": "gene matrix",
    "isomatrix": "isoform matrix",
    "juncmatrix": "junction matrix",
}


def read_sicelore(
    path: str | Path,
    *,
    prefix: str | None = None,
    load_junctions: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
    load_qc_sidecar: bool = True,
) -> LongData:
    """Read a sicelore v2 IsoformMatrix output directory.

    Expected files (under ``path``)::

        <prefix>_genematrix.txt   — gene × cell matrix
        <prefix>_isomatrix.txt    — transcript × cell matrix
        <prefix>_juncmatrix.txt   — junction × cell matrix (optional;
                                    skipped when load_junctions=False)

    All files are plain TSV with the feature ID in the first column and
    cell barcodes as the remaining column headers.

    Parameters
    ----------
    path
        The sicelore output **directory**; must exist.
    prefix
        Filename prefix shared by the three matrices. ``None``
        auto-detects it from the directory contents.
    load_junctions
        Read ``<prefix>_juncmatrix.txt`` into a ``junction`` modality.
        Turn it off to skip a large file you do not need.
    gtf, build_catalog
        Build a :class:`~lrdata.TranscriptCatalog` from this GTF.
        Required for anything catalog-driven downstream (PSI, tracks,
        SQANTI classification).
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData` per the scLR Reader
        Contract; see :func:`read_flames` for full semantics.
    load_qc_sidecar
        Pick up sicelore's per-read QC sidecar when present and merge
        it into ``obs``. Absent sidecars are not an error.

    Notes
    -----
    sicelore is the only pipeline in this reader set that emits a
    **cell × junction** matrix natively. When ``load_junctions=True`` and
    the file is present, the returned :class:`LongData` includes a
    populated ``junction`` modality.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"sicelore directory not found: {path}")

    if prefix is None:
        prefix = _autodetect_sicelore_prefix(path)

    gene_file = _resolve_sicelore_file(path, prefix, "genematrix")
    gene_df = _read_sicelore_table(gene_file)
    gene_ad = _from_wide_table(gene_df)
    mods: dict[str, AnnData] = {"gene": gene_ad}

    iso_file = _resolve_sicelore_file(path, prefix, "isomatrix")
    iso_df = _read_sicelore_table(iso_file)
    mods["transcript"] = _from_wide_table(iso_df)

    if load_junctions:
        jc_file = _resolve_sicelore_file(path, prefix, "juncmatrix")
        jc_df = _read_sicelore_table(jc_file)
        mods["junction"] = _from_wide_table(jc_df)

    gtf_resolved = Path(gtf) if gtf is not None else None

    ld = _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_sicelore",
    )

    if load_qc_sidecar:
        for cand in ("BC_metrics.txt", "BC_metrics.txt.gz", f"{prefix}_BC_metrics.txt"):
            sc = path / cand
            if sc.exists():
                load_upstream_qc_sidecar(ld, sc, schema="sicelore")
                break

    return ld


def _resolve_sicelore_file(path: Path, prefix: str, suffix: str) -> Path:
    """Find ``<prefix>_<suffix>.txt`` or ``.txt.gz``.

    sicelore v2 emits plain ``.txt``; some pipelines gzip after the fact
    to save space. Either is acceptable.
    """
    for ext in (".txt", ".txt.gz"):
        p = path / f"{prefix}_{suffix}{ext}"
        if p.exists():
            return p
    label = _SICELORE_LABELS.get(suffix, suffix)
    hint = " (Pass load_junctions=False to skip.)" if suffix == "juncmatrix" else ""
    raise FileNotFoundError(
        f"sicelore {label} not found under {path}: looked for "
        f"{prefix}_{suffix}.txt and .txt.gz.{hint}"
    )


def _read_sicelore_table(file: Path) -> pd.DataFrame:
    """Read a sicelore wide TSV, transparently handling ``.gz`` compression."""
    if str(file).endswith(".gz"):
        return pd.read_csv(file, sep="\t", index_col=0, compression="gzip")
    return pd.read_csv(file, sep="\t", index_col=0)


def _autodetect_sicelore_prefix(path: Path) -> str:
    plain = list(path.glob("*_genematrix.txt"))
    gz = list(path.glob("*_genematrix.txt.gz"))
    candidates = plain + gz
    if not candidates:
        raise FileNotFoundError(
            f"could not autodetect sicelore prefix in {path}: no "
            f"*_genematrix.txt[.gz] files found."
        )
    if len(candidates) > 1:
        prefixes = sorted({
            p.name.replace("_genematrix.txt.gz", "").replace("_genematrix.txt", "")
            for p in candidates
        })
        if len(prefixes) > 1:
            raise ValueError(
                f"multiple sicelore prefixes in {path}: {prefixes!r}. "
                f"Pass prefix= explicitly."
            )
    return (
        candidates[0]
        .name.replace("_genematrix.txt.gz", "")
        .replace("_genematrix.txt", "")
    )


def _from_wide_table(df: pd.DataFrame) -> AnnData:
    """Convert a feature × cell wide table (DataFrame) to a cells × features AnnData."""
    return AnnData(
        X=sp.csr_matrix(df.T.values.astype(np.float32)),
        obs=pd.DataFrame(index=pd.Index(list(df.columns), name=None)),
        var=pd.DataFrame(index=pd.Index(list(df.index), name=None)),
    )
