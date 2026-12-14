"""``sclr.read_sicelore``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _gz,
    _load_qc_sidecar,
    _validate_catalog_args,
    _wide_to_anndata,
)


def _read_simple_matrix(path: Path, prefix: str, kind: str) -> AnnData:
    """Read a 1-index-column SiCeLoRe matrix (``_genematrix.txt`` or ``_juncmatrix.txt``)."""
    file = _find(path, *_gz(f"{prefix}_{kind}matrix.txt"))
    if file is None:
        label = {"gene": "gene", "junc": "junction"}[kind]
        msg = f"sicelore {label} matrix {prefix}_{kind}matrix.txt[.gz] not found under {path}"
        raise FileNotFoundError(msg)
    return _wide_to_anndata(pd.read_csv(file, sep="\t", index_col=0), source=str(file))


def _read_isomatrix(
    path: Path, prefix: str, *, drop_undef: bool, has_catalog: bool,
) -> AnnData:
    """Read SiCeLoRe ``<prefix>_isomatrix.txt[.gz]`` with leading metadata columns.

    SiCeLoRe v2.0/v2.1 writes ``geneId, transcriptId, nbExons, <BC1>, ...``
    (v1 wrote ``geneId, transcriptId, <BC1>, ...``). Unassigned molecules appear
    as one ``undef`` row per gene; ``drop_undef=True`` removes them, while
    ``drop_undef=False`` disambiguates them as ``<geneId>:undef``.
    """
    file = _find(path, *_gz(f"{prefix}_isomatrix.txt"))
    if file is None:
        msg = f"sicelore isoform matrix {prefix}_isomatrix.txt[.gz] not found under {path}"
        raise FileNotFoundError(msg)

    df = pd.read_csv(file, sep="\t")
    leading = list(df.columns[:3])
    if "transcriptId" not in leading or "geneId" not in leading:
        msg = (
            f"{file}: expected SiCeLoRe isomatrix leading columns "
            f"('geneId', 'transcriptId'[, 'nbExons']), got {leading!r}"
        )
        raise ValueError(msg)

    meta_cols = [c for c in ("geneId", "transcriptId", "nbExons") if c in leading]
    meta = df[meta_cols].copy()
    counts_df = df.drop(columns=meta_cols)

    tx_series = meta["transcriptId"].astype(str)
    gene_series = meta["geneId"].astype(str)
    is_undef = tx_series == "undef"
    if drop_undef:
        keep = ~is_undef
        meta = meta.loc[keep].reset_index(drop=True)
        counts_df = counts_df.loc[keep].reset_index(drop=True)
        tx_ids = meta["transcriptId"].astype(str).to_numpy()
        gene_vals = meta["geneId"].astype(str).to_numpy()
    else:
        tx_ids = tx_series.where(~is_undef, gene_series + ":undef").to_numpy()
        gene_vals = gene_series.to_numpy()

    counts_df.index = pd.Index(tx_ids)
    tx = _wide_to_anndata(counts_df, source=str(file))
    if not has_catalog:
        tx.var["gene_id"] = gene_vals
    else:
        tx.var["gene_name"] = gene_vals
    if "nbExons" in meta.columns:
        tx.var["nb_exons"] = pd.to_numeric(meta["nbExons"], errors="coerce").to_numpy()
    return tx


def read_sicelore(
    path: str | Path,
    *,
    prefix: str | None = None,
    load_junctions: bool = True,
    drop_undef: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read a SiCeLoRe v2.0/v2.1 ``IsoformMatrix`` output directory.

    Expects ``<prefix>_genematrix.txt[.gz]``, ``<prefix>_isomatrix.txt[.gz]``
    (leading columns ``geneId``, ``transcriptId`` and optional ``nbExons``),
    and optionally ``<prefix>_juncmatrix.txt[.gz]`` (``<geneId>:<exonEnd>-<exonStart>``
    keys). When ``<prefix>_cellmetrics.txt[.gz]`` is present, it is joined onto
    ``mod["gene"].obs`` with an ``upstream_`` prefix.

    Parameters
    ----------
    path
        SiCeLoRe output directory.
    prefix
        Filename prefix; auto-detected when unique.
    load_junctions
        Also read ``<prefix>_juncmatrix.txt[.gz]`` into ``mod["junction"]``.
    drop_undef
        Drop per-gene unassigned ``undef`` rows from ``isomatrix.txt`` (default
        ``True``); when ``False``, disambiguate them as ``<geneId>:undef``.
    gtf, build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene``, ``transcript`` and (optionally) ``junction``.
    """
    _validate_catalog_args(catalog=catalog, build_catalog=build_catalog, gtf=gtf)
    path = Path(path)
    if prefix is None:
        prefixes = sorted({
            p.name.removesuffix(".gz").removesuffix("_genematrix.txt")
            for p in path.glob("*_genematrix.txt*")
            if p.name.endswith(("_genematrix.txt", "_genematrix.txt.gz"))
        })
        if len(prefixes) != 1:
            msg = f"found {len(prefixes)} sicelore prefix(es) under {path}: {prefixes!r}; pass prefix="
            raise (FileNotFoundError if not prefixes else ValueError)(msg)
        prefix = prefixes[0]

    has_catalog = catalog is not None or build_catalog
    mods = {
        "gene": _read_simple_matrix(path, prefix, "gene"),
        "transcript": _read_isomatrix(path, prefix, drop_undef=drop_undef, has_catalog=has_catalog),
    }
    if load_junctions:
        mods["junction"] = _read_simple_matrix(path, prefix, "junc")
    ld = _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
    )
    sidecar = _find(path, *_gz(f"{prefix}_cellmetrics.txt"))
    if sidecar is not None:
        _load_qc_sidecar(ld, sidecar, sep="\t")
    return ld
