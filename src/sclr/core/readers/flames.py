"""``sclr.read_flames``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _find_triplet,
    _gz,
    _wide_to_anndata,
    load_upstream_qc_sidecar,
)


def read_flames(
    path: str | Path,
    *,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read a FLAMES output directory into a :class:`~lrdata.LongData`.

    Expected under ``path``: ``gene_count.csv[.gz]`` (FLAMESv1) or the
    ``gene_count.mtx[.gz]`` triplet (FLAMESv2), the ``oarfish.count.mtx[.gz]``
    / ``oarfish.barcodes.txt`` / ``oarfish.features.txt`` transcript
    triplet, optionally ``isoform_annotated.gtf[.gz]`` and a
    ``barcode_stats.csv`` QC sidecar (joined onto ``gene.obs`` with an
    ``upstream_`` prefix when present).

    Parameters
    ----------
    path
        FLAMES output directory.
    gtf
        Annotation to build the catalog from; defaults to
        ``path/isoform_annotated.gtf[.gz]`` when ``build_catalog=True``.
    build_catalog
        Build a :class:`~lrdata.TranscriptCatalog` from ``gtf`` and attach it.
    catalog
        A pre-built catalog to attach instead (exclusive with ``build_catalog``).
    bam_path, sample_name, sample_col
        BAM provenance, forwarded to :class:`~lrdata.LongData`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities and
    ``obs["raw_barcode"]``.
    """
    path = Path(path)
    csv = _find(path, *_gz("gene_count.csv"))
    if csv is not None:
        gene = _wide_to_anndata(pd.read_csv(csv, index_col=0))
    else:
        gene = _find_triplet(
            path, _gz("gene_count.mtx"),
            ("gene_count.barcodes.txt", "gene_count.barcodes.tsv"),
            ("gene_count.features.txt", "gene_count.features.tsv"),
            what="FLAMES gene_count",
        )
    tx = _find_triplet(
        path, _gz("oarfish.count.mtx"), ("oarfish.barcodes.txt",),
        ("oarfish.features.txt",), what="FLAMES oarfish",
    )
    if build_catalog and gtf is None:
        gtf = _find(path, "isoform_annotated.gtf.gz", "isoform_annotated.gtf")
        if gtf is None:
            msg = f"build_catalog=True but no isoform_annotated.gtf[.gz] under {path}; pass gtf="
            raise FileNotFoundError(msg)
    ld = _build_long_data(
        {"gene": gene, "transcript": tx}, catalog=catalog,
        build_catalog=build_catalog, gtf=gtf, bam_path=bam_path,
        sample_name=sample_name, sample_col=sample_col,
    )
    sidecar = _find(path, *_gz("barcode_stats.csv"))
    if sidecar is not None:
        load_upstream_qc_sidecar(ld, sidecar, sep=",")
    return ld
