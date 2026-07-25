"""``sclr.read_*`` reader — flames."""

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
    _build_anndata,
    _build_long_data,
    _orient_features_by_cells,
    _read_lines,
    _read_mtx,
)


def _detect_flames_gtf(path: Path) -> Path:
    """Resolve FLAMES's ``isoform_annotated.gtf[.gz]``.

    Raises ``FileNotFoundError`` with a clear remediation hint when absent.
    """
    for name in ("isoform_annotated.gtf.gz", "isoform_annotated.gtf"):
        candidate = path / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"build_catalog=True but no GTF found at {path}/"
        f"isoform_annotated.gtf[.gz]; pass `gtf=` explicitly."
    )


def read_flames(
    path: str | Path,
    *,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
    load_qc_sidecar: bool = True,
) -> LongData:
    """Read a FLAMESv2 output directory into a :class:`LongData`.

    Expected layout (under ``path``)::

        gene_count.csv.gz              # genes (rows) × cells (cols) CSV
        oarfish.count.mtx.gz           # transcripts × cells, Matrix Market
        oarfish.barcodes.txt           # one barcode per line
        oarfish.features.txt           # one transcript ID per line
        isoform_annotated.gtf.gz       # annotated GTF (optional, only used
                                       # when build_catalog=True and gtf=None)
        barcode_stats.csv              # OPTIONAL — per-cell QC sidecar; when
                                       # present its columns are loaded onto
                                       # gene.obs prefixed with ``upstream_``

    Parameters
    ----------
    path
        FLAMES output directory.
    gtf
        Path to the annotated GTF. If None and ``build_catalog`` is True,
        falls back to ``path/isoform_annotated.gtf.gz``.
    build_catalog
        If True, build a :class:`TranscriptCatalog` from the GTF and
        attach it to the returned ``LongData``.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData`. ``catalog`` lets the
        caller pass a pre-built :class:`TranscriptCatalog` (mutually
        exclusive with ``build_catalog`` / ``gtf``). ``bam_path`` /
        ``sample_name`` / ``sample_col`` populate the BAM-provenance
        slots on the LongData. ``sample_meta`` is stashed under
        ``uns["sample_meta"][sample_name]``.
    load_qc_sidecar
        When True (default), look for FLAMES's ``barcode_stats.csv``
        and load its columns onto ``gene.obs`` with ``upstream_``
        prefix. Silent when the file is absent.

    Returns
    -------
    LongData

    Raises
    ------
    FileNotFoundError
        Any required file is missing.
    ValueError
        Cell barcodes from gene and transcript matrices have no overlap,
        or matrix shapes are inconsistent.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"FLAMES output directory not found: {path}")

    # FLAMESv1 emits gene_count.csv[.gz]; FLAMESv2 (oarfish-stack) emits an
    # MTX triplet under gene_count.mtx[.gz] + matching .barcodes.txt /
    # .features.txt. Neither found → raise.
    gene_ad, gene_source = _read_flames_gene_matrix(path)
    mods: dict[str, AnnData] = {"gene": gene_ad}

    mtx = path / "oarfish.count.mtx.gz"
    if not mtx.exists():
        mtx = path / "oarfish.count.mtx"
    bc_path = path / "oarfish.barcodes.txt"
    feat_path = path / "oarfish.features.txt"
    for needed in (mtx, bc_path, feat_path):
        if not needed.exists():
            raise FileNotFoundError(
                f"FLAMES transcript file not found: {needed}. "
                f"scLR requires a transcript matrix; for gene-only analysis "
                f"use scanpy directly on the gene_count.csv."
            )
    barcodes = _read_lines(bc_path)
    features = _read_lines(feat_path)
    raw = _read_mtx(mtx)
    feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
    tx_ad = _build_anndata(feat_by_cell, barcodes, features)
    mods["transcript"] = tx_ad

    gtf_resolved = Path(gtf) if gtf is not None else None
    if build_catalog and gtf_resolved is None:
        gtf_resolved = _detect_flames_gtf(path)

    ld = _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_flames",
    )

    if load_qc_sidecar:
        for cand in ("barcode_stats.csv", "barcode_stats.csv.gz"):
            sidecar = path / cand
            if sidecar.exists():
                load_upstream_qc_sidecar(ld, sidecar, schema="flames")
                break

    return ld


def _read_flames_gene_matrix(path: Path) -> tuple[AnnData, str]:
    """Auto-detect the FLAMES gene-count format (CSV vs MTX triplet).

    Returns the gene AnnData plus the format string ("csv" / "mtx") for
    provenance bookkeeping. Raises :class:`FileNotFoundError` only after
    BOTH formats have been ruled out.
    """
    for name in ("gene_count.csv.gz", "gene_count.csv"):
        candidate = path / name
        if candidate.exists():
            df = pd.read_csv(candidate, index_col=0)
            ad = AnnData(
                X=sp.csr_matrix(df.T.values.astype(np.float32)),
                obs=pd.DataFrame(index=pd.Index(list(df.columns), name=None)),
                var=pd.DataFrame(index=pd.Index(list(df.index), name=None)),
            )
            return ad, "csv"
    for mtx_name in ("gene_count.mtx.gz", "gene_count.mtx"):
        mtx = path / mtx_name
        if not mtx.exists():
            continue
        bc = next(
            (path / n for n in ("gene_count.barcodes.txt", "gene_count.barcodes.tsv")
             if (path / n).exists()),
            None,
        )
        feat = next(
            (path / n for n in ("gene_count.features.txt", "gene_count.features.tsv")
             if (path / n).exists()),
            None,
        )
        if bc is None or feat is None:
            raise FileNotFoundError(
                f"FLAMES gene_count.mtx[.gz] found at {mtx} but the matching "
                f"gene_count.barcodes.{{txt,tsv}} / gene_count.features.{{txt,tsv}} "
                f"are absent. FLAMESv2 should emit all three; check the upstream run."
            )
        barcodes = _read_lines(bc)
        features = _read_lines(feat)
        raw = _read_mtx(mtx)
        feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
        return _build_anndata(feat_by_cell, barcodes, features), "mtx"
    raise FileNotFoundError(
        f"FLAMES gene matrix not found under {path}. Looked for "
        f"gene_count.csv[.gz] (FLAMESv1) and gene_count.mtx[.gz] + "
        f"gene_count.barcodes.txt + gene_count.features.txt (FLAMESv2)."
    )
