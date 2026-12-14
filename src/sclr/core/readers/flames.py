"""``sclr.read_flames``."""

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
    _validate_catalog_args,
    _wide_to_anndata,
)
from sclr.core.readers.oarfish import read_oarfish


def _load_flames_gene(path: Path, gprefix: str) -> AnnData | None:
    """Load FLAMES gene counts (v2 MTX triplet or v2 CSV), or ``None`` if absent."""
    if _find(path, *_gz(f"{gprefix}gene_count.mtx")) is not None:
        return _find_triplet(
            path,
            _gz(f"{gprefix}gene_count.mtx"),
            _gz(
                f"{gprefix}gene_count_barcodes.tsv",
                f"{gprefix}gene_count.barcodes.tsv",
                f"{gprefix}gene_count.barcodes.txt",
            ),
            _gz(
                f"{gprefix}gene_count_features.tsv",
                f"{gprefix}gene_count.features.tsv",
                f"{gprefix}gene_count.features.txt",
            ),
            what="FLAMES gene_count",
            orientation="features_by_cells",
        )
    csv = _find(path, *_gz(f"{gprefix}gene_count.csv"))
    if csv is not None:
        # FLAMES BioC 3.21-3.22 leaves missing chromosome-chunk barcodes empty in gene_count.csv.
        return _wide_to_anndata(pd.read_csv(csv, index_col=0), source=str(csv), fillna=True)
    return None


def _load_flames_transcript(path: Path, gprefix: str, oprefix: str) -> tuple[AnnData, bool]:
    """Load FLAMES transcript counts (oarfish triplet or native CSV) and flag whether oarfish was used."""
    if _find(path, *_gz(f"{oprefix}.count.mtx")) is not None:
        tx = read_oarfish(path, prefix=oprefix)
        tx.obs = tx.obs.drop(columns=["raw_barcode"], errors="ignore")
        return tx, True

    tx_csv = _find(path, *_gz(f"{gprefix}transcript_count.csv"))
    if tx_csv is not None:
        df = pd.read_csv(tx_csv, index_col=0)
        gene_ids = df.pop("gene_id").astype(str).to_numpy() if "gene_id" in df.columns else None
        tx = _wide_to_anndata(df, source=str(tx_csv), fillna=True)
        if gene_ids is not None:
            tx.var["gene_id"] = gene_ids
        return tx, False

    msg = (
        f"no FLAMES transcript counts under {path}: expected {oprefix}.count.mtx[.gz] "
        f"or {gprefix}transcript_count.csv[.gz]"
    )
    raise FileNotFoundError(msg)


def read_flames(
    path: str | Path,
    *,
    sample: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read a FLAMES v1/v2 output directory into a :class:`~lrdata.LongData`.

    Supports all standard FLAMES count layouts:

    - Gene counts: FLAMESv2 MTX triplet (``[sample_]gene_count.mtx[.gz]``,
      ``_barcodes.tsv``, ``_features.tsv``) or CSV (``[sample_]gene_count.csv[.gz]``).
    - Transcript counts: Oarfish triplet (``oarfish.count.mtx[.gz]`` or
      ``<sample>.count.mtx[.gz]``) or native FLAMES ``[sample_]transcript_count.csv[.gz]``
      (preserving its ``gene_id`` column on ``mod["transcript"].var["gene_id"]``).
      FLAMESv1 runs that produce only ``transcript_count.csv.gz`` load as a
      transcript-only container; run :func:`sclr.pp.aggregate_to_gene` if a gene
      modality is needed.

    Parameters
    ----------
    path
        FLAMES output directory.
    sample
        Optional multi-sample prefix (selects ``<sample>_gene_count.*``,
        ``<sample>.count.mtx`` / ``<sample>_transcript_count.csv[.gz]``).
    gtf
        Annotation to build the catalog from; when ``build_catalog=True`` and
        omitted, looks for ``isoform_annotated.gtf[.gz]``,
        ``isoform_annotated.filtered.gff3[.gz]`` or ``isoform_annotated.gff3[.gz]``.
    build_catalog
        Build a :class:`~lrdata.TranscriptCatalog` from ``gtf`` and attach it.
    catalog
        Pre-built catalog to attach instead (exclusive with ``build_catalog``).
    bam_path, sample_name, sample_col
        BAM provenance, forwarded to :class:`~lrdata.LongData`.

    Returns
    -------
    LongData with ``gene`` (when present) and ``transcript`` modalities and
    ``obs["raw_barcode"]``.
    """
    _validate_catalog_args(catalog=catalog, build_catalog=build_catalog, gtf=gtf, allow_auto_gtf=True)
    path = Path(path)
    gprefix = f"{sample}_" if sample is not None else ""
    oprefix = sample if sample is not None else "oarfish"

    if build_catalog and gtf is None:
        gtf = _find(
            path,
            *_gz("isoform_annotated.gtf", "isoform_annotated.filtered.gff3", "isoform_annotated.gff3"),
        )
        if gtf is None:
            msg = (
                f"build_catalog=True but no isoform_annotated.gtf[.gz] or .gff3[.gz] "
                f"found under {path}; pass gtf="
            )
            raise FileNotFoundError(msg)

    tx, used_oarfish = _load_flames_transcript(path, gprefix, oprefix)
    gene = _load_flames_gene(path, gprefix)
    if gene is None and used_oarfish:
        msg = (
            f"FLAMES gene counts ({gprefix}gene_count.mtx[.gz] or "
            f"{gprefix}gene_count.csv[.gz]) not found under {path}"
        )
        raise FileNotFoundError(msg)

    mods = {"gene": gene, "transcript": tx} if gene is not None else {"transcript": tx}
    return _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
    )
