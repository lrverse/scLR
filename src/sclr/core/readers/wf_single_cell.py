"""``sclr.read_*`` reader — wf single cell."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Literal, Mapping
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog
from sclr.core._reader_utils import load_upstream_qc_sidecar
from sclr.core._reader_utils import (
    _build_long_data,
    _read_mex_dir,
)


def read_wf_single_cell(
    path: str | Path,
    *,
    alias: str | None = None,
    matrix_type: Literal["processed", "raw"] = "processed",
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
    load_qc_sidecar: bool = True,
) -> LongData:
    """Read an ONT EPI2ME ``wf-single-cell`` per-sample output directory.

    Expected layout (under ``path/<alias>/``)::

        <alias>.gene_{matrix_type}_feature_bc_matrix/
            matrix.mtx.gz
            barcodes.tsv.gz
            features.tsv.gz
        <alias>.transcript_{matrix_type}_feature_bc_matrix/
            matrix.mtx.gz
            barcodes.tsv.gz
            features.tsv.gz

    Parameters
    ----------
    path
        Workflow output root (containing per-sample subdirs) or a single
        per-sample subdir directly.
    alias
        Sample alias. If None and ``path`` already points at a per-sample
        subdir, ``path.name`` is used; otherwise it's auto-detected if a
        single sample is present.
    matrix_type
        ``"processed"`` (filtered) or ``"raw"``. Default "processed".
    gtf, build_catalog
        See :func:`read_flames`.
    load_qc_sidecar
        Merge the workflow's ``read_summary.tsv`` into ``obs`` when it
        sits beside the matrices. A missing sidecar is not an error.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData` per the scLR Reader
        Contract; see :func:`read_flames` for full semantics.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"wf-single-cell directory not found: {path}")

    if alias is None:
        gene_dirs = list(path.glob("*.gene_*_feature_bc_matrix"))
        if gene_dirs:
            sample_dir = path
            alias = gene_dirs[0].name.split(".gene_")[0]
        else:
            sub_dirs = [
                d for d in path.iterdir()
                if d.is_dir() and list(d.glob("*.gene_*_feature_bc_matrix"))
            ]
            if len(sub_dirs) != 1:
                raise ValueError(
                    f"could not autodetect alias under {path}: found "
                    f"{len(sub_dirs)} candidate sample directories. Pass "
                    f"alias= explicitly."
                )
            sample_dir = sub_dirs[0]
            alias = sample_dir.name
    else:
        sample_dir = path if (path / f"{alias}.gene_{matrix_type}_feature_bc_matrix").is_dir() else path / alias
        if not sample_dir.is_dir():
            raise FileNotFoundError(f"sample directory not found: {sample_dir}")

    gene_dir = sample_dir / f"{alias}.gene_{matrix_type}_feature_bc_matrix"
    gene_ad = _read_mex_dir(gene_dir)
    mods: dict[str, AnnData] = {"gene": gene_ad}

    tx_dir = sample_dir / f"{alias}.transcript_{matrix_type}_feature_bc_matrix"
    tx_ad = _read_mex_dir(tx_dir)
    mods["transcript"] = tx_ad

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
        reader_name="read_wf_single_cell",
    )

    if load_qc_sidecar:
        for cand in ("read_summary.tsv", "read_summary.tsv.gz"):
            sc = sample_dir / cand
            if sc.exists():
                load_upstream_qc_sidecar(ld, sc, schema="wf")
                break

    return ld
