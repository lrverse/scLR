"""``sclr.read_wf_single_cell``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _gz,
    _read_mex_dir,
    load_upstream_qc_sidecar,
)


def read_wf_single_cell(
    path: str | Path,
    *,
    alias: str | None = None,
    matrix_type: Literal["processed", "raw"] = "processed",
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read an ONT EPI2ME ``wf-single-cell`` sample directory.

    Expects ``<alias>.{gene,transcript}_<matrix_type>_feature_bc_matrix/``
    MEX directories, either directly under ``path`` or under
    ``path/<alias>/``; a ``read_summary.tsv`` beside them is joined onto
    ``gene.obs`` with an ``upstream_`` prefix.

    Parameters
    ----------
    path
        Workflow output root or one per-sample directory.
    alias
        Sample alias; auto-detected when exactly one sample is present.
    matrix_type
        ``"processed"`` (filtered) or ``"raw"``.
    gtf, build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities.
    """
    path = Path(path)
    if alias is None:
        hits = list(path.glob("*.gene_*_feature_bc_matrix")) or list(
            path.glob("*/*.gene_*_feature_bc_matrix")
        )
        samples = sorted({(h.parent, h.name.split(".gene_")[0]) for h in hits})
        if len(samples) != 1:
            msg = f"found {len(samples)} wf-single-cell sample(s) under {path}; pass alias="
            raise ValueError(msg)
        sample_dir, alias = samples[0]
    else:
        sample_dir = path if (path / f"{alias}.gene_{matrix_type}_feature_bc_matrix").is_dir() else path / alias
    mods = {
        kind: _read_mex_dir(sample_dir / f"{alias}.{kind}_{matrix_type}_feature_bc_matrix")
        for kind in ("gene", "transcript")
    }
    ld = _build_long_data(
        mods, catalog=catalog, build_catalog=build_catalog, gtf=gtf,
        bam_path=bam_path, sample_name=sample_name, sample_col=sample_col,
    )
    sidecar = _find(sample_dir, *_gz("read_summary.tsv"))
    if sidecar is not None:
        load_upstream_qc_sidecar(ld, sidecar, sep="\t")
    return ld
