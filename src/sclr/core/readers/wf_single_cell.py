"""``sclr.read_wf_single_cell``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _gz,
    _read_mex_dir,
    load_upstream_qc_sidecar,
)


def _gene_ids(names: pd.Index, catalog: TranscriptCatalog) -> list[str]:
    """Catalog gene id of each wf-single-cell gene name; a name shared by several genes is kept."""
    ids_by_name = catalog.genes.index.to_series().groupby(catalog.genes["name"].to_numpy()).agg(list)
    missing = names.difference(ids_by_name.index)
    if len(missing):
        msg = (
            f"{len(missing)} of {len(names)} wf-single-cell gene names are not in the catalog "
            f"(e.g. {list(missing[:3])!r}); build it from the GTF wf-single-cell ran with"
        )
        raise ValueError(msg)
    return [ids[0] if len(ids) == 1 else name for name, ids in zip(names, ids_by_name.loc[names], strict=True)]


def read_wf_single_cell(
    path: str | Path,
    *,
    alias: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read an ONT EPI2ME ``wf-single-cell`` sample directory.

    Reads the ``<alias>.{gene,transcript}_raw_feature_bc_matrix/`` MEX
    directories, the UMI counts of the cells wf-single-cell called, either
    directly under ``path`` or under ``path/<alias>/``; the ``processed``
    matrices are filtered and log-normalised, so they are not read. A
    ``read_summary.tsv`` beside them is joined onto ``gene.obs`` with an
    ``upstream_`` prefix.

    wf-single-cell writes a placeholder id in the first ``features.tsv``
    column and the feature in the second: a GTF ``gene_name`` per gene
    row, a ``transcript_id`` per transcript row. Gene rows are re-keyed to
    their catalog gene id, the name kept in ``var["gene_name"]``; a name
    the catalog gives to several genes stays the row's name, because
    wf-single-cell summed those genes into one row. The tagged BAM's
    ``CB`` tag carries no ``-1`` suffix, so ``obs["raw_barcode"]`` drops it.

    Parameters
    ----------
    path
        Workflow output root or one per-sample directory.
    alias
        Sample alias; auto-detected when exactly one sample is present.
    gtf, build_catalog, catalog
        The annotation wf-single-cell ran with, required: its matrices
        carry neither gene ids nor the transcript → gene link. See
        :func:`sclr.read_flames`.
    bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities.

    Raises
    ------
    ValueError
        No catalog is given, or a gene name or transcript id of the
        matrices is not in it.
    """
    if catalog is None and gtf is None:
        msg = "read_wf_single_cell needs the annotation wf-single-cell ran with: pass catalog= or build_catalog=True, gtf="
        raise ValueError(msg)
    path = Path(path)
    if alias is None:
        hits = list(path.glob("*.gene_raw_feature_bc_matrix")) or list(
            path.glob("*/*.gene_raw_feature_bc_matrix")
        )
        samples = sorted({(h.parent, h.name.split(".gene_")[0]) for h in hits})
        if len(samples) != 1:
            msg = f"found {len(samples)} wf-single-cell sample(s) under {path}; pass alias="
            raise ValueError(msg)
        sample_dir, alias = samples[0]
    else:
        sample_dir = path if (path / f"{alias}.gene_raw_feature_bc_matrix").is_dir() else path / alias
    mods = {
        kind: _read_mex_dir(sample_dir / f"{alias}.{kind}_raw_feature_bc_matrix", feature_col=1)
        for kind in ("gene", "transcript")
    }
    ld = _build_long_data(
        mods, catalog=catalog, build_catalog=build_catalog, gtf=gtf,
        bam_path=bam_path, sample_name=sample_name, sample_col=sample_col,
    )
    gene = ld.mod["gene"]
    gene.var["gene_name"] = gene.var_names.to_numpy()
    gene.var_names = _gene_ids(gene.var_names, ld.catalog)
    ld.update()
    ld.obs["raw_barcode"] = [bc.removesuffix("-1") for bc in ld.obs_names]
    sidecar = _find(sample_dir, *_gz("read_summary.tsv"))
    if sidecar is not None:
        load_upstream_qc_sidecar(ld, sidecar, sep="\t")
    return ld
