"""``sclr.read_wf_single_cell``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _check_unique_names,
    _find,
    _gz,
    _load_qc_sidecar,
    _read_mex_dir,
    _validate_catalog_args,
)


def _gene_ids(names: pd.Index, catalog: TranscriptCatalog) -> tuple[list[str], np.ndarray]:
    """Map wf-single-cell gene names to catalog gene ids; ambiguous names stay as symbols."""
    ids_by_name = catalog.genes.index.to_series().groupby(catalog.genes["name"].to_numpy()).agg(list)
    missing = names.difference(ids_by_name.index)
    if len(missing):
        msg = (
            f"{len(missing)} of {len(names)} wf-single-cell gene names are not in the catalog "
            f"(e.g. {list(missing[:3])!r}); build it from the GTF wf-single-cell ran with"
        )
        raise ValueError(msg)
    mapped: list[str] = []
    ambiguous = np.zeros(len(names), dtype=bool)
    for i, (name, ids) in enumerate(zip(names, ids_by_name.loc[names], strict=True)):
        if len(ids) == 1:
            mapped.append(str(ids[0]))
        else:
            mapped.append(str(name))
            ambiguous[i] = True
    return mapped, ambiguous


def _resolve_sample_dir(
    path: Path, alias: str | None, bin_size: str | None,
) -> tuple[Path, str | None, str]:
    """Locate ``(sample_dir, file_prefix, bin_suffix)`` for v2.4+ prefixed and v2.3 unprefixed MEX."""
    suffix = f"_{bin_size}" if bin_size is not None else ""
    tail = f"gene_raw_feature_bc_matrix{suffix}"

    if alias is not None:
        for cand_dir in (path, path / alias):
            if (cand_dir / f"{alias}.{tail}").is_dir():
                return cand_dir, f"{alias}.", suffix
            if (cand_dir / tail).is_dir():
                return cand_dir, "", suffix
        msg = f"wf-single-cell MEX directory {alias}.{tail} (or {tail}) not found under {path}"
        raise FileNotFoundError(msg)

    hits: list[tuple[Path, str]] = []
    search_dirs = [path, *sorted(p for p in path.iterdir() if p.is_dir())] if path.is_dir() else []
    for d in search_dirs:
        if (d / tail).is_dir():
            hits.append((d, ""))
        for sub in sorted(d.glob(f"*.{tail}")):
            if sub.is_dir():
                hits.append((d, f"{sub.name.removesuffix(f'.{tail}')}."))

    hits = sorted(set(hits))
    if not hits:
        msg = f"found 0 wf-single-cell sample(s) (*{tail}) under {path}; pass alias="
        raise FileNotFoundError(msg)
    if len(hits) > 1:
        labels = [f"{d.name}/{p.rstrip('.') or '<unprefixed>'}" for d, p in hits]
        msg = f"found {len(hits)} wf-single-cell samples under {path}: {labels!r}; pass alias="
        raise ValueError(msg)
    sample_dir, file_prefix = hits[0]
    return sample_dir, file_prefix, suffix


def read_wf_single_cell(
    path: str | Path,
    *,
    alias: str | None = None,
    bin_size: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read an ONT EPI2ME ``wf-single-cell`` (v2.3–v3.x) sample directory.

    Reads ``[<alias>.]{gene,transcript}_raw_feature_bc_matrix[_<bin_size>]/``
    either directly under ``path`` or under ``path/<alias>/``; ``processed``
    matrices are filtered and log-normalised and are not read. An upstream
    per-cell mito QC sidecar (``<alias>.gene_expression_mito_per_cell.tsv[.gz]``
    in v2.4+ or ``gene_expression.mito-per-cell.tsv[.gz]`` in v2.3) is joined
    onto ``gene.obs`` via ``obs["raw_barcode"]`` when present.

    ``wf-single-cell`` puts placeholder ``unknown_NNNNN`` ids in column 0 of
    ``features.tsv`` and the feature in column 1 (GTF ``gene_name`` for genes,
    ``transcript_id`` for transcripts). Gene rows are re-keyed to their unique
    catalog gene id while preserving ``var["gene_name"]``; names shared by
    multiple catalog genes stay as symbols with ``var["ambiguous_gene_name"] = True``.
    Tagged BAM ``CB`` tags carry no ``-1`` suffix, so ``obs["raw_barcode"]`` drops it.

    Parameters
    ----------
    path
        Workflow output root or per-sample directory.
    alias
        Sample alias; auto-detected when unique.
    bin_size
        Optional Visium HD bin suffix for wf-single-cell ≥ v3.2 (e.g. ``"8um"``, ``"2um"``).
    gtf, build_catalog, catalog
        The annotation wf-single-cell ran with (required).
    bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities.
    """
    if catalog is None and gtf is None and not build_catalog:
        msg = (
            "read_wf_single_cell needs the annotation wf-single-cell ran with: "
            "pass catalog= or build_catalog=True, gtf="
        )
        raise ValueError(msg)
    _validate_catalog_args(catalog=catalog, build_catalog=build_catalog, gtf=gtf)

    sample_dir, file_prefix, suffix = _resolve_sample_dir(Path(path), alias, bin_size)
    mods = {
        kind: _read_mex_dir(
            sample_dir / f"{file_prefix}{kind}_raw_feature_bc_matrix{suffix}",
            feature_col=1,
            orientation="features_by_cells",
        )
        for kind in ("gene", "transcript")
    }
    ld = _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
    )
    gene = ld.mod["gene"]
    orig_names = gene.var_names.copy()
    mapped_ids, ambiguous = _gene_ids(orig_names, ld.catalog)
    new_index = pd.Index(mapped_ids)
    _check_unique_names(new_index, axis="var", source="wf-single-cell gene var_names")
    gene.var["gene_name"] = orig_names.to_numpy()
    gene.var["ambiguous_gene_name"] = ambiguous
    gene.var_names = new_index
    ld.update()
    ld.obs["raw_barcode"] = [bc.removesuffix("-1") for bc in ld.obs_names]

    mito_candidates = (
        _gz(f"{file_prefix}gene_expression_mito_per_cell.tsv")
        if file_prefix
        else _gz("gene_expression.mito-per-cell.tsv", "gene_expression_mito_per_cell.tsv")
    )
    sidecar = _find(sample_dir, *mito_candidates)
    if sidecar is not None:
        _load_qc_sidecar(ld, sidecar, sep="\t", key_on="raw_barcode")
    return ld
