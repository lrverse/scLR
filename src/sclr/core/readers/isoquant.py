"""``sclr.read_isoquant``."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _find_triplet,
    _gz,
    _long_to_anndata,
    _validate_catalog_args,
    _wide_to_anndata,
)

_COUNT_RE = re.compile(
    r"^(.+)\.(discovered_gene|gene)_grouped(?:_(.+))?_counts\.(?:matrix\.mtx|linear\.tsv|tsv)(?:\.gz)?$"
)


def _resolve_source(
    path: Path,
    *,
    prefix: str | None,
    strategy: str | None,
    discovered: bool,
) -> tuple[Path, str, str | None, str]:
    """Locate ``(sample_dir, prefix, strategy, gene_kind)`` in ``path`` or ``path/*/``."""
    dirs = [path, *sorted(p for p in path.iterdir() if p.is_dir())] if path.is_dir() else []
    allowed_kinds = {"discovered_gene", "gene"} if discovered else {"gene"}

    found: dict[tuple[Path, str, str | None], set[str]] = {}
    for d in dirs:
        for entry in d.iterdir():
            if not entry.is_file():
                continue
            m = _COUNT_RE.match(entry.name)
            if m is None:
                continue
            cand_prefix, cand_kind, cand_strategy = m.group(1), m.group(2), m.group(3)
            if cand_kind not in allowed_kinds:
                continue
            if prefix is not None and cand_prefix != prefix:
                continue
            if strategy is not None and cand_strategy != strategy:
                continue
            found.setdefault((d, cand_prefix, cand_strategy), set()).add(cand_kind)

    if not found:
        msg = (
            f"no IsoQuant grouped gene count files found under {path} "
            f"(prefix={prefix!r}, strategy={strategy!r}, discovered={discovered})"
        )
        raise FileNotFoundError(msg)
    if len(found) > 1:
        choices = sorted(
            f"{d.name}/{p}" + (f" [strategy={s}]" if s else "")
            for d, p, s in found
        )
        msg = (
            f"multiple IsoQuant datasets under {path}: {choices!r}; "
            "pass prefix= and/or strategy="
        )
        raise ValueError(msg)

    (sample_dir, resolved_prefix, resolved_strategy), kinds = next(iter(found.items()))
    gene_kind = "discovered_gene" if (discovered and "discovered_gene" in kinds) else "gene"
    return sample_dir, resolved_prefix, resolved_strategy, gene_kind


def _load_kind(sample_dir: Path, prefix: str, kind: str, strategy: str | None) -> AnnData:
    """Read one grouped-counts table: prefer MTX triplet, else linear TSV, else wide TSV."""
    base = f"{prefix}.{kind}_grouped_{strategy}_counts" if strategy else f"{prefix}.{kind}_grouped_counts"
    if _find(sample_dir, *_gz(f"{base}.matrix.mtx")) is not None:
        return _find_triplet(
            sample_dir,
            _gz(f"{base}.matrix.mtx"),
            _gz(f"{base}.barcodes.tsv"),
            _gz(f"{base}.features.tsv"),
            what=f"IsoQuant {kind}",
            orientation="features_by_cells",
        )
    linear = _find(sample_dir, *_gz(f"{base}.linear.tsv"))
    if linear is not None:
        df = pd.read_csv(
            linear,
            sep="\t",
            keep_default_na=False,
            dtype={0: str, 1: str, 2: np.float32},
        )
        if df.shape[1] != 3:
            msg = f"{linear}: expected 3 columns (feature_id, group_id, count), got {df.shape[1]}"
            raise ValueError(msg)
        df.columns = ["feature_id", "group_id", "count"]
        return _long_to_anndata(
            df,
            cell_col="group_id",
            feature_col="feature_id",
            count_col="count",
            source=str(linear),
        )
    wide = _find(sample_dir, *_gz(f"{base}.tsv"))
    if wide is not None:
        df = pd.read_csv(wide, sep="\t", index_col=0)
        return _wide_to_anndata(df, source=str(wide))
    msg = (
        f"IsoQuant {kind} grouped counts ({base}.{{matrix.mtx,linear.tsv,tsv}}[.gz]) "
        f"not found under {sample_dir}"
    )
    raise FileNotFoundError(msg)


def read_isoquant(
    path: str | Path,
    *,
    prefix: str | None = None,
    strategy: str | None = None,
    discovered: bool = False,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read IsoQuant single-cell grouped counts (v3.7–v4.x, MTX / linear TSV / wide TSV).

    Supports both IsoQuant's output root (``<path>/<prefix>/``) and a direct
    sample directory (``<path>/``), as well as both v3.11+/v4.x strategy-tagged
    filenames (``<prefix>.{gene,transcript}_grouped_<strategy>_counts.*``) and
    v3.7–v3.10 filenames (``<prefix>.{gene,transcript}_grouped_counts.*``).
    Prefers the sparse ``.matrix.mtx`` triplet when present, falling back to
    ``.linear.tsv`` (with ``keep_default_na=False`` so IsoQuant's ``'NA'``
    unassigned group is not corrupted to ``'nan'``) or wide ``.tsv``.

    Parameters
    ----------
    path
        IsoQuant output root or per-sample directory.
    prefix
        Sample prefix; auto-detected when unique.
    strategy
        Grouping strategy tag for IsoQuant ≥ v3.11 (e.g. ``"barcode"``,
        ``"barcode_spot"``); auto-detected when unique.
    discovered
        Load discovered novel isoform counts
        (``discovered_{gene,transcript}_grouped_<strategy>_counts.*`` in v3.11+
        or ``transcript_model_grouped_counts.*`` in v3.7–v3.10).
    gtf
        Annotation GTF; when ``build_catalog=True`` and omitted, looks for
        ``<prefix>.extended_annotation.gtf[.gz]`` or
        ``<prefix>.transcript_models.gtf[.gz]``.
    build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities.
    """
    _validate_catalog_args(catalog=catalog, build_catalog=build_catalog, gtf=gtf, allow_auto_gtf=True)
    path = Path(path)
    sample_dir, resolved_prefix, resolved_strategy, gene_kind = _resolve_source(
        path, prefix=prefix, strategy=strategy, discovered=discovered,
    )
    if discovered:
        tx_kind = "discovered_transcript" if gene_kind == "discovered_gene" else "transcript_model"
    else:
        tx_kind = "transcript"

    if build_catalog and gtf is None:
        gtf = _find(
            sample_dir,
            *_gz(f"{resolved_prefix}.extended_annotation.gtf", f"{resolved_prefix}.transcript_models.gtf"),
        )
        if gtf is None:
            msg = (
                f"build_catalog=True but no {resolved_prefix}.{{extended_annotation,transcript_models}}.gtf[.gz] "
                f"found under {sample_dir}; pass gtf="
            )
            raise FileNotFoundError(msg)

    return _build_long_data(
        {
            "gene": _load_kind(sample_dir, resolved_prefix, gene_kind, resolved_strategy),
            "transcript": _load_kind(sample_dir, resolved_prefix, tx_kind, resolved_strategy),
        },
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
    )
