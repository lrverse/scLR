"""``sclr.read_*`` reader — gene sr."""

from __future__ import annotations
import re
from pathlib import Path
from typing import Any, Mapping
import pandas as pd
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog
from sclr._resolvers import gene_modality
from sclr.core._reader_utils import (
    VAR_GENE_SR_COLS,
    _open_text,
    _read_mex_dir,
    _reindex_with_zero_rows,
)


def read_visium_sr(
    path: str | Path,
    *,
    use_filtered: bool = True,
    platform: str = "Illumina-Visium",
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> AnnData:
    """Load a 10x Space Ranger filtered/raw feature_bc_matrix into an AnnData.

    Parameters
    ----------
    path
        Either:

        - the Space Ranger ``outs/`` directory (contains
          ``filtered_feature_bc_matrix/`` and / or
          ``raw_feature_bc_matrix/``), or
        - the ``filtered_feature_bc_matrix/`` / ``raw_feature_bc_matrix/``
          directory itself.
    use_filtered
        When the parent ``outs/`` directory is supplied, prefer
        ``filtered_feature_bc_matrix/`` (True, default) or
        ``raw_feature_bc_matrix/`` (False).
    platform
        Value to stamp on ``var["platform"]`` — recorded so multiple SR
        sources can coexist in different LongData instances.
    catalog, bam_path
        Not accepted because this reader returns a bare
        :class:`anndata.AnnData`; catalog and BAM provenance belong on
        :class:`~lrdata.LongData`.
    sample_name, sample_col, sample_meta
        ``sample_name`` / ``sample_col`` are stamped onto ``obs`` so
        downstream concat can group by sample. ``sample_meta`` is
        stored under ``uns["sample_meta"]``.

    Returns
    -------
    AnnData
        Cells × genes; ``var`` carries ``gene_name`` / ``biotype`` / ``platform``;
        no spatial coords attached (use ``adata.obsm["spatial"] = ...``
        separately if you have them).
    """
    if catalog is not None:
        raise ValueError(
            "read_visium_sr returns AnnData and cannot attach a "
            "TranscriptCatalog. Pass catalog= to a LongData-building reader."
        )
    if bam_path is not None:
        raise ValueError(
            "read_visium_sr returns AnnData and cannot store BAM provenance. "
            "Attach BAMs to LongData via the reader's bam_path= or "
            "LongData.add_bam(...)."
        )

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"read_visium_sr: path not found: {p}")

    mex_dir = _resolve_visium_mex_dir(p, use_filtered=use_filtered)
    ad = _read_mex_dir(mex_dir)

    # 10x MEX features.tsv columns: [gene_id, gene_name, feature_type].
    feat_path = next(
        (mex_dir / n for n in ("features.tsv.gz", "features.tsv") if (mex_dir / n).exists()),
        None,
    )
    if feat_path is not None:
        with _open_text(feat_path) as fh:
            feat_rows = [ln.split("\t") for ln in fh if ln.strip()]
        if feat_rows and len(feat_rows[0]) >= 2:
            gene_names = [row[1] if len(row) > 1 else "" for row in feat_rows]
            biotype = [row[2] if len(row) > 2 else "" for row in feat_rows]
            if len(gene_names) == ad.n_vars:
                ad.var["gene_name"] = gene_names
                ad.var["biotype"] = biotype
    ad.var["platform"] = platform
    # Empty-but-present columns required by VAR_GENE_SR_COLS.
    for col in ("chrom", "start", "end", "strand"):
        if col not in ad.var.columns:
            ad.var[col] = ""

    if sample_name is not None:
        ad.obs[sample_col] = sample_name
        ad.obs["raw_barcode"] = list(ad.obs_names)
    if sample_meta is not None:
        if sample_name is None:
            raise ValueError(
                "read_visium_sr: sample_meta requires sample_name to be set."
            )
        ad.uns.setdefault("sample_meta", {})[sample_name] = dict(sample_meta)

    return ad


def _resolve_visium_mex_dir(path: Path, *, use_filtered: bool) -> Path:
    """Pick the MEX subdirectory from a Space Ranger outs/ tree or path-as-MEX."""
    if (path / "matrix.mtx.gz").exists() or (path / "matrix.mtx").exists():
        return path
    sub = "filtered_feature_bc_matrix" if use_filtered else "raw_feature_bc_matrix"
    candidate = path / sub
    if candidate.is_dir():
        return candidate
    alt = "raw_feature_bc_matrix" if use_filtered else "filtered_feature_bc_matrix"
    candidate_alt = path / alt
    if candidate_alt.is_dir():
        raise FileNotFoundError(
            f"read_visium_sr: requested `{sub}` but only `{alt}` exists under {path}."
            f" Set use_filtered={not use_filtered}."
        )
    raise FileNotFoundError(
        f"read_visium_sr: no feature_bc_matrix dir under {path}."
    )


def attach_gene_sr(
    ldata: "LongData",
    sr_adata: AnnData,
    *,
    platform: str | None = None,
    harmonize_barcodes: bool = True,
    strip_regex: str = r"-\d+$",
    intersect_cells: bool = True,
) -> AnnData:
    """Attach a short-read companion gene matrix as ``ldata.mod['gene_sr']``.

    Parameters
    ----------
    ldata
        Target :class:`LongData` (must have ``gene`` modality already).
    sr_adata
        Short-read AnnData (cells × genes). ``var`` may already carry
        ``platform`` / ``gene_name`` etc.; missing reserved columns
        from ``VAR_GENE_SR_COLS`` are filled with empty strings.
    platform
        If supplied, overrides ``var["platform"]`` on the SR matrix.
    harmonize_barcodes
        When True (default), normalize obs_names on BOTH sides by
        ``re.sub(strip_regex, "", name)`` for the comparison ONLY
        (the SR AnnData's obs_names are then aligned to ``ldata``'s
        canonical form by suffix-add). This lets a 10x Illumina BAM
        (CB with ``-1``) cleanly map onto a sicelore long-read panel
        (BC without suffix).
    strip_regex
        Regex passed to :func:`re.sub`; default strips a trailing
        ``-<digits>``.
    intersect_cells
        When True (default), restrict ``sr_adata`` to the cells
        present in ``ldata.mod['gene']`` AFTER barcode harmonization. Missing
        cells get zero rows so the LongData obs_name contract holds.
        When False, the SR cell set must already exactly match.

    Returns
    -------
    AnnData
        The attached short-read modality (same object now in
        ``ldata.mod['gene_sr']``).

    Raises
    ------
    ValueError
        After harmonization, there is no cell overlap, or the SR cell
        set doesn't match the LR cells when ``intersect_cells=False``.
    """

    sr = sr_adata.copy()
    ref_cells = list(gene_modality(ldata).obs_names)

    if harmonize_barcodes:
        pat = re.compile(strip_regex) if strip_regex else None
        if pat is not None:
            lr_canonical = {pat.sub("", c): c for c in ref_cells}
            sr_renamed = []
            for c in sr.obs_names:
                stripped = pat.sub("", c)
                sr_renamed.append(lr_canonical.get(stripped, c))
            sr.obs_names = pd.Index(sr_renamed, name=None)

    overlap = set(sr.obs_names) & set(ref_cells)
    if not overlap:
        raise ValueError(
            f"attach_gene_sr: no cell overlap between SR ({sr.n_obs} cells) "
            f"and LR gene ({len(ref_cells)} cells) after harmonization. "
            f"Check strip_regex={strip_regex!r}."
        )
    if not intersect_cells and overlap != set(ref_cells):
        raise ValueError(
            f"attach_gene_sr: intersect_cells=False, but SR cells "
            f"({sr.n_obs}) don't exactly match LR cells ({len(ref_cells)}). "
            f"Overlap={len(overlap)}."
        )

    sr = _reindex_with_zero_rows(sr, ref_cells)

    if platform is not None:
        sr.var["platform"] = platform
    for col in VAR_GENE_SR_COLS:
        if col not in sr.var.columns:
            sr.var[col] = ""
    ordered = [c for c in VAR_GENE_SR_COLS if c in sr.var.columns] + [
        c for c in sr.var.columns if c not in VAR_GENE_SR_COLS
    ]
    sr.var = sr.var[ordered]

    ldata.mod["gene_sr"] = sr
    return sr
