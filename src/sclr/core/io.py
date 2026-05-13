"""Readers for long-read single-cell pipeline outputs.

Each ``read_*`` function consumes the canonical output layout of one
upstream pipeline and returns a fully populated :class:`LongData`. None
of these readers do statistical analysis; they only assemble matrices,
align barcodes across modalities, and (optionally) build a catalog from
the pipeline's GTF.

Currently implemented
---------------------
- :func:`read_flames`           — FLAMESv2 (Bioconductor, oarfish stack)
- :func:`read_isoquant`         — IsoQuant single-cell (MTX format)
- :func:`read_wf_single_cell`   — ONT EPI2ME wf-single-cell (10x MEX dirs)
- :func:`read_scywalker`        — Scywalker (zstd-compressed TSV)
- :func:`read_sicelore`         — sicelore v2 (TSV; **includes junctions**)

Design principles
-----------------
1. **No silent fallbacks.** If an expected file is missing, raise with a
   message naming the missing path. We do not "try the other naming
   convention" — each reader documents the layout it expects.
2. **Verified barcode alignment.** When loading multiple modalities, we
   intersect cell barcodes across them and surface any disagreement.
3. **Catalog construction is opt-in.** ``build_catalog=True`` triggers a
   GTF parse; otherwise the returned :class:`LongData` has no catalog.
"""

from __future__ import annotations

import csv
import gzip
import io as _io
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from anndata import AnnData

from sclr._exceptions import ValidationError
from sclr.core.catalog import TranscriptCatalog
from sclr.core.longdata import LongData


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _open_text(path: Path):
    """Open a (gzipped or plain) text file. Caller closes."""
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "rt")


def _read_lines(path: Path) -> list[str]:
    """Read all non-empty lines from a (gzipped or plain) text file."""
    with _open_text(path) as fh:
        return [ln.rstrip("\n\r") for ln in fh if ln.strip()]


def _read_mtx(path: Path) -> sp.csr_matrix:
    """Read a Matrix Market file (gz-aware) and return CSR."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            mat = scipy.io.mmread(fh)
    else:
        mat = scipy.io.mmread(str(path))
    return sp.csr_matrix(mat)


def _read_zst_tsv(
    path: Path, *, index_col: int | str | None = 0
) -> pd.DataFrame:
    """Read a zstd-compressed TSV with pandas (requires the `zstandard` pkg)."""
    if not path.exists():
        raise FileNotFoundError(path)
    import zstandard  # eager import; raise immediately if missing

    with open(path, "rb") as fh:
        dctx = zstandard.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text = _io.TextIOWrapper(reader, encoding="utf-8")
            return pd.read_csv(text, sep="\t", index_col=index_col)


def _orient_features_by_cells(
    mat: sp.csr_matrix,
    n_features: int,
    n_cells: int,
) -> sp.csr_matrix:
    """Return a (features × cells) matrix, transposing if needed.

    Raises if neither orientation matches the expected dims.
    """
    if mat.shape == (n_features, n_cells):
        return mat
    if mat.shape == (n_cells, n_features):
        return sp.csr_matrix(mat.T)
    raise ValidationError(
        f"matrix shape {mat.shape} matches neither ({n_features}, {n_cells}) "
        f"nor ({n_cells}, {n_features})."
    )


def _build_anndata(
    counts_feat_by_cell: sp.csr_matrix,
    cell_barcodes: list[str],
    feature_ids: list[str],
    *,
    var_extra: pd.DataFrame | None = None,
) -> AnnData:
    """Construct a cells × features AnnData from features × cells counts."""
    X = sp.csr_matrix(counts_feat_by_cell.T).astype(np.float32)
    obs = pd.DataFrame(index=pd.Index(cell_barcodes, name=None))
    if var_extra is None:
        var = pd.DataFrame(index=pd.Index(feature_ids, name=None))
    else:
        var = var_extra.reindex(feature_ids).copy()
        var.index.name = None
    return AnnData(X=X, obs=obs, var=var)


def _align_modalities_by_barcode(
    mods: dict[str, AnnData],
) -> dict[str, AnnData]:
    """Restrict every modality to the cell barcodes common to all of them.

    Raises if the intersection is empty.
    """
    if not mods:
        return mods
    common = set.intersection(*[set(ad.obs_names) for ad in mods.values()])
    if not common:
        raise ValidationError(
            "no overlapping cell barcodes across modalities: "
            + ", ".join(f"{k}={ad.n_obs}" for k, ad in mods.items())
        )
    # canonicalize ordering: use the gene modality's order if present,
    # else the first modality's order.
    ref_key = "gene" if "gene" in mods else next(iter(mods))
    ref_order = [bc for bc in mods[ref_key].obs_names if bc in common]
    return {k: ad[ref_order].copy() for k, ad in mods.items()}


def _build_long_data(
    mods: dict[str, AnnData],
    gtf: Path | None,
    build_catalog: bool,
) -> LongData:
    """Assemble aligned modalities into a LongData, optionally with catalog.

    When ``build_catalog=True`` and a transcript modality is present, the
    catalog-derived ``gene_id`` mapping is also pushed onto
    ``mod["transcript"].var`` so downstream `pp`/`tl` functions that
    expect ``var['gene_id']`` (DTU, normalize_proportion, hvi, switch,
    aggregate_tx_to_gene) work without an extra manual step. Transcripts
    that the catalog doesn't know about get an empty string.
    """
    mods_aligned = _align_modalities_by_barcode(mods)
    ld = LongData(mods_aligned)
    if build_catalog:
        if gtf is None:
            raise ValidationError(
                "build_catalog=True requires `gtf` to point to a GTF/GFF file."
            )
        ld.catalog = TranscriptCatalog.from_gtf(gtf)
        if "transcript" in ld.mod and "gene_id" not in ld.tx.var.columns:
            cat_tx = ld.catalog.transcripts
            ld.tx.var["gene_id"] = (
                cat_tx["gene_id"].reindex(ld.tx.var_names).fillna("").astype(str).to_numpy()
            )
    return ld


# ---------------------------------------------------------------------------
# FLAMES
# ---------------------------------------------------------------------------


def read_flames(
    path: str | Path,
    *,
    load_transcripts: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
) -> LongData:
    """Read a FLAMESv2 output directory into a :class:`LongData`.

    Expected layout (under ``path``)::

        gene_count.csv.gz              # genes (rows) × cells (cols) CSV
        oarfish.count.mtx.gz           # transcripts × cells, Matrix Market
        oarfish.barcodes.txt           # one barcode per line
        oarfish.features.txt           # one transcript ID per line
        isoform_annotated.gtf.gz       # annotated GTF (optional, only used
                                       # when build_catalog=True and gtf=None)

    Parameters
    ----------
    path
        FLAMES output directory.
    load_transcripts
        If True (default), also load the oarfish transcript matrix and
        attach as the ``transcript`` modality. Set False for gene-only.
    gtf
        Path to the annotated GTF. If None and ``build_catalog`` is True,
        falls back to ``path/isoform_annotated.gtf.gz``.
    build_catalog
        If True, build a :class:`TranscriptCatalog` from the GTF and
        attach it to the returned ``LongData``.

    Returns
    -------
    LongData

    Raises
    ------
    FileNotFoundError
        Any required file is missing.
    ValidationError
        Cell barcodes from gene and transcript matrices have no overlap,
        or matrix shapes are inconsistent.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"FLAMES output directory not found: {path}")

    # --- gene matrix ---------------------------------------------------
    gene_csv = path / "gene_count.csv.gz"
    if not gene_csv.exists():
        # Some FLAMES versions output uncompressed
        gene_csv = path / "gene_count.csv"
    if not gene_csv.exists():
        raise FileNotFoundError(
            f"gene_count.csv[.gz] not found under {path}."
        )
    gene_df = pd.read_csv(gene_csv, index_col=0)
    # rows = genes, cols = cells
    gene_X = sp.csr_matrix(gene_df.T.values.astype(np.float32))
    gene_ad = AnnData(
        X=gene_X,
        obs=pd.DataFrame(index=pd.Index(list(gene_df.columns), name=None)),
        var=pd.DataFrame(index=pd.Index(list(gene_df.index), name=None)),
    )
    mods: dict[str, AnnData] = {"gene": gene_ad}

    # --- transcripts (oarfish) ----------------------------------------
    if load_transcripts:
        mtx = path / "oarfish.count.mtx.gz"
        if not mtx.exists():
            mtx = path / "oarfish.count.mtx"
        bc_path = path / "oarfish.barcodes.txt"
        feat_path = path / "oarfish.features.txt"
        for needed in (mtx, bc_path, feat_path):
            if not needed.exists():
                raise FileNotFoundError(
                    f"FLAMES transcript file not found: {needed}. "
                    f"Pass load_transcripts=False to skip."
                )
        barcodes = _read_lines(bc_path)
        features = _read_lines(feat_path)
        raw = _read_mtx(mtx)
        feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
        tx_ad = _build_anndata(feat_by_cell, barcodes, features)
        mods["transcript"] = tx_ad

    # --- catalog -------------------------------------------------------
    gtf_resolved = Path(gtf) if gtf is not None else None
    if build_catalog and gtf_resolved is None:
        candidate = path / "isoform_annotated.gtf.gz"
        if not candidate.exists():
            candidate = path / "isoform_annotated.gtf"
        if not candidate.exists():
            raise FileNotFoundError(
                f"build_catalog=True but no GTF found at {path}/"
                f"isoform_annotated.gtf[.gz]; pass `gtf=` explicitly."
            )
        gtf_resolved = candidate

    return _build_long_data(mods, gtf_resolved, build_catalog)


# ---------------------------------------------------------------------------
# IsoQuant (single-cell mode, MTX format)
# ---------------------------------------------------------------------------


def read_isoquant(
    path: str | Path,
    *,
    prefix: str | None = None,
    load_transcripts: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
) -> LongData:
    """Read IsoQuant single-cell output (MTX triplet format).

    Expected layout (under ``path``)::

        <prefix>.gene_grouped_counts.matrix.mtx
        <prefix>.gene_grouped_counts.features.tsv
        <prefix>.gene_grouped_counts.barcodes.tsv
        <prefix>.transcript_grouped_counts.matrix.mtx        (optional)
        <prefix>.transcript_grouped_counts.features.tsv      (optional)
        <prefix>.transcript_grouped_counts.barcodes.tsv      (optional)

    Each ``.mtx`` may be gzipped. Linear TSV (3-column) format is not
    supported by this reader — re-run IsoQuant with > 100 groups to get
    MTX output, or convert externally.

    Parameters
    ----------
    path
        IsoQuant output directory.
    prefix
        Sample prefix. If None, auto-detected as the unique stem before
        ``.gene_grouped_counts.matrix.mtx[.gz]`` in the directory.
    load_transcripts
        If True, also load the transcript matrix.
    gtf, build_catalog
        See :func:`read_flames`. IsoQuant does not ship a GTF in the
        output directory; pass it explicitly via ``gtf=``.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"IsoQuant output directory not found: {path}")

    if prefix is None:
        prefix = _autodetect_isoquant_prefix(path)

    gene_mtx, gene_feat, gene_bc = _isoquant_triplet(path, prefix, "gene")
    gene_features = _read_first_column_tsv(gene_feat)
    gene_barcodes = _read_first_column_tsv(gene_bc)
    gene_raw = _read_mtx(gene_mtx)
    gene_feat_by_cell = _orient_features_by_cells(
        gene_raw, len(gene_features), len(gene_barcodes)
    )
    gene_ad = _build_anndata(gene_feat_by_cell, gene_barcodes, gene_features)

    mods: dict[str, AnnData] = {"gene": gene_ad}

    if load_transcripts:
        tx_mtx, tx_feat, tx_bc = _isoquant_triplet(path, prefix, "transcript")
        tx_features = _read_first_column_tsv(tx_feat)
        tx_barcodes = _read_first_column_tsv(tx_bc)
        tx_raw = _read_mtx(tx_mtx)
        tx_feat_by_cell = _orient_features_by_cells(
            tx_raw, len(tx_features), len(tx_barcodes)
        )
        tx_ad = _build_anndata(tx_feat_by_cell, tx_barcodes, tx_features)
        mods["transcript"] = tx_ad

    gtf_resolved = Path(gtf) if gtf is not None else None
    return _build_long_data(mods, gtf_resolved, build_catalog)


def _autodetect_isoquant_prefix(path: Path) -> str:
    candidates = sorted(path.glob("*.gene_grouped_counts.matrix.mtx*"))
    candidates = [c for c in candidates if c.suffix in (".mtx", ".gz")]
    if not candidates:
        raise FileNotFoundError(
            f"could not autodetect IsoQuant prefix in {path}: no "
            f"*.gene_grouped_counts.matrix.mtx[.gz] files found."
        )
    prefixes = {c.name.split(".gene_grouped_counts.matrix.mtx")[0] for c in candidates}
    if len(prefixes) > 1:
        raise ValidationError(
            f"multiple IsoQuant prefixes found in {path}: {sorted(prefixes)!r}. "
            f"Pass prefix= explicitly."
        )
    return prefixes.pop()


def _isoquant_triplet(
    path: Path, prefix: str, kind: Literal["gene", "transcript"]
) -> tuple[Path, Path, Path]:
    base = f"{prefix}.{kind}_grouped_counts"
    mtx_candidates = [path / f"{base}.matrix.mtx", path / f"{base}.matrix.mtx.gz"]
    feat_candidates = [path / f"{base}.features.tsv", path / f"{base}.features.tsv.gz"]
    bc_candidates = [path / f"{base}.barcodes.tsv", path / f"{base}.barcodes.tsv.gz"]
    mtx = next((p for p in mtx_candidates if p.exists()), None)
    feat = next((p for p in feat_candidates if p.exists()), None)
    bc = next((p for p in bc_candidates if p.exists()), None)
    missing = [
        name for name, val in [
            ("matrix.mtx", mtx), ("features.tsv", feat), ("barcodes.tsv", bc),
        ] if val is None
    ]
    if missing:
        raise FileNotFoundError(
            f"IsoQuant {kind} triplet incomplete under {path} "
            f"(prefix={prefix!r}): missing {missing}."
        )
    return mtx, feat, bc


def _read_first_column_tsv(path: Path) -> list[str]:
    """Read column 0 of a (possibly gzipped) TSV, no header assumed."""
    with _open_text(path) as fh:
        reader = csv.reader(fh, delimiter="\t")
        return [row[0] for row in reader if row and row[0]]


# ---------------------------------------------------------------------------
# wf-single-cell (ONT EPI2ME)
# ---------------------------------------------------------------------------


def read_wf_single_cell(
    path: str | Path,
    *,
    alias: str | None = None,
    matrix_type: Literal["processed", "raw"] = "processed",
    load_transcripts: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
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
    load_transcripts, gtf, build_catalog
        See :func:`read_flames`.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"wf-single-cell directory not found: {path}")

    # locate per-sample dir
    if alias is None:
        # check if the dir itself looks like a per-sample dir
        gene_dirs = list(path.glob("*.gene_*_feature_bc_matrix"))
        if gene_dirs:
            sample_dir = path
            # alias from the matrix-dir prefix
            alias = gene_dirs[0].name.split(".gene_")[0]
        else:
            # look one level down
            sub_dirs = [
                d for d in path.iterdir()
                if d.is_dir() and list(d.glob("*.gene_*_feature_bc_matrix"))
            ]
            if len(sub_dirs) != 1:
                raise ValidationError(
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

    if load_transcripts:
        tx_dir = sample_dir / f"{alias}.transcript_{matrix_type}_feature_bc_matrix"
        tx_ad = _read_mex_dir(tx_dir)
        mods["transcript"] = tx_ad

    gtf_resolved = Path(gtf) if gtf is not None else None
    return _build_long_data(mods, gtf_resolved, build_catalog)


def _read_mex_dir(directory: Path) -> AnnData:
    """Read a 10x-style MEX directory: matrix.mtx.gz + barcodes.tsv.gz + features.tsv.gz."""
    if not directory.is_dir():
        raise FileNotFoundError(f"MEX directory not found: {directory}")
    mtx = next(
        (directory / name for name in ("matrix.mtx.gz", "matrix.mtx") if (directory / name).exists()),
        None,
    )
    bc = next(
        (directory / name for name in ("barcodes.tsv.gz", "barcodes.tsv") if (directory / name).exists()),
        None,
    )
    feat = next(
        (directory / name for name in ("features.tsv.gz", "features.tsv") if (directory / name).exists()),
        None,
    )
    missing = [
        name for name, val in [
            ("matrix.mtx[.gz]", mtx), ("barcodes.tsv[.gz]", bc), ("features.tsv[.gz]", feat),
        ] if val is None
    ]
    if missing:
        raise FileNotFoundError(
            f"MEX triplet incomplete in {directory}: missing {missing}."
        )
    barcodes = _read_first_column_tsv(bc)
    features = _read_first_column_tsv(feat)
    raw = _read_mtx(mtx)
    feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
    return _build_anndata(feat_by_cell, barcodes, features)


# ---------------------------------------------------------------------------
# Scywalker
# ---------------------------------------------------------------------------


def read_scywalker(
    path: str | Path,
    *,
    sample: str | None = None,
    filtered: bool = True,
    load_transcripts: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
) -> LongData:
    """Read a Scywalker output directory.

    Expected files (under ``path``)::

        sc_gene_counts_{filtered|raw}-...-<sample>.tsv.zst
        sc_isoform_counts_{filtered|raw}-...-<sample>.tsv.zst

    Each ``.tsv.zst`` is a zstd-compressed TSV with features as rows
    (first column = feature_id) and cells as columns.

    Parameters
    ----------
    path
        Scywalker output directory.
    sample
        Sample name (last token of the filename). If None, auto-detected
        if a single sample is present.
    filtered
        If True (default), load the ``_filtered`` variant; if False, load
        the ``_raw`` (un-emptydrops) variant.
    load_transcripts, gtf, build_catalog
        See :func:`read_flames`.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Scywalker directory not found: {path}")

    state = "filtered" if filtered else "raw"
    pattern = re.compile(rf"^sc_gene_counts_{state}-.*-(.+)\.tsv\.zst$")
    candidates = [
        (p, pattern.match(p.name)) for p in path.glob(f"sc_gene_counts_{state}-*.tsv.zst")
    ]
    candidates = [(p, m) for p, m in candidates if m is not None]
    if sample is None:
        if len(candidates) != 1:
            samples = [m.group(1) for _, m in candidates]
            raise ValidationError(
                f"could not autodetect Scywalker sample in {path}: found "
                f"{len(candidates)} candidates ({samples}). Pass sample= explicitly."
            )
        gene_path, m = candidates[0]
        sample = m.group(1)
    else:
        matching = [p for p, m in candidates if m and m.group(1) == sample]
        if not matching:
            raise FileNotFoundError(
                f"Scywalker gene count file not found for sample {sample!r} "
                f"under {path}."
            )
        gene_path = matching[0]

    gene_df = _read_zst_tsv(gene_path, index_col=0)
    gene_ad = AnnData(
        X=sp.csr_matrix(gene_df.T.values.astype(np.float32)),
        obs=pd.DataFrame(index=pd.Index(list(gene_df.columns), name=None)),
        var=pd.DataFrame(index=pd.Index(list(gene_df.index), name=None)),
    )
    mods: dict[str, AnnData] = {"gene": gene_ad}

    if load_transcripts:
        iso_glob = list(
            path.glob(f"sc_isoform_counts_{state}-*-{sample}.tsv.zst")
        )
        if not iso_glob:
            raise FileNotFoundError(
                f"Scywalker isoform counts not found for sample {sample!r}."
            )
        iso_df = _read_zst_tsv(iso_glob[0], index_col=0)
        tx_ad = AnnData(
            X=sp.csr_matrix(iso_df.T.values.astype(np.float32)),
            obs=pd.DataFrame(index=pd.Index(list(iso_df.columns), name=None)),
            var=pd.DataFrame(index=pd.Index(list(iso_df.index), name=None)),
        )
        mods["transcript"] = tx_ad

    gtf_resolved = Path(gtf) if gtf is not None else None
    return _build_long_data(mods, gtf_resolved, build_catalog)


# ---------------------------------------------------------------------------
# sicelore (v2) — includes junction matrix
# ---------------------------------------------------------------------------


def read_sicelore(
    path: str | Path,
    *,
    prefix: str | None = None,
    load_transcripts: bool = True,
    load_junctions: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
) -> LongData:
    """Read a sicelore v2 IsoformMatrix output directory.

    Expected files (under ``path``)::

        <prefix>_genematrix.txt   — gene × cell matrix
        <prefix>_isomatrix.txt    — transcript × cell matrix (optional)
        <prefix>_juncmatrix.txt   — junction × cell matrix (optional)

    All files are plain TSV with the feature ID in the first column and
    cell barcodes as the remaining column headers.

    Notes
    -----
    sicelore is the only pipeline in this reader set that emits a
    **cell × junction** matrix natively. When ``load_junctions=True`` and
    the file is present, the returned :class:`LongData` includes a
    populated ``junction`` modality.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"sicelore directory not found: {path}")

    if prefix is None:
        prefix = _autodetect_sicelore_prefix(path)

    gene_file = path / f"{prefix}_genematrix.txt"
    if not gene_file.exists():
        raise FileNotFoundError(f"sicelore gene matrix not found: {gene_file}")
    gene_df = pd.read_csv(gene_file, sep="\t", index_col=0)
    gene_ad = _from_wide_table(gene_df)
    mods: dict[str, AnnData] = {"gene": gene_ad}

    if load_transcripts:
        iso_file = path / f"{prefix}_isomatrix.txt"
        if not iso_file.exists():
            raise FileNotFoundError(
                f"sicelore isoform matrix not found: {iso_file}. "
                f"Pass load_transcripts=False to skip."
            )
        iso_df = pd.read_csv(iso_file, sep="\t", index_col=0)
        mods["transcript"] = _from_wide_table(iso_df)

    if load_junctions:
        jc_file = path / f"{prefix}_juncmatrix.txt"
        if not jc_file.exists():
            raise FileNotFoundError(
                f"sicelore junction matrix not found: {jc_file}. "
                f"Pass load_junctions=False to skip."
            )
        jc_df = pd.read_csv(jc_file, sep="\t", index_col=0)
        mods["junction"] = _from_wide_table(jc_df)

    gtf_resolved = Path(gtf) if gtf is not None else None
    return _build_long_data(mods, gtf_resolved, build_catalog)


def _autodetect_sicelore_prefix(path: Path) -> str:
    candidates = sorted(path.glob("*_genematrix.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"could not autodetect sicelore prefix in {path}: no "
            f"*_genematrix.txt files found."
        )
    if len(candidates) > 1:
        prefixes = [p.name.split("_genematrix.txt")[0] for p in candidates]
        raise ValidationError(
            f"multiple sicelore prefixes in {path}: {prefixes!r}. "
            f"Pass prefix= explicitly."
        )
    return candidates[0].name.split("_genematrix.txt")[0]


def _from_wide_table(df: pd.DataFrame) -> AnnData:
    """Convert a feature × cell wide table (DataFrame) to a cells × features AnnData."""
    return AnnData(
        X=sp.csr_matrix(df.T.values.astype(np.float32)),
        obs=pd.DataFrame(index=pd.Index(list(df.columns), name=None)),
        var=pd.DataFrame(index=pd.Index(list(df.index), name=None)),
    )
