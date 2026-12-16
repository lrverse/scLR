"""Shared reader helpers: file discovery, validated matrix parsing, LongData assembly."""

from __future__ import annotations

import csv
import gzip
import inspect
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

_MMREAD_KW: dict[str, bool] = (
    {"spmatrix": True} if "spmatrix" in inspect.signature(scipy.io.mmread).parameters else {}
)


def _gz(*names: str) -> tuple[str, ...]:
    """Each name plus its ``.gz`` variant."""
    return tuple(n + ext for n in names for ext in ("", ".gz"))


def _find(path: Path, *names: str) -> Path | None:
    """First existing ``path / name``, or ``None``."""
    return next((path / n for n in names if (path / n).exists()), None)


def _validate_catalog_args(
    *,
    catalog: TranscriptCatalog | None,
    build_catalog: bool,
    gtf: str | Path | None,
    allow_auto_gtf: bool = False,
) -> None:
    """Fail fast on inconsistent ``catalog`` / ``build_catalog`` / ``gtf`` arguments."""
    if catalog is not None and (build_catalog or gtf is not None):
        msg = "pass either catalog= or build_catalog=True / gtf=, not both"
        raise ValueError(msg)
    if gtf is not None and not build_catalog:
        msg = "build_catalog=True and gtf= go together"
        raise ValueError(msg)
    if build_catalog and gtf is None and not allow_auto_gtf:
        msg = "build_catalog=True and gtf= go together"
        raise ValueError(msg)
    if gtf is not None and not Path(gtf).exists():
        msg = f"GTF/GFF annotation not found: {gtf}"
        raise FileNotFoundError(msg)


def _check_unique_names(names: pd.Index, *, axis: str, source: str) -> None:
    """Reject duplicate cell or feature identifiers at load time."""
    if names.has_duplicates:
        dups = list(pd.unique(names[names.duplicated()]))[:3]
        n_dup = int(names.duplicated().sum())
        msg = f"{source}: {n_dup} duplicate {axis} name(s) (e.g. {dups!r})"
        raise ValueError(msg)


def _validate_matrix_values(data: np.ndarray, *, source: str) -> None:
    """Reject NaN, Inf, or negative values in count matrices."""
    if data.size == 0:
        return
    if not np.isfinite(data).all():
        msg = f"{source}: count matrix contains NaN or Inf values"
        raise ValueError(msg)
    if float(data.min()) < 0.0:
        msg = f"{source}: count matrix contains negative values (min={float(data.min())})"
        raise ValueError(msg)


def _read_column(path: Path, col: int = 0) -> list[str]:
    """Tab-separated field ``col`` of every non-empty line (gz-aware)."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    out: list[str] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.rstrip("\r\n")
            if not stripped.strip():
                continue
            fields = stripped.split("\t")
            if col >= len(fields):
                msg = (
                    f"{path}:{lineno}: expected at least {col + 1} tab-separated "
                    f"column(s), got {len(fields)}"
                )
                raise ValueError(msg)
            out.append(fields[col])
    return out


def _read_str_tsv(path: Path) -> pd.DataFrame:
    """Read a headerless tab-separated string table without NA coercion or quote parsing."""
    return pd.read_csv(
        path, sep="\t", header=None, dtype=str, na_filter=False, quoting=csv.QUOTE_NONE,
    )


def _read_mtx_triplet(
    mtx: Path,
    barcodes: Path,
    features: Path,
    *,
    feature_col: int = 0,
    orientation: Literal["features_by_cells", "cells_by_features"] = "features_by_cells",
) -> AnnData:
    """Cells × features sparse AnnData from a Matrix Market triplet with explicit orientation.

    Transposes COO coordinates in O(1) before a single ``float32`` CSR conversion,
    eliminating shape-guessing ambiguity on square matrices and intermediate copies.
    """
    cells = _read_column(barcodes, 0)
    feats = _read_column(features, feature_col)
    obs_index = pd.Index(cells)
    var_index = pd.Index(feats)
    _check_unique_names(obs_index, axis="obs", source=str(barcodes))
    _check_unique_names(var_index, axis="var", source=str(features))

    raw = scipy.io.mmread(str(mtx), **_MMREAD_KW)
    if orientation == "features_by_cells":
        expected = (len(feats), len(cells))
    elif orientation == "cells_by_features":
        expected = (len(cells), len(feats))
    else:
        msg = f"orientation={orientation!r}; expected 'features_by_cells' or 'cells_by_features'"
        raise ValueError(msg)

    if raw.shape != expected:
        hint = " (looks transposed)" if raw.shape == (expected[1], expected[0]) else ""
        msg = (
            f"{mtx}: shape {raw.shape} does not match expected {orientation} "
            f"shape {expected}{hint}."
        )
        raise ValueError(msg)

    if orientation == "features_by_cells":
        raw = raw.T
    if sp.issparse(raw):
        X = sp.csr_matrix(raw.astype(np.float32, copy=False))
    else:
        X = sp.csr_matrix(np.asarray(raw, dtype=np.float32))
    X.eliminate_zeros()
    _validate_matrix_values(X.data, source=str(mtx))
    return AnnData(
        X=X,
        obs=pd.DataFrame(index=obs_index),
        var=pd.DataFrame(index=var_index),
    )


def _find_triplet(
    path: Path,
    mtx: tuple[str, ...],
    barcodes: tuple[str, ...],
    features: tuple[str, ...],
    *,
    what: str,
    feature_col: int = 0,
    orientation: Literal["features_by_cells", "cells_by_features"] = "features_by_cells",
) -> AnnData:
    """Locate an MTX triplet by candidate names and read it (see :func:`_read_mtx_triplet`)."""
    found = [_find(path, *names) for names in (mtx, barcodes, features)]
    if None in found:
        missing = [n[0] for n, f in zip((mtx, barcodes, features), found, strict=True) if f is None]
        msg = f"{what} triplet incomplete under {path}: missing {missing}."
        raise FileNotFoundError(msg)
    return _read_mtx_triplet(
        found[0], found[1], found[2], feature_col=feature_col, orientation=orientation,
    )


def _read_mex_dir(
    directory: Path,
    *,
    feature_col: int = 0,
    orientation: Literal["features_by_cells", "cells_by_features"] = "features_by_cells",
) -> AnnData:
    """Read a 10x-style MEX directory (matrix / barcodes / features)."""
    return _find_triplet(
        directory,
        _gz("matrix.mtx"),
        _gz("barcodes.tsv"),
        _gz("features.tsv"),
        what="MEX",
        feature_col=feature_col,
        orientation=orientation,
    )


def _long_to_anndata(
    df: pd.DataFrame,
    *,
    cell_col: str,
    feature_col: str,
    count_col: str,
    source: str = "table",
    aggregate_duplicates: bool = False,
) -> AnnData:
    """Pivot a long table (one row per cell × feature) into a sparse AnnData."""
    for col in (cell_col, feature_col, count_col):
        if col not in df.columns:
            msg = f"{source}: missing required column {col!r}; saw {list(df.columns)!r}"
            raise ValueError(msg)
    if df.empty:
        msg = f"{source}: count table has 0 rows"
        raise ValueError(msg)
    if df[cell_col].isna().any() or df[feature_col].isna().any():
        msg = f"{source}: missing/NaN cell or feature identifiers"
        raise ValueError(msg)

    counts = pd.to_numeric(df[count_col], errors="raise").to_numpy(dtype=np.float32)
    _validate_matrix_values(counts, source=source)

    cell_codes, cells = pd.factorize(df[cell_col].astype(str), sort=False)
    feat_codes, feats = pd.factorize(df[feature_col].astype(str), sort=False)
    X = sp.coo_matrix(
        (counts, (cell_codes, feat_codes)),
        shape=(len(cells), len(feats)),
    ).tocsr()
    if not aggregate_duplicates and X.nnz != len(counts):
        n_dups = len(counts) - X.nnz
        msg = (
            f"{source}: {n_dups} duplicate ({cell_col}, {feature_col}) row(s); "
            "deduplicate upstream or pass aggregate_duplicates=True"
        )
        raise ValueError(msg)
    X.eliminate_zeros()
    return AnnData(
        X=X,
        obs=pd.DataFrame(index=pd.Index(cells)),
        var=pd.DataFrame(index=pd.Index(feats)),
    )


def _wide_to_anndata(
    df: pd.DataFrame,
    *,
    source: str = "table",
    fillna: bool = False,
    chunk_rows: int = 2000,
) -> AnnData:
    """Features × cells table → cells × features sparse AnnData (chunked to bound peak RAM)."""
    if df.empty:
        msg = f"{source}: count table is empty"
        raise ValueError(msg)
    if df.index.isna().any() or df.columns.isna().any():
        msg = f"{source}: missing/NaN feature or cell names"
        raise ValueError(msg)

    var_index = pd.Index(df.index.astype(str))
    obs_index = pd.Index(df.columns.astype(str))
    _check_unique_names(var_index, axis="var", source=source)
    _check_unique_names(obs_index, axis="obs", source=source)

    non_numeric = [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        msg = (
            f"{source}: {len(non_numeric)} non-numeric column(s) in count matrix "
            f"(e.g. {non_numeric[:3]!r}); strip metadata columns before converting"
        )
        raise ValueError(msg)

    blocks: list[sp.csc_matrix] = []
    for start in range(0, len(df), chunk_rows):
        block = df.iloc[start : start + chunk_rows].to_numpy(dtype=np.float32, copy=False)
        if fillna:
            block = np.nan_to_num(block, nan=0.0, posinf=np.inf, neginf=-np.inf)
        _validate_matrix_values(block, source=source)
        blocks.append(sp.csc_matrix(block))

    # Stacking features × cells as CSC then transposing yields a cells × features CSR in O(1).
    X = sp.csr_matrix(sp.vstack(blocks, format="csc").T)
    X.eliminate_zeros()
    return AnnData(
        X=X,
        obs=pd.DataFrame(index=obs_index),
        var=pd.DataFrame(index=var_index),
    )


def _build_long_data(
    mods: dict[str, AnnData],
    *,
    catalog: TranscriptCatalog | None = None,
    build_catalog: bool = False,
    gtf: str | Path | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Intersect modalities on cell barcode and assemble a :class:`~lrdata.LongData`.

    Sets ``obs["raw_barcode"]`` to every cell's upstream barcode. When a
    ``catalog`` is attached, fills ``mod["transcript"].var["gene_id"]`` (failing
    if any transcript is absent from the catalog) and ``mod["gene"].var["gene_name"]``
    when the reader did not already supply them.
    """
    if not mods:
        msg = "at least one modality is required to build a LongData"
        raise ValueError(msg)
    _validate_catalog_args(catalog=catalog, build_catalog=build_catalog, gtf=gtf)
    for mod_name, ad in mods.items():
        _check_unique_names(ad.obs_names, axis="obs", source=f"mod[{mod_name!r}]")
        _check_unique_names(ad.var_names, axis="var", source=f"mod[{mod_name!r}]")

    if build_catalog:
        catalog = TranscriptCatalog.from_gtf(gtf)

    if len(mods) > 1:
        ref = "gene" if "gene" in mods else next(iter(mods))
        common = set.intersection(*(set(ad.obs_names) for ad in mods.values()))
        if not common:
            msg = "no cell barcode is shared by every modality: " + ", ".join(
                f"{k}={ad.n_obs}" for k, ad in mods.items()
            )
            raise ValueError(msg)
        order = pd.Index([bc for bc in mods[ref].obs_names if bc in common])
        dropped = {k: ad.n_obs - len(order) for k, ad in mods.items() if ad.n_obs != len(order)}
        if dropped:
            detail = ", ".join(f"{k}: -{n}" for k, n in dropped.items())
            warnings.warn(
                f"intersecting modalities on cell barcode retained {len(order)} shared cells "
                f"(dropped {detail})",
                UserWarning,
                stacklevel=3,
            )
        mods = {
            k: (ad if ad.obs_names.equals(order) else ad[order].copy())
            for k, ad in mods.items()
        }

    ld = LongData(
        mods, catalog=catalog, bam_path=bam_path,
        sample_name=sample_name, sample_col=sample_col,
    )
    ld.obs["raw_barcode"] = list(ld.obs_names)
    if catalog is not None:
        if "transcript" in ld.mod:
            tx = ld.mod["transcript"]
            if "gene_id" not in tx.var.columns:
                missing = tx.var_names.difference(catalog.transcripts.index)
                if len(missing):
                    msg = (
                        f"{len(missing)} of {tx.n_vars} transcripts are not in the catalog "
                        f"(e.g. {list(missing[:3])!r}); build it from the GTF the pipeline quantified against"
                    )
                    raise ValueError(msg)
                tx.var["gene_id"] = catalog.transcripts.loc[tx.var_names, "gene_id"].astype(str).to_numpy()
        if "gene" in ld.mod:
            gene = ld.mod["gene"]
            if "gene_name" not in gene.var.columns and "name" in catalog.genes.columns:
                gene.var["gene_name"] = (
                    catalog.genes["name"].reindex(gene.var_names).fillna("").astype(str).to_numpy()
                )
    return ld


def _load_qc_sidecar(
    ldata: LongData,
    path: Path | None = None,
    *,
    sep: str = "\t",
    key_on: Literal["obs_names", "raw_barcode"] = "obs_names",
    df: pd.DataFrame | None = None,
) -> None:
    """Attach a per-cell QC table onto ``mod["gene"].obs`` with an ``upstream_`` prefix.

    Validates barcode uniqueness and requires at least one matched cell so a
    barcode-format mismatch or per-read table cannot silently produce all-NaN columns.
    """
    ad = ldata.require("gene")
    if df is None:
        if path is None:
            msg = "either path or df must be provided"
            raise ValueError(msg)
        df = pd.read_csv(path, sep=sep, index_col=0)
        source = str(path)
    else:
        source = str(path) if path is not None else "qc_sidecar"

    df = df.copy()
    df.index = df.index.astype(str)
    _check_unique_names(df.index, axis="obs", source=source)

    if key_on == "raw_barcode":
        if "raw_barcode" not in ldata.obs.columns:
            msg = "ldata.obs lacks 'raw_barcode' needed to match QC sidecar"
            raise ValueError(msg)
        target = pd.Index(ldata.obs.loc[ad.obs_names, "raw_barcode"].astype(str))
    elif key_on == "obs_names":
        target = ad.obs_names.astype(str)
    else:
        msg = f"key_on={key_on!r}; expected 'obs_names' or 'raw_barcode'"
        raise ValueError(msg)

    if not target.isin(df.index).any():
        msg = (
            f"{source}: 0 of {len(target)} cells matched QC sidecar "
            f"(e.g. cells {list(target[:2])!r} vs sidecar {list(df.index[:2])!r})"
        )
        raise ValueError(msg)

    aligned = df.reindex(target)
    for col in aligned.columns:
        ad.obs[f"upstream_{col}"] = aligned[col].to_numpy()
