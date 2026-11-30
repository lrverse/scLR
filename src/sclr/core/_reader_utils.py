"""Shared reader helpers: file discovery, matrix parsing, LongData assembly."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

VAR_GENE_SR_COLS: tuple[str, ...] = (
    "gene_name", "biotype", "chrom", "start", "end", "strand", "platform",
)


def _gz(*names: str) -> tuple[str, ...]:
    """Each name plus its ``.gz`` variant."""
    return tuple(n + ext for n in names for ext in ("", ".gz"))


def _find(path: Path, *names: str) -> Path | None:
    """First existing ``path / name``, or ``None``."""
    return next((path / n for n in names if (path / n).exists()), None)


def _read_column(path: Path, col: int = 0) -> list[str]:
    """Tab-separated field ``col`` of every non-empty line (gz-aware)."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [ln.rstrip("\r\n").split("\t")[col] for ln in fh if ln.strip()]


def _read_mtx_triplet(mtx: Path, barcodes: Path, features: Path, *, feature_col: int = 0) -> AnnData:
    """Cells × features AnnData from a Matrix Market file in either orientation.

    Feature names come from column ``feature_col`` of ``features``.
    """
    mat = sp.csr_matrix(scipy.io.mmread(str(mtx)))
    cells, feats = _read_column(barcodes), _read_column(features, feature_col)
    if mat.shape == (len(feats), len(cells)):
        mat = mat.T
    elif mat.shape != (len(cells), len(feats)):
        msg = (
            f"{mtx}: shape {mat.shape} matches neither "
            f"{len(feats)} features × {len(cells)} cells nor its transpose."
        )
        raise ValueError(msg)
    return AnnData(
        X=sp.csr_matrix(mat, dtype=np.float32),
        obs=pd.DataFrame(index=pd.Index(cells)),
        var=pd.DataFrame(index=pd.Index(feats)),
    )


def _find_triplet(
    path: Path,
    mtx: tuple[str, ...],
    barcodes: tuple[str, ...],
    features: tuple[str, ...],
    *,
    what: str,
    feature_col: int = 0,
) -> AnnData:
    """Locate an MTX triplet by candidate names and read it (see :func:`_read_mtx_triplet`)."""
    found = [_find(path, *names) for names in (mtx, barcodes, features)]
    if None in found:
        missing = [n[0] for n, f in zip((mtx, barcodes, features), found, strict=False) if f is None]
        msg = f"{what} triplet incomplete under {path}: missing {missing}."
        raise FileNotFoundError(msg)
    return _read_mtx_triplet(*found, feature_col=feature_col)


def _read_mex_dir(directory: Path, *, feature_col: int = 0) -> AnnData:
    """Read a 10x-style MEX directory (matrix / barcodes / features)."""
    return _find_triplet(
        directory, _gz("matrix.mtx"), _gz("barcodes.tsv"), _gz("features.tsv"),
        what="MEX", feature_col=feature_col,
    )


def _long_to_anndata(
    df: pd.DataFrame, *, cell_col: str, feature_col: str, count_col: str
) -> AnnData:
    """Pivot a long table (one row per cell × feature) into a sparse AnnData."""
    cell_codes, cells = pd.factorize(df[cell_col].astype(str))
    feat_codes, feats = pd.factorize(df[feature_col].astype(str))
    X = sp.csr_matrix(
        (df[count_col].to_numpy(np.float32), (cell_codes, feat_codes)),
        shape=(len(cells), len(feats)),
    )
    return AnnData(
        X=X, obs=pd.DataFrame(index=pd.Index(cells)),
        var=pd.DataFrame(index=pd.Index(feats)),
    )


def _wide_to_anndata(df: pd.DataFrame) -> AnnData:
    """Features × cells table → cells × features sparse AnnData."""
    return AnnData(
        X=sp.csr_matrix(df.to_numpy(np.float32).T),
        obs=pd.DataFrame(index=pd.Index(df.columns.astype(str))),
        var=pd.DataFrame(index=pd.Index(df.index.astype(str))),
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
    """Intersect modalities on cell barcode and assemble a LongData.

    ``obs["raw_barcode"]`` records the upstream barcode of every cell and
    ``mod["transcript"].var["gene_id"]`` is filled from the catalog when
    the reader did not provide it; every transcript must then be in the
    catalog.
    """
    if catalog is not None and (build_catalog or gtf is not None):
        msg = "pass either catalog= or build_catalog=True / gtf=, not both"
        raise ValueError(msg)
    if build_catalog != (gtf is not None):
        msg = "build_catalog=True and gtf= go together"
        raise ValueError(msg)
    if build_catalog:
        catalog = TranscriptCatalog.from_gtf(gtf)

    ref = "gene" if "gene" in mods else next(iter(mods))
    common = set.intersection(*(set(ad.obs_names) for ad in mods.values()))
    if not common:
        msg = "no cell barcode is shared by every modality: " + ", ".join(
            f"{k}={ad.n_obs}" for k, ad in mods.items()
        )
        raise ValueError(msg)
    order = [bc for bc in mods[ref].obs_names if bc in common]
    mods = {k: ad[order].copy() for k, ad in mods.items()}

    ld = LongData(
        mods, catalog=catalog, bam_path=bam_path,
        sample_name=sample_name, sample_col=sample_col,
    )
    ld.obs["raw_barcode"] = list(ld.obs_names)
    if catalog is not None and "transcript" in ld.mod:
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
    return ld


def load_upstream_qc_sidecar(ldata: LongData, path: Path, *, sep: str) -> None:
    """Join a per-cell QC table (barcode in column 0) onto ``mod["gene"].obs``.

    Columns are prefixed ``upstream_``; cells without a row get NaN.
    """
    df = pd.read_csv(path, sep=sep, index_col=0)
    df.index = df.index.astype(str)
    ad = ldata.mod["gene"]
    ad.obs = ad.obs.join(df.add_prefix("upstream_"))


def _reindex_with_zero_rows(adata: AnnData, target_obs_names: list[str]) -> AnnData:
    """Reindex ``adata`` to ``target_obs_names``; missing rows become zero.

    Returns a new AnnData carrying ``X``, ``layers``, ``obs``, ``var`` and
    ``obsm``; the input is untouched.
    """
    pos = adata.obs_names.get_indexer(target_obs_names)
    rows = np.flatnonzero(pos >= 0)
    selector = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, pos[rows])),
        shape=(len(target_obs_names), adata.n_obs),
    )

    def take(matrix):
        out = selector @ matrix
        return out.astype(matrix.dtype) if sp.issparse(out) else np.asarray(out, dtype=matrix.dtype)

    return AnnData(
        X=take(adata.X),
        obs=adata.obs.reindex(target_obs_names),
        var=adata.var.copy(),
        layers={k: take(v) for k, v in adata.layers.items()},
        obsm={k: take(v) for k, v in adata.obsm.items()},
    )
