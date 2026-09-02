"""Shared reader helpers.

The post-parse pipeline every ``sclr.read_*`` runs — catalog attach,
sample metadata, BAM registration, QC sidecars — plus the column
schemas the readers agree on. Per-format parsing lives in
:mod:`sclr.core.readers`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping
import csv
import gzip

from anndata import AnnData
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from lrdata import LongData, TranscriptCatalog


def load_upstream_qc_sidecar(
    ldata: LongData,
    path: Path,
    *,
    sep: str,
    barcode_col: str | None = None,
    obs_prefix: str = "upstream_",
    modality: str = "gene",
) -> int:
    """Load a per-cell QC table into ``ldata.mod[modality].obs``.

    Each pipeline emits its own conventionally-named file, with the cell
    barcode in the first column:

    - **FLAMES** ``barcode_stats.csv`` (CSV);
    - **sicelore** ``BC_metrics.txt`` (TSV);
    - **wf-single-cell** ``read_summary.tsv`` (TSV).

    Columns are prefixed with ``obs_prefix`` (default ``"upstream_"``)
    before merging into ``ldata.mod[modality].obs``. Rows are aligned by
    the barcode column; cells without a row get NaN.

    Parameters
    ----------
    ldata
        Target :class:`LongData`.
    path
        Sidecar file path. Compressed (``.gz``) accepted natively by
        pandas.
    sep
        Column separator of the file.
    barcode_col
        Barcode column name; ``None`` (default) uses the first column.
    obs_prefix
        Prepended to every imported column. Default ``"upstream_"``.
    modality
        Where to attach the columns. Default ``"gene"``.

    Returns
    -------
    int
        Number of cells (of ``ldata.mod[modality].obs_names``) that
        matched a row in the sidecar.

    Raises
    ------
    FileNotFoundError
        ``path`` doesn't exist.
    ValueError
        ``barcode_col`` is not a column of the file.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"upstream QC sidecar not found: {path}")
    df = pd.read_csv(path, sep=sep)
    bc_col = df.columns[0] if barcode_col is None else barcode_col
    if bc_col not in df.columns:
        raise ValueError(
            f"load_upstream_qc_sidecar: barcode_col={bc_col!r} not in "
            f"{list(df.columns)!r}."
        )
    df[bc_col] = df[bc_col].astype(str)

    ad = ldata.mod[modality]
    cells = list(ad.obs_names)
    sub = df.set_index(bc_col).reindex(cells)
    matched = int((~sub.iloc[:, 0].isna()).sum()) if len(sub.columns) else 0
    for col in sub.columns:
        ad.obs[obs_prefix + col] = sub[col].to_numpy()
    return matched


VAR_GENE_SR_COLS: tuple[str, ...] = (
    "gene_name",
    "biotype",
    "chrom",
    "start",
    "end",
    "strand",
    "platform",
)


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
    raise ValueError(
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
        raise ValueError(
            "no overlapping cell barcodes across modalities: "
            + ", ".join(f"{k}={ad.n_obs}" for k, ad in mods.items())
        )
    # canonicalize ordering: use the gene modality's order if present,
    # else the first modality's order.
    ref_key = "gene" if "gene" in mods else next(iter(mods))
    ref_order = [bc for bc in mods[ref_key].obs_names if bc in common]
    return {k: ad[ref_order].copy() for k, ad in mods.items()}


def _resolve_catalog(
    *,
    catalog: "TranscriptCatalog | None",
    build_catalog: bool,
    gtf: "Path | None",
    reader_name: str,
) -> "TranscriptCatalog | None":
    """Resolve reader catalog inputs without silent precedence rules.

    ============= ============== ============ ===========================================
    ``catalog``   ``build_catalog`` ``gtf``    Behavior
    ============= ============== ============ ===========================================
    ``None``      ``False``      ``None``     return None
    passed        ``False``      ``None``     return ``catalog``
    ``None``      ``True``       path         parse + return
    ``None``      ``True``       ``None``     raise ``ValueError``
    passed        ``True``       any          raise ``ValueError`` (both)
    passed        ``False``      path         raise ``ValueError`` (both)
    ``None``      ``False``      path         raise ``ValueError`` (gtf w/o build_catalog)
    ============= ============== ============ ===========================================
    """
    if catalog is not None and build_catalog:
        raise ValueError(
            f"{reader_name}: pass either `catalog` or `build_catalog=True`, "
            f"not both."
        )
    if catalog is not None and gtf is not None:
        raise ValueError(
            f"{reader_name}: pass either `catalog` or `gtf`, not both."
        )
    if build_catalog and gtf is None:
        raise ValueError(
            f"{reader_name}: `gtf` is required when `build_catalog=True`."
        )
    if gtf is not None and not build_catalog and catalog is None:
        raise ValueError(
            f"{reader_name}: `gtf` is only used when `build_catalog=True`."
        )
    if catalog is not None:
        return catalog
    if build_catalog:
        return TranscriptCatalog.from_gtf(gtf)
    return None


def _build_long_data(
    mods: dict[str, AnnData],
    *,
    raw_barcodes: "list[str] | None" = None,
    catalog: "TranscriptCatalog | None" = None,
    build_catalog: bool = False,
    gtf: "Path | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
    reader_name: str = "reader",
) -> LongData:
    """Assemble aligned modalities into a :class:`~lrdata.LongData`.

    Parameters
    ----------
    mods
        Mapping ``{modality_name -> AnnData}``. Cells are aligned to the
        first modality before construction.
    raw_barcodes
        Optional list of upstream-pipeline barcode strings aligned by
        position with the *aligned* cells. When ``None`` (default),
        auto-computed from the aligned gene modality's ``obs_names``.
        Stored as ``ldata.obs["raw_barcode"]``.
    catalog, build_catalog, gtf
        Catalog construction follows :func:`_resolve_catalog`.
    bam_path, sample_name, sample_col
        BAM provenance kwargs forwarded to the ``LongData``
        constructor; their semantics are identical to those of
        :class:`~lrdata.LongData`.
    sample_meta
        Optional per-sample metadata dict. Stored under
        ``uns["sample_meta"][sample_name]`` so downstream tools can
        find it without scanning every cell's obs.
    reader_name
        Used in error messages (e.g. ``"read_flames"``).
    """
    mods_aligned = _align_modalities_by_barcode(mods)
    effective_catalog = _resolve_catalog(
        catalog=catalog, build_catalog=build_catalog,
        gtf=gtf, reader_name=reader_name,
    )

    ld = LongData(
        mods_aligned,
        catalog=effective_catalog,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
    )

    if raw_barcodes is None:
        # Upstream pipelines use CB-style barcodes as obs_names — they ARE
        # the raw BAM barcodes. Default to the aligned cell order.
        ref_key = "gene" if "gene" in mods_aligned else next(iter(mods_aligned))
        raw_barcodes = list(mods_aligned[ref_key].obs_names)
    canonical = list(ld.obs.index)
    if len(raw_barcodes) != len(canonical):
        raise ValueError(
            f"{reader_name}: raw_barcodes has {len(raw_barcodes)} "
            f"entries but the constructed LongData has "
            f"{len(canonical)} cells."
        )
    ld.obs["raw_barcode"] = list(raw_barcodes)

    if effective_catalog is not None:
        if "transcript" in ld.mod and "gene_id" not in ld.mod["transcript"].var.columns:
            cat_tx = effective_catalog.transcripts
            ld.mod["transcript"].var["gene_id"] = (
                cat_tx["gene_id"]
                .reindex(ld.mod["transcript"].var_names)
                .fillna("")
                .astype(str)
                .to_numpy()
            )

    sample_key = sample_name
    if sample_key is None and bam_path is not None:
        sample_key = Path(bam_path).stem

    if sample_meta is not None:
        if sample_key is None:
            raise ValueError(
                f"{reader_name}: sample_meta requires sample_name or bam_path."
            )
        meta_store = ld.uns.setdefault("sample_meta", {})
        meta_store[sample_key] = dict(sample_meta)

    return ld


def _autodetect_isoquant_prefix(path: Path) -> str:
    """Find the unique sample prefix across linear-TSV and MTX layouts."""
    prefixes: set[str] = set()
    for c in path.glob("*.gene_grouped_counts.linear.tsv*"):
        if c.suffix in (".tsv", ".gz"):
            prefixes.add(c.name.split(".gene_grouped_counts.linear.tsv")[0])
    for c in path.glob("*.gene_grouped_counts.matrix.mtx*"):
        if c.suffix in (".mtx", ".gz"):
            prefixes.add(c.name.split(".gene_grouped_counts.matrix.mtx")[0])
    if not prefixes:
        raise FileNotFoundError(
            f"could not autodetect IsoQuant prefix in {path}: no "
            f"*.gene_grouped_counts.linear.tsv[.gz] or "
            f"*.gene_grouped_counts.matrix.mtx[.gz] files found."
        )
    if len(prefixes) > 1:
        raise ValueError(
            f"multiple IsoQuant prefixes found in {path}: {sorted(prefixes)!r}. "
            f"Pass prefix= explicitly."
        )
    return prefixes.pop()


def _load_isoquant_kind(
    path: Path, prefix: str, kind: Literal["gene", "transcript"]
) -> AnnData:
    """Load one of {gene, transcript} grouped-counts as cells × features.

    Prefers ``<prefix>.<kind>_grouped_counts.linear.tsv[.gz]``; falls
    back to the MTX triplet. The two paths are honest fallbacks — a
    user explicitly invoking ``--counts_format mtx`` will have only
    the MTX form; a default run only the linear form. We do NOT try
    to silently reconcile if both exist (that would mask
    inconsistency); the linear form wins, no warning.
    """
    base = f"{prefix}.{kind}_grouped_counts"
    for tsv_name in (f"{base}.linear.tsv", f"{base}.linear.tsv.gz"):
        tsv_path = path / tsv_name
        if tsv_path.exists():
            return _load_isoquant_linear_tsv(tsv_path)
    mtx_candidates = [path / f"{base}.matrix.mtx", path / f"{base}.matrix.mtx.gz"]
    feat_candidates = [path / f"{base}.features.tsv", path / f"{base}.features.tsv.gz"]
    bc_candidates = [path / f"{base}.barcodes.tsv", path / f"{base}.barcodes.tsv.gz"]
    mtx = next((p for p in mtx_candidates if p.exists()), None)
    feat = next((p for p in feat_candidates if p.exists()), None)
    bc = next((p for p in bc_candidates if p.exists()), None)
    if mtx is None and feat is None and bc is None:
        raise FileNotFoundError(
            f"IsoQuant {kind} counts not found under {path} (prefix={prefix!r}). "
            f"Looked for {base}.linear.tsv[.gz] and {base}.matrix.mtx[.gz] "
            f"triplet."
        )
    missing = [
        name for name, val in [
            ("matrix.mtx", mtx), ("features.tsv", feat), ("barcodes.tsv", bc),
        ] if val is None
    ]
    if missing:
        raise FileNotFoundError(
            f"IsoQuant {kind} MTX triplet incomplete under {path} "
            f"(prefix={prefix!r}): missing {missing}."
        )
    features = _read_first_column_tsv(feat)
    barcodes = _read_first_column_tsv(bc)
    raw = _read_mtx(mtx)
    feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
    return _build_anndata(feat_by_cell, barcodes, features)


def _load_isoquant_linear_tsv(tsv_path: Path) -> AnnData:
    """Parse IsoQuant's 3-column linear-TSV format → cells × features AnnData.

    File header is ``feature_id<TAB>group_id<TAB>count`` (per
    ``isoquant_lib/convert_grouped_counts.py``). We pivot to a sparse
    cell × feature matrix. Missing (cell, feature) entries become 0.
    """
    if str(tsv_path).endswith(".gz"):
        df = pd.read_csv(tsv_path, sep="\t", header=0, compression="gzip",
                         dtype={"count": np.float64})
    else:
        df = pd.read_csv(tsv_path, sep="\t", header=0, dtype={"count": np.float64})
    if df.shape[1] != 3:
        raise ValueError(
            f"IsoQuant linear-TSV {tsv_path} has {df.shape[1]} columns; "
            f"expected exactly 3 (feature_id, group_id, count)."
        )
    df.columns = ["feature_id", "group_id", "count"]
    df["feature_id"] = df["feature_id"].astype(str)
    df["group_id"] = df["group_id"].astype(str)
    features = df["feature_id"].drop_duplicates().tolist()
    cells = df["group_id"].drop_duplicates().tolist()
    feat_to_idx = {f: i for i, f in enumerate(features)}
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    rows = df["group_id"].map(cell_to_idx).to_numpy()
    cols = df["feature_id"].map(feat_to_idx).to_numpy()
    vals = df["count"].to_numpy(dtype=np.float32)
    X = sp.csr_matrix(
        (vals, (rows, cols)),
        shape=(len(cells), len(features)),
        dtype=np.float32,
    )
    return AnnData(
        X=X,
        obs=pd.DataFrame(index=pd.Index(cells, name=None)),
        var=pd.DataFrame(index=pd.Index(features, name=None)),
    )


def _read_first_column_tsv(path: Path) -> list[str]:
    """Read column 0 of a (possibly gzipped) TSV, no header assumed."""
    with _open_text(path) as fh:
        reader = csv.reader(fh, delimiter="\t")
        return [row[0] for row in reader if row and row[0]]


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


def _reindex_with_zero_rows(adata: AnnData, target_obs_names: list[str]) -> AnnData:
    """Reindex ``adata`` to ``target_obs_names``; missing rows become zero.

    Used when a derived modality covers fewer cells than ``ldata.mod['gene']``;
    LongData validation requires obs_name set equality. Returns a NEW
    AnnData carrying ``X``, ``layers``, ``obs``, ``var`` and array
    ``obsm`` entries; the original is untouched.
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
