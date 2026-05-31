"""Readers for long-read single-cell pipeline outputs.

Each ``read_*`` function consumes the canonical output layout of one
upstream pipeline and returns a fully populated :class:`LongData`. None
of these readers do statistical analysis; they only assemble matrices,
align barcodes across modalities, and (optionally) build a catalog from
the pipeline's GTF.

Currently implemented
---------------------
- :func:`read_flames`           — FLAMESv2 (Bioconductor, oarfish stack)
- :func:`read_isoquant`         — IsoQuant single-cell (MTX or linear TSV)
- :func:`read_wf_single_cell`   — ONT EPI2ME wf-single-cell (10x MEX dirs)
- :func:`read_scywalker`        — Scywalker (zstd-compressed TSV / 10x MEX)
- :func:`read_sicelore`         — sicelore v2 (TSV; **includes junctions**)
- :func:`read_oarfish`          — oarfish quant-only AnnData for refit path
- :func:`read_targeted_panel`   — IsoQuant + panel BED → on-panel QC
- :func:`read_scalpel`          — SCALPEL APADGE.txt → ``mod["apa"]``
- :func:`read_visium_sr`        — 10x Space Ranger filtered matrix
                                   → typed short-read AnnData
- :func:`attach_gene_sr`        — in-place ``mod["gene_sr"]`` attach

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
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, TranscriptCatalog
from sclr.bam.apa import VAR_APA_COLS
from sclr.core._reader_utils import load_upstream_qc_sidecar


VAR_GENE_SR_COLS: tuple[str, ...] = (
    "gene_name",
    "biotype",
    "chrom",
    "start",
    "end",
    "strand",
    "platform",
)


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
        position with the *aligned* cells (i.e. one entry per
        ``obs_names`` row of the canonical-order LongData). When
        provided, stored as ``ldata.obs["raw_barcode"]``.
        When ``None``, ``obs["raw_barcode"]`` is left to whatever the
        modality ``obs`` already contains.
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

    if raw_barcodes is not None:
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


# ---------------------------------------------------------------------------
# FLAMES
# ---------------------------------------------------------------------------


def read_flames(
    path: str | Path,
    *,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
    load_qc_sidecar: bool = True,
) -> LongData:
    """Read a FLAMESv2 output directory into a :class:`LongData`.

    Expected layout (under ``path``)::

        gene_count.csv.gz              # genes (rows) × cells (cols) CSV
        oarfish.count.mtx.gz           # transcripts × cells, Matrix Market
        oarfish.barcodes.txt           # one barcode per line
        oarfish.features.txt           # one transcript ID per line
        isoform_annotated.gtf.gz       # annotated GTF (optional, only used
                                       # when build_catalog=True and gtf=None)
        barcode_stats.csv              # OPTIONAL — per-cell QC sidecar; when
                                       # present its columns are loaded onto
                                       # gene.obs prefixed with ``upstream_``

    Parameters
    ----------
    path
        FLAMES output directory.
    gtf
        Path to the annotated GTF. If None and ``build_catalog`` is True,
        falls back to ``path/isoform_annotated.gtf.gz``.
    build_catalog
        If True, build a :class:`TranscriptCatalog` from the GTF and
        attach it to the returned ``LongData``.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData`. ``catalog`` lets the
        caller pass a pre-built :class:`TranscriptCatalog` (mutually
        exclusive with ``build_catalog`` / ``gtf``). ``bam_path`` /
        ``sample_name`` / ``sample_col`` populate the BAM-provenance
        slots on the LongData. ``sample_meta`` is stashed under
        ``uns["sample_meta"][sample_name]``.
    load_qc_sidecar
        When True (default), look for FLAMES's ``barcode_stats.csv``
        and load its columns onto ``gene.obs`` with ``upstream_``
        prefix. Silent when the file is absent.

    Returns
    -------
    LongData

    Raises
    ------
    FileNotFoundError
        Any required file is missing.
    ValueError
        Cell barcodes from gene and transcript matrices have no overlap,
        or matrix shapes are inconsistent.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"FLAMES output directory not found: {path}")

    # FLAMESv1 emits gene_count.csv[.gz]; FLAMESv2 (oarfish-stack) emits an
    # MTX triplet under gene_count.mtx[.gz] + matching .barcodes.txt /
    # .features.txt. Neither found → raise.
    gene_ad, gene_source = _read_flames_gene_matrix(path)
    mods: dict[str, AnnData] = {"gene": gene_ad}

    mtx = path / "oarfish.count.mtx.gz"
    if not mtx.exists():
        mtx = path / "oarfish.count.mtx"
    bc_path = path / "oarfish.barcodes.txt"
    feat_path = path / "oarfish.features.txt"
    for needed in (mtx, bc_path, feat_path):
        if not needed.exists():
            raise FileNotFoundError(
                f"FLAMES transcript file not found: {needed}. "
                f"scLR requires a transcript matrix; for gene-only analysis "
                f"use scanpy directly on the gene_count.csv."
            )
    barcodes = _read_lines(bc_path)
    features = _read_lines(feat_path)
    raw = _read_mtx(mtx)
    feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
    tx_ad = _build_anndata(feat_by_cell, barcodes, features)
    mods["transcript"] = tx_ad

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

    # raw_barcodes must align with the canonical (post-alignment) cell
    # order — gene modality's order subset to the cross-modality
    # intersection. FLAMES emits CB-style barcodes verbatim in both
    # matrices, so obs_names ARE the raw BAM barcodes.
    _common_bc = set.intersection(*[set(ad.obs_names) for ad in mods.values()])
    _canonical_bc = [bc for bc in mods["gene"].obs_names if bc in _common_bc]

    ld = _build_long_data(
        mods,
        raw_barcodes=_canonical_bc,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_flames",
    )

    if load_qc_sidecar:
        for cand in ("barcode_stats.csv", "barcode_stats.csv.gz"):
            sidecar = path / cand
            if sidecar.exists():
                load_upstream_qc_sidecar(ld, sidecar, schema="flames")
                break

    return ld


def _read_flames_gene_matrix(path: Path) -> tuple[AnnData, str]:
    """Auto-detect the FLAMES gene-count format (CSV vs MTX triplet).

    Returns the gene AnnData plus the format string ("csv" / "mtx") for
    provenance bookkeeping. Raises :class:`FileNotFoundError` only after
    BOTH formats have been ruled out.
    """
    for name in ("gene_count.csv.gz", "gene_count.csv"):
        candidate = path / name
        if candidate.exists():
            df = pd.read_csv(candidate, index_col=0)
            ad = AnnData(
                X=sp.csr_matrix(df.T.values.astype(np.float32)),
                obs=pd.DataFrame(index=pd.Index(list(df.columns), name=None)),
                var=pd.DataFrame(index=pd.Index(list(df.index), name=None)),
            )
            return ad, "csv"
    for mtx_name in ("gene_count.mtx.gz", "gene_count.mtx"):
        mtx = path / mtx_name
        if not mtx.exists():
            continue
        bc = next(
            (path / n for n in ("gene_count.barcodes.txt", "gene_count.barcodes.tsv")
             if (path / n).exists()),
            None,
        )
        feat = next(
            (path / n for n in ("gene_count.features.txt", "gene_count.features.tsv")
             if (path / n).exists()),
            None,
        )
        if bc is None or feat is None:
            raise FileNotFoundError(
                f"FLAMES gene_count.mtx[.gz] found at {mtx} but the matching "
                f"gene_count.barcodes.{{txt,tsv}} / gene_count.features.{{txt,tsv}} "
                f"are absent. FLAMESv2 should emit all three; check the upstream run."
            )
        barcodes = _read_lines(bc)
        features = _read_lines(feat)
        raw = _read_mtx(mtx)
        feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
        return _build_anndata(feat_by_cell, barcodes, features), "mtx"
    raise FileNotFoundError(
        f"FLAMES gene matrix not found under {path}. Looked for "
        f"gene_count.csv[.gz] (FLAMESv1) and gene_count.mtx[.gz] + "
        f"gene_count.barcodes.txt + gene_count.features.txt (FLAMESv2)."
    )


# ---------------------------------------------------------------------------
# IsoQuant (single-cell mode, MTX triplet OR linear TSV)
# ---------------------------------------------------------------------------


def read_isoquant(
    path: str | Path,
    *,
    prefix: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Read IsoQuant single-cell output (linear TSV OR MTX triplet).

    Expected layouts (under ``path``)::

        # Default (≤ 100 groups): 3-column linear TSV
        <prefix>.gene_grouped_counts.linear.tsv[.gz]
        <prefix>.transcript_grouped_counts.linear.tsv[.gz]

        # Optional MTX triplet (when --counts_format mtx is used, or
        # when more than 100 groups force MTX):
        <prefix>.gene_grouped_counts.matrix.mtx[.gz]
        <prefix>.gene_grouped_counts.features.tsv[.gz]
        <prefix>.gene_grouped_counts.barcodes.tsv[.gz]
        <prefix>.transcript_grouped_counts.matrix.mtx[.gz]
        <prefix>.transcript_grouped_counts.features.tsv[.gz]
        <prefix>.transcript_grouped_counts.barcodes.tsv[.gz]

    The reader **prefers** linear TSV when present (IsoQuant's default
    output), and **falls back** to MTX automatically. Both formats
    survive auto-detection of the sample prefix.

    Parameters
    ----------
    path
        IsoQuant output directory.
    prefix
        Sample prefix. If None, auto-detected by looking at either
        ``*.gene_grouped_counts.linear.tsv[.gz]`` or
        ``*.gene_grouped_counts.matrix.mtx[.gz]``.
    gtf, build_catalog
        See :func:`read_flames`. IsoQuant does not ship a GTF in the
        output directory; pass it explicitly via ``gtf=``.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData` per the scLR Reader
        Contract; see :func:`read_flames` for full semantics.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"IsoQuant output directory not found: {path}")

    if prefix is None:
        prefix = _autodetect_isoquant_prefix(path)

    gene_ad = _load_isoquant_kind(path, prefix, "gene")
    mods: dict[str, AnnData] = {"gene": gene_ad}
    tx_ad = _load_isoquant_kind(path, prefix, "transcript")
    mods["transcript"] = tx_ad

    gtf_resolved = Path(gtf) if gtf is not None else None

    _common_bc = set.intersection(*[set(ad.obs_names) for ad in mods.values()])
    _canonical_bc = [bc for bc in mods["gene"].obs_names if bc in _common_bc]

    ld = _build_long_data(
        mods,
        raw_barcodes=_canonical_bc,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_isoquant",
    )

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


# ---------------------------------------------------------------------------
# wf-single-cell (ONT EPI2ME)
# ---------------------------------------------------------------------------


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

    _common_bc = set.intersection(*[set(ad.obs_names) for ad in mods.values()])
    _canonical_bc = [bc for bc in mods["gene"].obs_names if bc in _common_bc]

    ld = _build_long_data(
        mods,
        raw_barcodes=_canonical_bc,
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
    gene_count_col: str = "count",
    iso_count_col: str = "counts_weighed",
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Read a Scywalker output directory.

    Scywalker (per its ``README.md``) emits two surfaces per sample:

    1. **10x MEX directories** — ``sc_gene_counts_{state}-...-<sample>.10x/``
       and ``sc_isoform_counts_{state}-...-<sample>.weighed_count.10x/``.
       These are standard ``matrix.mtx + barcodes.tsv + features.tsv``
       triplets and round-trip cleanly. **Preferred** by this reader.
    2. **Long-form ``.tsv.zst`` files** — one row per (cell, gene) with
       multiple count flavors: ``count`` / ``nicount`` / ``maxcount`` /
       ``uniquecount`` (genes) and ``counts_weighed`` / ``counts_unique``
       / ``counts_strict`` / ``counts_aweighed`` / ``counts_aunique`` /
       ``counts_astrict`` (isoforms). Used as a fallback when the 10x
       directory is absent, with the count flavor chosen by the
       ``gene_count_col`` / ``iso_count_col`` kwargs.

    Earlier versions of this reader assumed wide-format TSV and treated
    every column as a cell — that produced wildly wrong matrices on
    real scywalker output. The current reader auto-detects the format
    and refuses to pivot on the wrong axis.

    Parameters
    ----------
    path
        Scywalker output directory.
    sample
        Sample name (last token of the filename). If None, auto-detected
        when exactly one sample's outputs are present.
    filtered
        If True (default), load the ``_filtered`` variant; if False,
        the ``_raw`` variant (skipped emptydrops).
    gene_count_col
        Which count column to use when falling back to the long-form
        gene TSV. Default ``"count"`` (multimapper-weighted).
    iso_count_col
        Same for the isoform long-form TSV. Default ``"counts_weighed"``
        (matches what the ``.weighed_count.10x`` MEX dir contains).
    gtf, build_catalog
        See :func:`read_flames`.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData` per the scLR Reader
        Contract; see :func:`read_flames` for full semantics.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Scywalker directory not found: {path}")

    state = "filtered" if filtered else "raw"
    sample = sample or _autodetect_scywalker_sample(path, state)

    gene_ad = _load_scywalker_gene(
        path, state=state, sample=sample, count_col=gene_count_col
    )
    mods: dict[str, AnnData] = {"gene": gene_ad}
    tx_ad = _load_scywalker_iso(
        path, state=state, sample=sample, count_col=iso_count_col
    )
    mods["transcript"] = tx_ad

    gtf_resolved = Path(gtf) if gtf is not None else None

    _common_bc = set.intersection(*[set(ad.obs_names) for ad in mods.values()])
    _canonical_bc = [bc for bc in mods["gene"].obs_names if bc in _common_bc]

    ld = _build_long_data(
        mods,
        raw_barcodes=_canonical_bc,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_scywalker",
    )

    return ld


def _autodetect_scywalker_sample(path: Path, state: str) -> str:
    """Find the sample tag from either the .tsv.zst or .10x outputs."""
    pat_tsv = re.compile(rf"^sc_gene_counts_{state}-.*-(.+)\.tsv\.zst$")
    pat_10x = re.compile(rf"^sc_gene_counts_{state}-.*-(.+)\.10x$")
    candidates: set[str] = set()
    for p in path.glob(f"sc_gene_counts_{state}-*.tsv.zst"):
        m = pat_tsv.match(p.name)
        if m:
            candidates.add(m.group(1))
    for d in path.glob(f"sc_gene_counts_{state}-*.10x"):
        m = pat_10x.match(d.name)
        if m:
            candidates.add(m.group(1))
    if not candidates:
        raise FileNotFoundError(
            f"could not autodetect Scywalker sample in {path}: no "
            f"sc_gene_counts_{state}-*.{{tsv.zst,10x}} files / dirs found."
        )
    if len(candidates) > 1:
        raise ValueError(
            f"multiple Scywalker samples in {path}: {sorted(candidates)!r}. "
            f"Pass sample= explicitly."
        )
    return next(iter(candidates))


def _load_scywalker_gene(
    path: Path, *, state: str, sample: str, count_col: str
) -> AnnData:
    """Load gene-level scywalker counts; prefer the 10x MEX dir, fall back to long TSV."""
    for mex_dir in path.glob(f"sc_gene_counts_{state}-*-{sample}.10x"):
        if mex_dir.is_dir():
            return _read_mex_dir(mex_dir)
    matches = list(path.glob(f"sc_gene_counts_{state}-*-{sample}.tsv.zst"))
    if not matches:
        raise FileNotFoundError(
            f"Scywalker gene counts not found for sample={sample!r} under {path}. "
            f"Looked for ``sc_gene_counts_{state}-*-{sample}.10x/`` or "
            f"``sc_gene_counts_{state}-*-{sample}.tsv.zst``."
        )
    return _scywalker_long_to_anndata(
        matches[0], cell_col="cell",
        feature_col="gene_id", count_col=count_col, kind="gene",
    )


def _load_scywalker_iso(
    path: Path, *, state: str, sample: str, count_col: str
) -> AnnData:
    """Load isoform-level scywalker counts; prefer the .weighed_count.10x MEX dir."""
    # scywalker uses ``.weighed_count.10x`` suffix on the isoform side.
    for mex_dir in path.glob(
        f"sc_isoform_counts_{state}-*-{sample}.{count_col}.10x"
    ):
        if mex_dir.is_dir():
            return _read_mex_dir(mex_dir)
    # Also accept the generic ``.10x`` directory (older runs).
    for mex_dir in path.glob(f"sc_isoform_counts_{state}-*-{sample}.10x"):
        if mex_dir.is_dir():
            return _read_mex_dir(mex_dir)
    matches = list(path.glob(f"sc_isoform_counts_{state}-*-{sample}.tsv.zst"))
    if not matches:
        raise FileNotFoundError(
            f"Scywalker isoform counts not found for sample={sample!r} under {path}. "
            f"Looked for ``sc_isoform_counts_{state}-*-{sample}.{count_col}.10x/`` "
            f"or ``sc_isoform_counts_{state}-*-{sample}.tsv.zst``."
        )
    return _scywalker_long_to_anndata(
        matches[0], cell_col="cell",
        # The scywalker isoform TSV uses ``transcript`` or ``transcript_id``
        # depending on the version; try both via a small fall-through.
        feature_col="transcript_id", count_col=count_col, kind="isoform",
    )


def _scywalker_long_to_anndata(
    tsv_path: Path,
    *,
    cell_col: str,
    feature_col: str,
    count_col: str,
    kind: Literal["gene", "isoform"],
) -> AnnData:
    """Pivot a scywalker long-form (.tsv.zst) into cells × features AnnData.

    The scywalker schema has the cell barcode in ``cell``, a feature
    identifier in ``gene_id`` (genes) or ``transcript`` /
    ``transcript_id`` (isoforms), and one count per row. Multiple
    count flavors live as separate columns; the caller picks
    ``count_col`` (default ``"count"`` / ``"counts_weighed"``).
    """
    df = _read_zst_tsv(tsv_path, index_col=None)
    # Isoform feature-column name varies across scywalker versions.
    if feature_col not in df.columns:
        if kind == "isoform":
            for alt in ("transcript", "isoform", "transcript_name"):
                if alt in df.columns:
                    feature_col = alt
                    break
    required = (cell_col, feature_col, count_col)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"scywalker long-form TSV {tsv_path.name} missing required "
            f"columns {missing!r}; saw {list(df.columns)!r}."
        )
    df[cell_col] = df[cell_col].astype(str)
    df[feature_col] = df[feature_col].astype(str)
    features = df[feature_col].drop_duplicates().tolist()
    cells = df[cell_col].drop_duplicates().tolist()
    feat_to_idx = {f: i for i, f in enumerate(features)}
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    rows = df[cell_col].map(cell_to_idx).to_numpy()
    cols = df[feature_col].map(feat_to_idx).to_numpy()
    vals = df[count_col].astype(np.float32).to_numpy()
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


# ---------------------------------------------------------------------------
# sicelore (v2) — includes junction matrix
# ---------------------------------------------------------------------------


def read_sicelore(
    path: str | Path,
    *,
    prefix: str | None = None,
    load_junctions: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
    load_qc_sidecar: bool = True,
) -> LongData:
    """Read a sicelore v2 IsoformMatrix output directory.

    Expected files (under ``path``)::

        <prefix>_genematrix.txt   — gene × cell matrix
        <prefix>_isomatrix.txt    — transcript × cell matrix
        <prefix>_juncmatrix.txt   — junction × cell matrix (optional;
                                    skipped when load_junctions=False)

    All files are plain TSV with the feature ID in the first column and
    cell barcodes as the remaining column headers.

    Parameters
    ----------
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :class:`~lrdata.LongData` per the scLR Reader
        Contract; see :func:`read_flames` for full semantics.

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

    gene_file = _resolve_sicelore_file(path, prefix, "genematrix")
    gene_df = _read_sicelore_table(gene_file)
    gene_ad = _from_wide_table(gene_df)
    mods: dict[str, AnnData] = {"gene": gene_ad}

    iso_file = _resolve_sicelore_file(path, prefix, "isomatrix")
    iso_df = _read_sicelore_table(iso_file)
    mods["transcript"] = _from_wide_table(iso_df)

    if load_junctions:
        jc_file = _resolve_sicelore_file(path, prefix, "juncmatrix")
        jc_df = _read_sicelore_table(jc_file)
        mods["junction"] = _from_wide_table(jc_df)

    gtf_resolved = Path(gtf) if gtf is not None else None

    _common_bc = set.intersection(*[set(ad.obs_names) for ad in mods.values()])
    _canonical_bc = [bc for bc in mods["gene"].obs_names if bc in _common_bc]

    ld = _build_long_data(
        mods,
        raw_barcodes=_canonical_bc,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_sicelore",
    )

    if load_qc_sidecar:
        for cand in ("BC_metrics.txt", "BC_metrics.txt.gz", f"{prefix}_BC_metrics.txt"):
            sc = path / cand
            if sc.exists():
                load_upstream_qc_sidecar(ld, sc, schema="sicelore")
                break

    return ld


_SICELORE_LABELS: dict[str, str] = {
    "genematrix": "gene matrix",
    "isomatrix": "isoform matrix",
    "juncmatrix": "junction matrix",
}


def _resolve_sicelore_file(path: Path, prefix: str, suffix: str) -> Path:
    """Find ``<prefix>_<suffix>.txt`` or ``.txt.gz``.

    sicelore v2 emits plain ``.txt``; some pipelines gzip after the fact
    to save space. Either is acceptable.
    """
    for ext in (".txt", ".txt.gz"):
        p = path / f"{prefix}_{suffix}{ext}"
        if p.exists():
            return p
    label = _SICELORE_LABELS.get(suffix, suffix)
    hint = " (Pass load_junctions=False to skip.)" if suffix == "juncmatrix" else ""
    raise FileNotFoundError(
        f"sicelore {label} not found under {path}: looked for "
        f"{prefix}_{suffix}.txt and .txt.gz.{hint}"
    )


def _read_sicelore_table(file: Path) -> pd.DataFrame:
    """Read a sicelore wide TSV, transparently handling ``.gz`` compression."""
    if str(file).endswith(".gz"):
        return pd.read_csv(file, sep="\t", index_col=0, compression="gzip")
    return pd.read_csv(file, sep="\t", index_col=0)


def _autodetect_sicelore_prefix(path: Path) -> str:
    plain = list(path.glob("*_genematrix.txt"))
    gz = list(path.glob("*_genematrix.txt.gz"))
    candidates = plain + gz
    if not candidates:
        raise FileNotFoundError(
            f"could not autodetect sicelore prefix in {path}: no "
            f"*_genematrix.txt[.gz] files found."
        )
    if len(candidates) > 1:
        prefixes = sorted({
            p.name.replace("_genematrix.txt.gz", "").replace("_genematrix.txt", "")
            for p in candidates
        })
        if len(prefixes) > 1:
            raise ValueError(
                f"multiple sicelore prefixes in {path}: {prefixes!r}. "
                f"Pass prefix= explicitly."
            )
    return (
        candidates[0]
        .name.replace("_genematrix.txt.gz", "")
        .replace("_genematrix.txt", "")
    )


def _from_wide_table(df: pd.DataFrame) -> AnnData:
    """Convert a feature × cell wide table (DataFrame) to a cells × features AnnData."""
    return AnnData(
        X=sp.csr_matrix(df.T.values.astype(np.float32)),
        obs=pd.DataFrame(index=pd.Index(list(df.columns), name=None)),
        var=pd.DataFrame(index=pd.Index(list(df.index), name=None)),
    )


# ---------------------------------------------------------------------------
# SCALPEL — APA modality reader
# ---------------------------------------------------------------------------


def read_scalpel(
    path: str | Path,
    *,
    sample: str | None = None,
    ldata: "LongData | None" = None,
    catalog: "TranscriptCatalog | None" = None,
    int_round: bool = True,
) -> AnnData:
    """Read SCALPEL ``<sample>_APADGE.txt`` into a ``mod["apa"]`` AnnData.

    SCALPEL's APA-aware DGE format (one row per ``<gene>***<transcript>``
    polyA-resolved feature, columns are cell barcodes; see SCALPEL
    ``src/merge_DGE_PRED.R``) is the input to this reader.

    Parameters
    ----------
    path
        SCALPEL output directory **or** the ``*_APADGE.txt`` file
        directly. When a directory is supplied, exactly one
        ``*_APADGE.txt`` must be present (or ``sample=`` must be set).
    sample
        Sample prefix when ``path`` is a directory with multiple files
        and you need to pick one. The selected file is
        ``<path>/<sample>_APADGE.txt``.
    ldata
        Optional :class:`LongData`. When provided:

        - cells are intersected with ``ldata.mod['gene'].obs_names`` (order
          forced to match);
        - the resulting AnnData is attached as ``ldata.mod['apa']``.

        When ``None``, the reader returns a standalone AnnData and the
        caller is responsible for attaching it (typically via
        ``ldata.mod['apa'] = ad``).
    catalog
        Optional :class:`TranscriptCatalog`. When provided, used to
        populate ``utr_length`` (3' UTR length per transcript) and
        ``chrom`` / ``strand`` for the resulting AnnData's ``var``.
        Without a catalog, ``utr_length`` is NaN and chrom/strand are
        empty — the rest of the contract still holds.
    int_round
        SCALPEL emits ``tr_counts = tr_prob × counts`` (float). When
        True (default), round to the nearest int32 — the modality is
        registered as count-like (sparse int) and this matches the
        downstream APA DTU machinery's expectation. Set False to
        preserve the float weights (and store them as float32 sparse).

    Returns
    -------
    AnnData
        Cells × polyA-sites (sparse), with VAR_APA_COLS-complete var
        and ``counts`` / ``proportion`` layers.

    Raises
    ------
    FileNotFoundError
        Path / file does not exist.
    ValueError
        Multiple ``*_APADGE.txt`` candidates without a ``sample=``
        disambiguator; or the file is malformed (missing the
        gene***transcript separator on any row).
    """
    apa_file = _resolve_scalpel_file(Path(path), sample=sample)
    raw = pd.read_csv(apa_file, sep="\t", index_col=0)

    if raw.empty:
        raise ValueError(
            f"read_scalpel: {apa_file} parsed to an empty DataFrame."
        )

    # SCALPEL row IDs: "<gene_name>***<transcript_name>".
    gene_names, tx_names = _split_scalpel_index(raw.index.astype(str))

    cells_in = list(raw.columns)
    # SCALPEL stores features (rows) × cells (cols); transpose for AnnData.
    values = raw.to_numpy()
    if int_round:
        values = np.round(values).astype(np.int32)
        X = sp.csr_matrix(values.T)
    else:
        X = sp.csr_matrix(values.T.astype(np.float32))

    gene_id_arr, chrom_arr, strand_arr, utr_len_arr, polya_pos_arr = (
        _enrich_scalpel_var(gene_names, tx_names, catalog)
    )

    # Stable, content-derived var IDs:
    # "<gene_id_or_name>:<tx_name>". The raw "GENE***TX" ID is preserved
    # in `var["scalpel_id"]` so the user can join back if needed.
    canonical_ids = [
        f"{g or gn}:{t}" for g, gn, t in zip(gene_id_arr, gene_names, tx_names)
    ]
    var = pd.DataFrame(index=pd.Index(canonical_ids, name=None))
    var["gene_id"] = gene_id_arr
    var["gene_name"] = gene_names
    var["transcript_id"] = tx_names
    var["chrom"] = chrom_arr
    var["polya_position"] = polya_pos_arr
    var["strand"] = strand_arr
    var["utr_length"] = utr_len_arr
    var["ip_motif"] = False  # SCALPEL already filters internal priming upstream
    var["scalpel_id"] = list(raw.index.astype(str))

    from sclr.bam.apa import VAR_APA_COLS
    ordered = [c for c in VAR_APA_COLS if c in var.columns] + [
        c for c in var.columns if c not in VAR_APA_COLS
    ]
    var = var[ordered]

    obs = pd.DataFrame(index=pd.Index(cells_in, name=None))

    # Proportion layer: per cell, sites within a gene sum to 1.
    proportion = _apa_proportion_within_gene(X, gene_id_arr if any(gene_id_arr) else gene_names)

    apa_ad = AnnData(
        X=X, obs=obs, var=var,
        layers={"counts": X.copy(), "proportion": proportion},
    )

    if ldata is not None:
        ref_cells = list(ldata.mod['gene'].obs_names)
        common = [c for c in ref_cells if c in set(cells_in)]
        if not common:
            raise ValueError(
                f"read_scalpel: no overlap between SCALPEL cells "
                f"(n={len(cells_in)}) and ldata.mod['gene'].obs_names "
                f"(n={len(ref_cells)})."
            )
        apa_ad = apa_ad[common].copy()
        # LongData validation requires obs_name set equality with ldata.mod['gene'];
        # cells in ldata but absent from SCALPEL get a zero row.
        full = _reindex_with_zero_rows(apa_ad, ref_cells)
        ldata.mod['apa'] = full
        return full

    return apa_ad


def _resolve_scalpel_file(path: Path, *, sample: str | None) -> Path:
    """Locate the *_APADGE.txt file for SCALPEL output.

    Accepts a file directly OR a directory containing exactly one
    ``*_APADGE.txt`` (or with a ``sample=`` disambiguator).
    """
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"SCALPEL path not found: {path}")
    if sample is not None:
        candidate = path / f"{sample}_APADGE.txt"
        if not candidate.exists():
            raise FileNotFoundError(
                f"SCALPEL: {candidate} not found (sample={sample!r})."
            )
        return candidate
    candidates = sorted(path.glob("*_APADGE.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"SCALPEL: no *_APADGE.txt files in {path}."
        )
    if len(candidates) > 1:
        names = [c.name for c in candidates]
        raise ValueError(
            f"SCALPEL: multiple APADGE files in {path}: {names!r}. "
            f"Pass sample= explicitly."
        )
    return candidates[0]


def _split_scalpel_index(idx: pd.Index) -> tuple[list[str], list[str]]:
    """Split SCALPEL ``<gene>***<transcript>`` row IDs into parallel arrays.

    Raises if any row is missing the separator — we do NOT silently
    treat malformed rows as gene-only / tx-only entries.
    """
    SEP = "***"
    genes: list[str] = []
    txs: list[str] = []
    bad: list[str] = []
    for s in idx:
        if SEP not in s:
            bad.append(s)
            continue
        g, t = s.split(SEP, 1)
        genes.append(g)
        txs.append(t)
    if bad:
        head = ", ".join(bad[:3])
        raise ValueError(
            f"read_scalpel: {len(bad)} row IDs missing '{SEP}' separator "
            f"(first few: {head}). SCALPEL APADGE rows MUST be of the form "
            f"'<gene_name>***<transcript_name>'."
        )
    return genes, txs


def _enrich_scalpel_var(
    gene_names: list[str],
    tx_names: list[str],
    catalog: "TranscriptCatalog | None",
) -> tuple[list[str], list[str], list[str], list[float], list[float]]:
    """Look up gene_id / chrom / strand / utr_length from the catalog.

    Returns five parallel arrays. Missing entries are filled with
    ``""`` (strings) or ``NaN`` (floats). UTR length is the length of
    the longest 3'UTR exon for the transcript when ``catalog.utr`` is
    populated; polya_position is the transcript's 3'-most end coord.
    """
    n = len(gene_names)
    gene_ids = [""] * n
    chroms = [""] * n
    strands = [""] * n
    utr_lens: list[float] = [np.nan] * n
    polya_pos: list[float] = [np.nan] * n
    if catalog is None:
        return gene_ids, chroms, strands, utr_lens, polya_pos

    if "name" in catalog.genes.columns:
        name_to_id = dict(
            zip(catalog.genes["name"].astype(str), catalog.genes.index.astype(str))
        )
    else:
        name_to_id = {}
    tx_meta: dict[str, tuple[str, str, int]] = {}
    for tx_id, row in catalog.transcripts[["chrom", "strand", "end", "start"]].iterrows():
        # 3' end is genomic end on +, genomic start on -.
        end_pos = int(row["end"]) if row["strand"] == "+" else int(row["start"])
        tx_meta[str(tx_id)] = (str(row["chrom"]), str(row["strand"]), end_pos)

    utr_lookup: dict[str, int] = {}
    if catalog.utr is not None and not catalog.utr.empty:
        # Either an explicit "utr3"/"utr5" column or just "utr" — degrade
        # to total UTR length if 3'/5' partition unavailable.
        utr_df = catalog.utr
        if "kind" in utr_df.columns:
            utr3 = utr_df[utr_df["kind"].astype(str).str.contains("3", case=False, na=False)]
        elif "type" in utr_df.columns:
            utr3 = utr_df[utr_df["type"].astype(str).str.contains("3", case=False, na=False)]
        else:
            utr3 = utr_df
        if not utr3.empty and "tx_id" in utr3.columns:
            spans = (utr3["end"].astype(int) - utr3["start"].astype(int)).clip(lower=0)
            utr_lookup = (
                spans.groupby(utr3["tx_id"].astype(str))
                .sum()
                .to_dict()
            )

    for i, (gn, tx) in enumerate(zip(gene_names, tx_names)):
        gid = name_to_id.get(gn, "")
        gene_ids[i] = gid
        meta = tx_meta.get(tx)
        if meta is not None:
            chroms[i], strands[i], polya = meta
            polya_pos[i] = float(polya)
        utr_len = utr_lookup.get(tx)
        if utr_len is not None:
            utr_lens[i] = float(utr_len)
    return gene_ids, chroms, strands, utr_lens, polya_pos


def _apa_proportion_within_gene(
    counts: sp.csr_matrix, group_keys: list[str]
) -> sp.csr_matrix:
    """Per (cell, gene) row-sum normalize. Same as bam.apa._normalize_proportion."""
    from collections import defaultdict
    if not any(group_keys):
        return sp.csr_matrix(counts.shape, dtype=np.float32)
    dense = counts.toarray().astype(np.float32, copy=False)
    out = np.zeros_like(dense, dtype=np.float32)
    by_gene: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(group_keys):
        if g:
            by_gene[g].append(i)
    for cols in by_gene.values():
        block = dense[:, cols]
        row_sums = block.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, cols] = np.where(row_sums > 0, block / row_sums, 0.0)
    return sp.csr_matrix(out)


def _reindex_with_zero_rows(adata: AnnData, target_obs_names: list[str]) -> AnnData:
    """Reindex ``adata`` to ``target_obs_names``; missing rows become zero.

    Used when a derived modality covers fewer cells than ``ldata.mod['gene']``;
    LongData validation requires obs_name set equality. Returns a NEW
    AnnData; the original is untouched.
    """
    target_set = set(target_obs_names)
    present = set(adata.obs_names)
    missing = [c for c in target_obs_names if c not in present]
    if not missing:
        return adata[target_obs_names].copy()

    n_target = len(target_obs_names)
    n_vars = adata.n_vars
    if sp.issparse(adata.X):
        out_X = sp.lil_matrix((n_target, n_vars), dtype=adata.X.dtype)
        present_idx = {c: i for i, c in enumerate(adata.obs_names)}
        rows_to_copy = []
        src_rows = []
        for i, c in enumerate(target_obs_names):
            if c in present_idx:
                rows_to_copy.append(i)
                src_rows.append(present_idx[c])
        if rows_to_copy:
            block = adata.X[src_rows]
            for j, dst in enumerate(rows_to_copy):
                out_X[dst] = block[j]
        new_X = sp.csr_matrix(out_X)
    else:
        new_X = np.zeros((n_target, n_vars), dtype=adata.X.dtype)
        present_idx = {c: i for i, c in enumerate(adata.obs_names)}
        for i, c in enumerate(target_obs_names):
            si = present_idx.get(c)
            if si is not None:
                new_X[i] = adata.X[si]

    new_layers = {}
    for lk, lv in adata.layers.items():
        if sp.issparse(lv):
            tmp = sp.lil_matrix((n_target, n_vars), dtype=lv.dtype)
            present_idx = {c: i for i, c in enumerate(adata.obs_names)}
            rows_to_copy = []
            src_rows = []
            for i, c in enumerate(target_obs_names):
                if c in present_idx:
                    rows_to_copy.append(i)
                    src_rows.append(present_idx[c])
            if rows_to_copy:
                block = lv[src_rows]
                for j, dst in enumerate(rows_to_copy):
                    tmp[dst] = block[j]
            new_layers[lk] = sp.csr_matrix(tmp)
        else:
            arr = np.zeros((n_target, n_vars), dtype=lv.dtype)
            present_idx = {c: i for i, c in enumerate(adata.obs_names)}
            for i, c in enumerate(target_obs_names):
                si = present_idx.get(c)
                if si is not None:
                    arr[i] = lv[si]
            new_layers[lk] = arr

    obs = pd.DataFrame(index=pd.Index(target_obs_names, name=None))
    for col in adata.obs.columns:
        obs[col] = adata.obs.reindex(target_obs_names)[col].to_numpy()
    return AnnData(X=new_X, obs=obs, var=adata.var.copy(), layers=new_layers)


# ---------------------------------------------------------------------------
# Short-read companion modality (mod["gene_sr"])
# ---------------------------------------------------------------------------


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
    ref_cells = list(ldata.mod['gene'].obs_names)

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


# ---------------------------------------------------------------------------
# oarfish — quantification-only reader (feeds pp.refit_quantification)
# ---------------------------------------------------------------------------


def read_oarfish(
    path: str | Path,
    *,
    prefix: str = "oarfish",
    load_infreps: bool = True,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> AnnData:
    """Load an oarfish single-cell quantification into a transcript AnnData.

    Quantification-only: returns an :class:`anndata.AnnData` (cells ×
    transcripts), NOT a :class:`LongData`. Feed the result into
    :func:`sclr.pp.refit_quantification` to merge with a
    detection-derived catalog (typically IsoQuant or FLAMES).

    Expected layout (under ``path``)::

        <prefix>.count.mtx[.gz]      # MTX: transcripts × cells (or transposed)
        <prefix>.barcodes.txt        # one barcode per line
        <prefix>.features.txt        # one transcript ID per line
        <prefix>.infreps.npz         # OPTIONAL inferential replicates
                                     # (n_reps, n_cells, n_tx); used by
                                     # weighted_avg refit mode

    Parameters
    ----------
    path
        oarfish output directory.
    prefix
        Filename prefix (default ``"oarfish"``; ``"oarfish.count.mtx"``
        etc.). Some pipelines emit different prefixes; override here.
    load_infreps
        When True, attach inferential replicates as
        ``adata.uns["infreps"]`` (a 3-D array). Silent when no
        ``.infreps.npz`` is found.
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
        ``X`` is sparse float32; ``var_names`` = transcript IDs;
        ``obs_names`` = cell barcodes. Optional ``uns["infreps"]``.
        ``var["oarfish_source"]`` records the matrix filename.

    Raises
    ------
    FileNotFoundError
        Required ``.count.mtx`` / ``.barcodes.txt`` / ``.features.txt``
        missing.
    """
    if catalog is not None:
        raise ValueError(
            "read_oarfish returns AnnData and cannot attach a "
            "TranscriptCatalog. Pass catalog= to a LongData-building reader "
            "or to the downstream refit step."
        )
    if bam_path is not None:
        raise ValueError(
            "read_oarfish returns AnnData and cannot store BAM provenance. "
            "Attach BAMs to LongData via the reader's bam_path= or "
            "LongData.add_bam(...)."
        )

    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"oarfish output dir not found: {path}")
    mtx = next(
        (path / f"{prefix}.count.mtx{ext}" for ext in ("", ".gz")
         if (path / f"{prefix}.count.mtx{ext}").exists()),
        None,
    )
    bc = next(
        (path / f"{prefix}.barcodes.txt{ext}" for ext in ("", ".gz")
         if (path / f"{prefix}.barcodes.txt{ext}").exists()),
        None,
    )
    feat = next(
        (path / f"{prefix}.features.txt{ext}" for ext in ("", ".gz")
         if (path / f"{prefix}.features.txt{ext}").exists()),
        None,
    )
    missing = [name for name, p in (
        ("count.mtx", mtx), ("barcodes.txt", bc), ("features.txt", feat)
    ) if p is None]
    if missing:
        raise FileNotFoundError(
            f"read_oarfish: missing {missing} under {path} (prefix={prefix!r})."
        )
    barcodes = _read_lines(bc)
    features = _read_lines(feat)
    raw = _read_mtx(mtx)
    feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
    ad = _build_anndata(feat_by_cell, barcodes, features)
    ad.var["oarfish_source"] = mtx.name

    if load_infreps:
        npz = path / f"{prefix}.infreps.npz"
        if npz.exists():
            data = np.load(npz)
            arr = None
            if "infreps" in data.files:
                arr = data["infreps"]
            else:
                for key in data.files:
                    cand = data[key]
                    if cand.ndim == 3 and cand.shape[1:] == (len(barcodes), len(features)):
                        arr = cand
                        break
            if arr is not None:
                ad.uns["infreps"] = arr

    if sample_name is not None:
        ad.obs[sample_col] = sample_name
        ad.obs["raw_barcode"] = list(ad.obs_names)
    if sample_meta is not None:
        if sample_name is None:
            raise ValueError(
                "read_oarfish: sample_meta requires sample_name to be set."
            )
        ad.uns.setdefault("sample_meta", {})[sample_name] = dict(sample_meta)

    return ad


# ---------------------------------------------------------------------------
# scTaILoR-seq targeted panel — read_isoquant + on-panel QC
# ---------------------------------------------------------------------------


def read_targeted_panel(
    path: str | Path,
    panel_bed: str | Path,
    *,
    prefix: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Read a targeted-panel IsoQuant run + panel BED (scTaILoR-seq layout).

    This is :func:`read_isoquant` plus on-panel QC bookkeeping:

      - ``mod["gene"].var["on_panel"]`` (bool) — gene overlaps a panel region.
      - ``mod["transcript"].var["on_panel"]`` (bool) — the host gene is on panel.
      - ``mod["gene"].obs["on_target_frac"]`` — per-cell on-panel reads /
        total reads.
      - ``ldata.uns["panel"]`` — dict with ``genes`` (list[str] of panel
        gene IDs / names) and ``bed_path`` (str).

    Parameters
    ----------
    path
        IsoQuant output directory.
    panel_bed
        Panel BED file: tab-separated, ``chrom\\tstart\\tend\\tname`` per
        row (the ``name`` field is interpreted as the gene name/id).
        Optional 5th column is ignored.
    prefix, gtf, build_catalog
        Forwarded to :func:`read_isoquant`.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :func:`read_isoquant` (and thence to
        :class:`~lrdata.LongData`) per the scLR Reader Contract.
    """
    ld = read_isoquant(
        path, prefix=prefix, gtf=gtf, build_catalog=build_catalog,
        catalog=catalog, bam_path=bam_path, sample_name=sample_name,
        sample_col=sample_col, sample_meta=sample_meta,
    )
    panel_bed = Path(panel_bed)
    if not panel_bed.exists():
        raise FileNotFoundError(f"panel BED not found: {panel_bed}")
    panel_df = _read_panel_bed(panel_bed)
    panel_names = set(panel_df["name"].astype(str))
    # Match panel entries against either var index (gene_id) or var["gene_name"].
    gene_var = ld.mod['gene'].var
    is_on_panel_gene = pd.Series(
        gene_var.index.astype(str).isin(panel_names), index=gene_var.index,
    )
    if "gene_name" in gene_var.columns:
        is_on_panel_gene = (
            is_on_panel_gene
            | gene_var["gene_name"].astype(str).isin(panel_names)
        )
    ld.mod['gene'].var["on_panel"] = is_on_panel_gene.to_numpy()

    if "gene_id" in ld.mod['transcript'].var.columns:
        host_on_panel = ld.mod['transcript'].var["gene_id"].astype(str).isin(
            set(gene_var.index[is_on_panel_gene].astype(str))
        )
        ld.mod['transcript'].var["on_panel"] = host_on_panel.to_numpy()
    else:
        ld.mod['transcript'].var["on_panel"] = False

    X_gene = ld.mod['gene'].X
    X_dense = X_gene.toarray() if sp.issparse(X_gene) else np.asarray(X_gene)
    total = X_dense.sum(axis=1)
    on = X_dense[:, is_on_panel_gene.to_numpy()].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(total > 0, on / total, np.nan)
    ld.mod['gene'].obs["on_target_frac"] = frac
    ld.mod['gene'].obs["n_panel_genes"] = (
        (X_dense[:, is_on_panel_gene.to_numpy()] > 0).sum(axis=1)
    )

    ld.uns["panel"] = {
        "genes": sorted(panel_names),
        "bed_path": str(panel_bed),
    }
    return ld


def _read_panel_bed(panel_bed: Path) -> pd.DataFrame:
    """Parse a 4-column BED (chrom / start / end / name)."""
    df = pd.read_csv(
        panel_bed, sep="\t", header=None,
        names=["chrom", "start", "end", "name"],
        usecols=[0, 1, 2, 3],
        dtype={"chrom": str, "start": int, "end": int, "name": str},
    )
    if df.empty:
        raise ValueError(f"read_targeted_panel: panel BED is empty: {panel_bed}.")
    return df
