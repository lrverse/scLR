"""``sclr.read_*`` reader — scywalker."""

from __future__ import annotations
import io as _io
import re
from pathlib import Path
from typing import Any, Literal, Mapping
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog
from sclr.core._reader_utils import (
    _build_long_data,
    _read_mex_dir,
)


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

    return _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf_resolved,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
        sample_meta=sample_meta,
        reader_name="read_scywalker",
    )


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
