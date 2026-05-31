"""Upstream-pipeline QC sidecar loader for ``read_*`` functions.

Each upstream long-read pipeline (FLAMES, sicelore, wf-single-cell)
emits a conventionally-named per-cell QC file alongside its count
matrices. :func:`load_upstream_qc_sidecar` reads it and merges its
columns onto a modality's ``obs`` with a configurable prefix.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lrdata import LongData


def load_upstream_qc_sidecar(
    ldata: LongData,
    path: Path,
    *,
    schema: str,
    barcode_col: str | None = None,
    obs_prefix: str = "upstream_",
    modality: str = "gene",
) -> int:
    """Load a per-cell QC table into ``ldata.mod[modality].obs``.

    Each pipeline emits its own conventionally-named file:

    - **FLAMES** ``barcode_stats.csv`` — columns include ``barcode``,
      ``CB``, ``num_reads``, ``num_full_length``, etc.
    - **sicelore** ``BC_metrics.txt`` — TSV; first column is the
      barcode.
    - **wf-single-cell** ``read_summary.tsv`` — per-cell read counts
      and quality.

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
    schema
        One of ``"flames"`` / ``"sicelore"`` / ``"wf"`` / ``"auto"`` —
        controls separator and default barcode column.
    barcode_col
        Override the barcode column name if the schema's default isn't
        right.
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
        ``schema`` unknown, or the barcode column can't be located.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"upstream QC sidecar not found: {path}")
    sep, default_bc = _sidecar_dialect(schema)
    df = pd.read_csv(path, sep=sep)
    bc_col = barcode_col or _resolve_barcode_col(df, default_bc)
    df[bc_col] = df[bc_col].astype(str)

    ad = ldata.mod[modality]
    cells = list(ad.obs_names)
    sub = df.set_index(bc_col).reindex(cells)
    matched = int((~sub.iloc[:, 0].isna()).sum()) if len(sub.columns) else 0
    for col in sub.columns:
        ad.obs[obs_prefix + col] = sub[col].to_numpy()
    return matched


def _sidecar_dialect(schema: str) -> tuple[str, str]:
    """Return ``(sep, default_barcode_col)`` for the named pipeline."""
    schema = schema.lower()
    if schema == "flames":
        return ",", "barcode"
    if schema == "sicelore":
        return "\t", "barcode"
    if schema in ("wf", "wf-single-cell", "wf_single_cell"):
        return "\t", "barcode"
    if schema == "auto":
        return "\t", "barcode"
    raise ValueError(
        f"_sidecar_dialect: unknown schema={schema!r}. "
        f"Expected 'flames', 'sicelore', 'wf', or 'auto'."
    )


def _resolve_barcode_col(df: pd.DataFrame, default: str) -> str:
    if default in df.columns:
        return default
    for cand in ("barcode", "CB", "cell", "cell_id", "BC"):
        if cand in df.columns:
            return cand
    raise ValueError(
        f"load_upstream_qc_sidecar: cannot find a barcode column in "
        f"{list(df.columns)!r}. Pass barcode_col= explicitly."
    )
