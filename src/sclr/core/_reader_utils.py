"""Cross-cutting reader helpers: multi-sample dispatch, provenance,
upstream-QC sidecars.

DESIGN §3.1 / §3.3 / §3.4. All ``read_*`` functions consume these via:

  - :func:`accepts_multi_sample` decorator — dispatches ``dict[label, path]``
    inputs to per-sample reader calls and concatenates the results.
  - :func:`write_provenance` — writes a structured per-modality
    block under ``uns["provenance"]`` recording what tool produced
    the data, when, with which inputs.
  - :func:`load_upstream_qc_sidecar` — best-effort loader for per-cell
    QC tables emitted by FLAMES / sicelore / wf-single-cell; missing
    files are silent (the QC tables are optional artifacts).

The helpers are deliberately tiny so the readers stay readable.
"""

from __future__ import annotations

import datetime as _dt
import functools
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from sclr._exceptions import ValidationError
from sclr._version import __version__ as _SCLR_VERSION
from sclr.core.longdata import LongData


# ---------------------------------------------------------------------------
# Multi-sample dispatch (#3 in the T4-followup punch list)
# ---------------------------------------------------------------------------


def accepts_multi_sample(reader: Callable[..., LongData]) -> Callable[..., LongData]:
    """Decorator: let a single-sample reader also accept ``dict[label, path]``.

    When the first positional argument is a ``dict`` (or a list / tuple
    interpreted as ``[(label, path)]`` pairs OR as paths with auto
    ``S0/S1/...`` labels), the wrapped reader is called once per
    sample and the results are concatenated via
    :func:`sclr.pp.concat_sections` with ``batch_key="sample_id"`` and
    ``reset_coords=False``.

    Single ``str`` / ``Path`` arguments fall through to the
    underlying reader unchanged.

    Parameters
    ----------
    reader
        The single-sample reader. Must return a :class:`LongData`.
    """

    @functools.wraps(reader)
    def wrapper(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            return reader(path, *args, **kwargs)
        # Dict: {label: path}
        if isinstance(path, dict):
            sections = {
                str(label): reader(p, *args, **kwargs)
                for label, p in path.items()
            }
            return _concat_sections(sections)
        # Iterable of paths (no labels) → auto-label S0, S1, ...
        if hasattr(path, "__iter__"):
            paths = list(path)
            if not paths:
                raise ValidationError(
                    f"{reader.__name__}: empty path iterable."
                )
            sections = {
                f"S{i}": reader(p, *args, **kwargs) for i, p in enumerate(paths)
            }
            return _concat_sections(sections)
        # Unrecognized type — let the original reader raise its own
        # specific error (it knows what it accepts).
        return reader(path, *args, **kwargs)

    return wrapper


def _concat_sections(sections: dict[str, LongData]) -> LongData:
    """Concat per-sample LongData via pp.concat_sections.

    Defaults: ``batch_key="sample_id"``, ``join="outer"`` (preserve
    every sample's full feature set), ``reset_coords=False`` (most
    multi-sample inputs aren't spatial; spatial concat is opt-in via
    pp.concat_sections directly with reset_coords=True).
    """
    from sclr.pp.sections import concat_sections

    return concat_sections(
        sections,
        batch_key="sample_id",
        join="outer",
        reset_coords=False,
    )


# ---------------------------------------------------------------------------
# Structured provenance (#5 in the T4-followup punch list)
# ---------------------------------------------------------------------------


def make_provenance_entry(
    *,
    source_tool: str,
    input_files: Iterable[str | Path] | None = None,
    output_files: Iterable[str | Path] | None = None,
    tool_version: str = "",
    command_line: str = "",
    reader_version: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a single ``uns["provenance"][modality]`` block per the contract.

    All fields are JSON-serializable (Paths → str, datetimes → ISO).

    DESIGN §12.1: ``{source_tool, tool_version, command_line,
    input_files, output_files, reader_version, read_at}`` is the
    contract; ``extra`` lets pipelines append source-specific metadata.
    """
    entry: dict[str, Any] = {
        "source_tool": source_tool,
        "tool_version": tool_version,
        "command_line": command_line,
        "input_files": [str(p) for p in (input_files or [])],
        "output_files": [str(p) for p in (output_files or [])],
        "reader_version": reader_version or _SCLR_VERSION,
        "read_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    if extra:
        entry["extra"] = dict(extra)
    return entry


def write_provenance(
    ldata: LongData,
    modality: str,
    *,
    source_tool: str,
    input_files: Iterable[str | Path] | None = None,
    output_files: Iterable[str | Path] | None = None,
    enabled: bool = True,
    **extra: Any,
) -> None:
    """Write a per-modality provenance block into ``ldata.uns["provenance"]``.

    No-op when ``enabled=False`` (typically: ``reader(..., provenance=False)``).

    The block carries ``reader_version`` and ``read_at`` automatically.
    Pipeline-specific fields (e.g. detected ``oarfish.version``) belong
    in the ``extra`` kwargs which land under ``provenance[modality]["extra"]``.
    """
    if not enabled:
        return
    if "provenance" not in ldata.uns or not isinstance(ldata.uns["provenance"], dict):
        ldata.uns["provenance"] = {}
    ldata.uns["provenance"][modality] = make_provenance_entry(
        source_tool=source_tool,
        input_files=input_files,
        output_files=output_files,
        extra=extra or None,
    )


# ---------------------------------------------------------------------------
# Upstream QC sidecar loader (#4 in the T4-followup punch list)
# ---------------------------------------------------------------------------


def load_upstream_qc_sidecar(
    ldata: LongData,
    path: Path,
    *,
    schema: str,
    barcode_col: str | None = None,
    obs_prefix: str = "upstream_",
    modality: str = "gene",
) -> int:
    """Load a per-cell QC table from an upstream pipeline into ``ldata.gene.obs``.

    Each pipeline emits its own conventionally-named file:

      - **FLAMES** ``barcode_stats.csv`` — columns include
        ``barcode``, ``CB``, ``num_reads``, ``num_full_length``, etc.
      - **sicelore** ``BC_metrics.txt`` — TSV; first column is the
        barcode (no header lines beyond column names).
      - **wf-single-cell** ``read_summary.tsv`` — TSV; per-cell read
        counts and quality.

    The reader reads the table verbatim and prefixes every column with
    ``obs_prefix`` (default ``"upstream_"``) before merging into
    ``ldata.mod[modality].obs``. Rows are aligned by the barcode
    column; cells without a row get NaN.

    Parameters
    ----------
    ldata
        Target :class:`LongData`.
    path
        Sidecar file path. Compressed (``.gz``) accepted natively
        by pandas.
    schema
        Hint for the reader so we know which separator + barcode
        column to use. One of ``"flames"`` / ``"sicelore"`` / ``"wf"``
        / ``"auto"``.
    barcode_col
        Override the barcode column name if the schema's default
        isn't right.
    obs_prefix
        Prepended to every imported column. Default ``"upstream_"``.
    modality
        Where to attach the columns. Default ``"gene"`` (per
        DESIGN §3.4).

    Returns
    -------
    int
        Number of cells (of ``ldata.mod[modality].obs_names``) that
        matched a row in the sidecar. ``0`` is a legitimate result —
        sidecars are optional, callers can decide whether to warn.

    Raises
    ------
    FileNotFoundError
        ``path`` doesn't exist.
    ValidationError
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
        # No strong opinion — read TSV.
        return "\t", "barcode"
    raise ValidationError(
        f"_sidecar_dialect: unknown schema={schema!r}. "
        f"Expected 'flames', 'sicelore', 'wf', or 'auto'."
    )


def _resolve_barcode_col(df: pd.DataFrame, default: str) -> str:
    if default in df.columns:
        return default
    for cand in ("barcode", "CB", "cell", "cell_id", "BC"):
        if cand in df.columns:
            return cand
    raise ValidationError(
        f"load_upstream_qc_sidecar: cannot find a barcode column in "
        f"{list(df.columns)!r}. Pass barcode_col= explicitly."
    )
