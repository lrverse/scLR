"""Strict-shape setters for schema fields lacking a built-in producer.

Small in-place setters for fields whose values come from external
pipelines (Isosceles TCC, NanoSplicer junction confidence, oarfish /
lr_kallisto inferential replicates). They validate shape and write
the field cleanly; out-of-shape input raises rather than reshape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData
from sclr._resolvers import resolve_modality


# ---------------------------------------------------------------------------
# Isosceles TCC matrix
# ---------------------------------------------------------------------------


def attach_tcc(
    ldata: LongData,
    tcc: AnnData | np.ndarray | sp.spmatrix | pd.DataFrame,
    *,
    layer: str = "tcc",
) -> None:
    """Attach an Isosceles transcript-compatibility-class matrix.

    Writes ``ldata.mod['transcript'].layers[layer]`` in place and returns
    ``None`` (no ``copy=`` — this is a setter, not a transform).

    Alignment
    ---------
    Labelled inputs (AnnData / DataFrame) are checked **by name and
    order** against ``mod['transcript']`` and raise on any difference —
    they are never silently re-ordered or reindexed. Unlabelled inputs
    (ndarray / scipy sparse) carry no names, so they can only be aligned
    **positionally**; only their shape is checked, and it is on the
    caller to have produced them in ``mod['transcript']`` axis order.
    Prefer a labelled input whenever the upstream tool provides one.

    Parameters
    ----------
    ldata
        :class:`LongData` with ``mod["transcript"]`` whose
        ``obs_names`` / ``var_names`` exactly match the TCC matrix.
    tcc
        The TCC matrix. Shape ``(n_cells, n_transcripts)`` —
        cells × transcripts, same axes as ``ldata.mod['transcript']``.

        - :class:`anndata.AnnData`: ``obs_names`` and ``var_names``
          must match ``ldata.mod['transcript']`` exactly.
        - :class:`pandas.DataFrame`: index = cells, columns = transcripts.
        - :class:`numpy.ndarray` / scipy sparse: positional alignment;
          shape must equal ``ldata.mod['transcript'].shape``. A sparse
          input is stored by reference, not copied.
    layer
        Layer name on the transcript modality. Default ``"tcc"``.

    Raises
    ------
    ValueError
        ``mod['transcript']`` is absent, ``tcc`` is an unsupported type,
        or its shape / axis labels don't match.
    """
    tx_ad = resolve_modality(ldata, "transcript")
    if isinstance(tcc, AnnData):
        if list(tcc.obs_names) != list(tx_ad.obs_names):
            raise ValueError(
                "attach_tcc: AnnData obs_names don't match ldata.mod['transcript']. "
                "Re-order or subset upstream."
            )
        if list(tcc.var_names) != list(tx_ad.var_names):
            raise ValueError(
                "attach_tcc: AnnData var_names don't match ldata.mod['transcript']. "
                "Isosceles ECs that don't 1-to-1 map to transcripts "
                "cannot be stored as a layer — store them as a separate "
                "AnnData instead."
            )
        mat = tcc.X
    elif isinstance(tcc, pd.DataFrame):
        if list(tcc.index.astype(str)) != list(tx_ad.obs_names):
            raise ValueError(
                "attach_tcc: DataFrame index doesn't match ldata.mod['transcript'].obs_names."
            )
        if list(tcc.columns.astype(str)) != list(tx_ad.var_names):
            raise ValueError(
                "attach_tcc: DataFrame columns don't match ldata.mod['transcript'].var_names."
            )
        mat = sp.csr_matrix(tcc.to_numpy(dtype=np.float32))
    elif sp.issparse(tcc) or isinstance(tcc, np.ndarray):
        if tcc.shape != tx_ad.shape:
            raise ValueError(
                f"attach_tcc: shape mismatch — TCC is {tcc.shape}, "
                f"ldata.mod['transcript'] is {tx_ad.shape}."
            )
        mat = tcc if sp.issparse(tcc) else sp.csr_matrix(tcc.astype(np.float32))
    else:
        raise ValueError(
            f"attach_tcc: tcc must be AnnData / DataFrame / ndarray / "
            f"sparse; got {type(tcc).__name__}."
        )
    tx_ad.layers[layer] = mat


# ---------------------------------------------------------------------------
# NanoSplicer per-junction confidence
# ---------------------------------------------------------------------------


def attach_junction_confidence(
    ldata: LongData,
    confidence: pd.Series | pd.DataFrame | dict | str | Path,
    *,
    junction_col: str = "junction_id",
    confidence_col: str = "confidence",
    sep: str = "\t",
    missing_fill: float = float("nan"),
) -> int:
    """Write per-junction confidence into ``ldata.mod['junction'].var["confidence"]``.

    The ``confidence`` column on the junction modality is reserved for
    NanoSplicer-style best-vs-second probability. This setter accepts
    the column in any reasonable shape and joins it onto the junction
    var by junction-id.

    Parameters
    ----------
    ldata
        Target container with a ``junction`` modality.
    confidence
        Per-junction confidence values. Accepted shapes:

        - :class:`pandas.Series` indexed by junction_id.
        - :class:`pandas.DataFrame` with a ``confidence_col`` column and
          the junction id either in ``junction_col`` or on the index.
        - :class:`dict` ``{junction_id: float}``.
        - :class:`str` / :class:`pathlib.Path` — TSV / CSV with both
          ``junction_col`` and ``confidence_col`` columns (separator from
          ``sep``); a parsed file has no meaningful index, so the id
          column is mandatory there.

        Repeated ids resolve last-wins.
    junction_col, confidence_col
        Column names when input is DataFrame / file.
    sep
        Separator for the file path case.
    missing_fill
        Value for junctions that have no confidence entry. Default
        ``NaN`` — keeps the "not measured" semantic, distinct from a
        measured confidence of 0.

    Returns
    -------
    int
        Number of junctions whose written value is finite — the number
        matched, unless ``missing_fill`` is itself finite.

    Notes
    -----
    Values join **by junction id**, never by position, and the column is
    overwritten wholesale — junctions absent from ``confidence`` get
    ``missing_fill`` rather than keeping a stale value. An input that
    matches *no* junction id at all raises instead of writing an
    all-NaN column, since that is always a wrong-file / wrong-id-
    convention mistake rather than a real measurement gap.

    Raises
    ------
    ValueError
        ``mod['junction']`` is absent, ``confidence`` has an unsupported
        type or lacks the required columns, or none of its ids match
        ``mod['junction'].var_names``.
    """
    jc_ad = resolve_modality(ldata, "junction")

    if isinstance(confidence, (str, Path)):
        # read_csv always yields a RangeIndex, so the id must be a column here.
        confidence = pd.read_csv(str(confidence), sep=sep)
        if junction_col not in confidence.columns:
            raise ValueError(
                f"attach_junction_confidence: file missing required "
                f"columns {[junction_col, confidence_col]!r}; "
                f"got {list(confidence.columns)!r}."
            )

    if isinstance(confidence, pd.Series):
        lookup = dict(zip(confidence.index.astype(str), confidence.astype(float)))
    elif isinstance(confidence, pd.DataFrame):
        if confidence_col not in confidence.columns:
            raise ValueError(
                f"attach_junction_confidence: DataFrame missing required "
                f"column {confidence_col!r}; got {list(confidence.columns)!r}."
            )
        # The junction id lives either in its own column or on the index.
        ids = (
            confidence[junction_col].astype(str)
            if junction_col in confidence.columns
            else confidence.index.astype(str)
        )
        lookup = dict(zip(ids, confidence[confidence_col].astype(float)))
    elif isinstance(confidence, dict):
        lookup = {str(k): float(v) for k, v in confidence.items()}
    else:
        raise ValueError(
            f"attach_junction_confidence: unrecognized type "
            f"{type(confidence).__name__}; expected Series / DataFrame "
            f"/ dict / path."
        )

    junction_ids = jc_ad.var_names.astype(str)
    if not set(junction_ids) & set(lookup):
        raise ValueError(
            f"attach_junction_confidence: none of the {len(lookup)} id(s) in "
            f"`confidence` match ldata.mod['junction'].var_names (e.g. "
            f"{list(lookup)[:3]!r} vs {list(junction_ids[:3])!r}). Junction "
            f"ids are 'chrom:start-end:strand' on intronic coordinates — "
            f"convert the upstream ids before attaching."
        )
    values = np.array(
        [lookup.get(j, missing_fill) for j in junction_ids], dtype=np.float64
    )
    jc_ad.var["confidence"] = values
    return int(np.isfinite(values).sum())
