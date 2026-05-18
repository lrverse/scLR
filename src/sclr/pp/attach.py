"""Strict-shape setters for schema fields lacking a built-in producer.

DESIGN registers a number of fields (``tx.layers["tcc"]``,
``junction.var["confidence"]``, ``tx.varm["infreps"]``) whose values
come from external pipelines: Isosceles emits TCC matrices; NanoSplicer
emits per-junction probabilities; oarfish / lr_kallisto emit
inferential replicates. This module provides small in-place setters
that **validate shape** and write the field cleanly. They never invent
data — out-of-shape input raises rather than reshape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._constants import JUNCTION, TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData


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

    Parameters
    ----------
    ldata
        :class:`LongData` with ``mod["transcript"]`` whose
        ``obs_names`` / ``var_names`` exactly match the TCC matrix.
    tcc
        The TCC matrix. Shape ``(n_cells, n_transcripts)`` —
        cells × transcripts, same axes as ``ldata.tx``.

        - :class:`anndata.AnnData`: ``obs_names`` and ``var_names``
          must match ``ldata.tx`` exactly.
        - :class:`pandas.DataFrame`: index = cells, columns = transcripts.
        - :class:`numpy.ndarray` / scipy sparse: positional alignment;
          shape must equal ``ldata.tx.shape``.
    layer
        Layer name on the transcript modality. Default ``"tcc"`` per
        DESIGN §4.2 ``LAYERS_TRANSCRIPT``.

    Raises
    ------
    ValidationError
        Shape / axis labels don't match.
    """
    tx_ad = ldata.tx
    if isinstance(tcc, AnnData):
        if list(tcc.obs_names) != list(tx_ad.obs_names):
            raise ValidationError(
                "attach_tcc: AnnData obs_names don't match ldata.tx. "
                "Re-order or subset upstream."
            )
        if list(tcc.var_names) != list(tx_ad.var_names):
            raise ValidationError(
                "attach_tcc: AnnData var_names don't match ldata.tx. "
                "Isosceles ECs that don't 1-to-1 map to transcripts "
                "cannot be stored as a layer — store them as a separate "
                "AnnData instead."
            )
        mat = tcc.X
    elif isinstance(tcc, pd.DataFrame):
        if list(tcc.index.astype(str)) != list(tx_ad.obs_names):
            raise ValidationError(
                "attach_tcc: DataFrame index doesn't match ldata.tx.obs_names."
            )
        if list(tcc.columns.astype(str)) != list(tx_ad.var_names):
            raise ValidationError(
                "attach_tcc: DataFrame columns don't match ldata.tx.var_names."
            )
        mat = sp.csr_matrix(tcc.to_numpy(dtype=np.float32))
    elif sp.issparse(tcc) or isinstance(tcc, np.ndarray):
        if tcc.shape != tx_ad.shape:
            raise ValidationError(
                f"attach_tcc: shape mismatch — TCC is {tcc.shape}, "
                f"ldata.tx is {tx_ad.shape}."
            )
        mat = tcc if sp.issparse(tcc) else sp.csr_matrix(tcc.astype(np.float32))
    else:
        raise ValidationError(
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
    """Write per-junction confidence into ``ldata.jc.var["confidence"]``.

    DESIGN §4.3 reserves the ``confidence`` column on the junction
    modality for NanoSplicer-style best-vs-second probability. This
    setter accepts the column in any reasonable shape and joins it
    onto the junction var by junction-id.

    Parameters
    ----------
    confidence
        Per-junction confidence values. Accepted shapes:

        - :class:`pandas.Series` indexed by junction_id.
        - :class:`pandas.DataFrame` with a junction-id column
          (``junction_col``) and a confidence column (``confidence_col``).
        - :class:`dict` ``{junction_id: float}``.
        - :class:`str` / :class:`pathlib.Path` — TSV / CSV with at
          least ``junction_col`` and ``confidence_col`` columns
          (separator from ``sep`` kwarg).
    junction_col, confidence_col
        Column names when input is DataFrame / file.
    sep
        Separator for the file path case.
    missing_fill
        Value for junctions that have no confidence entry. Default
        ``NaN`` — keeps the "not measured" semantic.

    Returns
    -------
    int
        Number of junctions that got a non-NaN confidence value.
    """
    if JUNCTION not in ldata.mod:
        ldata.require(JUNCTION, _caller="attach_junction_confidence")
    jc_ad = ldata.jc

    # Coerce to a {junction_id: confidence} dict.
    if isinstance(confidence, (str, Path)):
        df = pd.read_csv(str(confidence), sep=sep)
        if junction_col not in df.columns or confidence_col not in df.columns:
            raise ValidationError(
                f"attach_junction_confidence: file missing required "
                f"columns {[junction_col, confidence_col]!r}; "
                f"got {list(df.columns)!r}."
            )
        lookup = dict(
            zip(df[junction_col].astype(str),
                df[confidence_col].astype(float)),
        )
    elif isinstance(confidence, pd.Series):
        lookup = dict(zip(confidence.index.astype(str), confidence.astype(float)))
    elif isinstance(confidence, pd.DataFrame):
        if junction_col not in confidence.columns:
            # Maybe the junction id is the index already.
            if confidence.index.name == junction_col or confidence_col in confidence.columns:
                lookup = dict(
                    zip(confidence.index.astype(str),
                        confidence[confidence_col].astype(float)),
                )
            else:
                raise ValidationError(
                    f"attach_junction_confidence: DataFrame missing "
                    f"{junction_col!r} or {confidence_col!r}; "
                    f"got {list(confidence.columns)!r}."
                )
        else:
            if confidence_col not in confidence.columns:
                raise ValidationError(
                    f"attach_junction_confidence: DataFrame missing "
                    f"{confidence_col!r}; got {list(confidence.columns)!r}."
                )
            lookup = dict(
                zip(confidence[junction_col].astype(str),
                    confidence[confidence_col].astype(float)),
            )
    elif isinstance(confidence, dict):
        lookup = {str(k): float(v) for k, v in confidence.items()}
    else:
        raise ValidationError(
            f"attach_junction_confidence: unrecognized type "
            f"{type(confidence).__name__}; expected Series / DataFrame "
            f"/ dict / path."
        )

    junction_ids = jc_ad.var_names.astype(str)
    values = np.array(
        [lookup.get(j, missing_fill) for j in junction_ids], dtype=np.float64
    )
    jc_ad.var["confidence"] = values
    return int(np.isfinite(values).sum())
