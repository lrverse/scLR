"""Strict-shape setters for schema fields lacking a built-in producer.

Small in-place setters for fields whose values come from external
pipelines (Isosceles TCC, NanoSplicer junction confidence). Each takes
one labelled input shape and writes the field cleanly; mismatched
labels raise rather than reshape.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData

from lrdata import LongData
from sclr._resolvers import resolve_modality


# ---------------------------------------------------------------------------
# Isosceles TCC matrix
# ---------------------------------------------------------------------------


def attach_tcc(ldata: LongData, tcc: AnnData, *, layer: str = "tcc") -> None:
    """Attach an Isosceles transcript-compatibility-class matrix.

    Writes ``ldata.mod['transcript'].layers[layer]`` in place and returns
    ``None`` (no ``copy=`` — this is a setter, not a transform).

    Parameters
    ----------
    ldata
        :class:`LongData` with ``mod["transcript"]``.
    tcc
        Cells × transcripts :class:`anndata.AnnData` whose ``obs_names``
        and ``var_names`` equal ``ldata.mod['transcript']``'s, in the
        same order; it is never re-ordered or reindexed. Its ``X`` is
        stored by reference.
    layer
        Layer name on the transcript modality. Default ``"tcc"``.

    Raises
    ------
    ValueError
        ``mod['transcript']`` is absent, or the axis labels don't match.
    """
    tx_ad = resolve_modality(ldata, "transcript")
    if list(tcc.obs_names) != list(tx_ad.obs_names):
        raise ValueError(
            "attach_tcc: obs_names don't match ldata.mod['transcript']. "
            "Re-order or subset upstream."
        )
    if list(tcc.var_names) != list(tx_ad.var_names):
        raise ValueError(
            "attach_tcc: var_names don't match ldata.mod['transcript']. "
            "Isosceles ECs that don't 1-to-1 map to transcripts cannot be "
            "stored as a layer — store them as a separate AnnData instead."
        )
    tx_ad.layers[layer] = tcc.X


# ---------------------------------------------------------------------------
# NanoSplicer per-junction confidence
# ---------------------------------------------------------------------------


def attach_junction_confidence(
    ldata: LongData,
    confidence: pd.Series,
    *,
    missing_fill: float = float("nan"),
) -> int:
    """Write per-junction confidence into ``ldata.mod['junction'].var["confidence"]``.

    The ``confidence`` column on the junction modality is reserved for
    NanoSplicer-style best-vs-second probability.

    Parameters
    ----------
    ldata
        Target container with a ``junction`` modality.
    confidence
        Per-junction confidence values, indexed by junction id (the
        catalog's ``chrom:start-end:strand``). Repeated ids resolve
        last-wins.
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
        ``mod['junction']`` is absent, or none of the ids match
        ``mod['junction'].var_names``.
    """
    jc_ad = resolve_modality(ldata, "junction")
    lookup = dict(zip(confidence.index.astype(str), confidence.astype(float)))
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
