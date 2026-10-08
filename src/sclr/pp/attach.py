"""Setters for externally produced per-feature values."""

from __future__ import annotations

import pandas as pd
from anndata import AnnData
from lrdata import LongData


def attach_tcc(ldata: LongData, tcc: AnnData, *, layer: str = "tcc") -> None:
    """Store a transcript-compatibility-class matrix as ``mod["transcript"].layers[layer]``.

    ``tcc`` must carry the transcript modality's ``obs_names`` and
    ``var_names`` in the same order.
    """
    tx = ldata.require("transcript")
    if not (tcc.obs_names.equals(tx.obs_names) and tcc.var_names.equals(tx.var_names)):
        msg = "tcc obs_names / var_names must equal mod['transcript']'s, in the same order"
        raise ValueError(msg)
    tx.layers[layer] = tcc.X


def attach_junction_confidence(ldata: LongData, confidence: pd.Series) -> int:
    """Join per-junction confidence onto ``mod["junction"].var["confidence"]``.

    ``confidence`` is indexed by junction id; unmatched junctions get NaN.
    Returns the number of junctions that received a value.
    """
    jc = ldata.require("junction")
    confidence = confidence[~confidence.index.duplicated(keep="last")].astype(float)
    values = confidence.reindex(jc.var_names.astype(str))
    n = int(values.notna().sum())
    if n == 0:
        msg = (
            f"none of the {len(confidence)} id(s) in `confidence` match mod['junction'].var_names "
            f"(e.g. {list(confidence.index[:3])!r} vs {list(jc.var_names[:3])!r})"
        )
        raise ValueError(msg)
    jc.var["confidence"] = values.to_numpy()
    return n
