"""Per-(cell, transcript) full-length read fraction."""

from __future__ import annotations

import numpy as np
from lrdata import LongData

from sclr._resolvers import dense_matrix


def full_length_ratio(
    ldata: LongData,
    *,
    total_layer: str = "counts",
    full_length_layer: str = "full_length_counts",
    copy: bool = False,
) -> LongData | None:
    """Write ``full_length_layer / total_layer`` to ``mod["transcript"].layers["full_length_ratio"]``.

    "Full-length" is whatever the upstream pipeline counted into
    ``full_length_layer`` (FLAMES ``--add_full_length``, sicelore's
    TSO + polyA requirement); entries with no reads are NaN.

    Parameters
    ----------
    ldata
        Container whose transcript modality holds both layers.
    total_layer, full_length_layer
        Total and full-length count layers.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    if copy:
        ldata = ldata.copy()
    tx = ldata.require("transcript")
    for name in (total_layer, full_length_layer):
        if name not in tx.layers:
            msg = f"layer {name!r} not found on mod['transcript']"
            raise ValueError(msg)
    total = dense_matrix(tx.layers[total_layer])
    full = dense_matrix(tx.layers[full_length_layer])
    if (full > total).any():
        msg = f"{full_length_layer!r} exceeds {total_layer!r} somewhere; the two layers may be swapped"
        raise ValueError(msg)
    ratio = np.full(total.shape, np.nan)
    np.divide(full, total, out=ratio, where=total > 0)
    tx.layers["full_length_ratio"] = ratio.astype(np.float32)
    return ldata if copy else None
