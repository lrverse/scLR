"""Per-(cell, tx) full-length-read fraction.

DESIGN §6.3 / §4.2. The ``full_length_ratio`` LAYER on the transcript
modality records, per cell and per transcript, the fraction of reads
that were "full-length" (covered both ends of the annotated transcript).
This is the standard FLAMES / sicelore-2 QC metric for polyA-primed
long-read protocols.

We don't synthesize the full-length count ourselves — that must come
from the upstream pipeline. The function takes two existing layers
(total reads + full-length reads) and computes the ratio.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData


def full_length_ratio(
    ldata: LongData,
    *,
    total_layer: str = "counts",
    full_length_layer: str = "full_length_counts",
    output_layer: str = "full_length_ratio",
    min_total: int = 1,
    copy: bool = False,
) -> Optional[LongData]:
    """Compute per-(cell, tx) full-length-read fraction.

    Parameters
    ----------
    ldata
        :class:`LongData` with the transcript modality + both source
        layers populated.
    total_layer
        Layer carrying total read counts per (cell, tx). Default
        ``"counts"``.
    full_length_layer
        Layer carrying the full-length subset of reads. Default
        ``"full_length_counts"`` — this is the name FLAMES emits when
        ``--add_full_length=TRUE``; pipelines using different
        nomenclature can override.
    output_layer
        Where to write the ratio. Default ``"full_length_ratio"`` per
        DESIGN §4.2 ``LAYERS_TRANSCRIPT``.
    min_total
        Entries with ``total < min_total`` get ``NaN`` (the "uncovered"
        marker). Default 1 — every observed cell × tx gets a real
        ratio; only the strict 0-total entries become NaN.
    copy
        Standard semantics.

    Raises
    ------
    ValidationError
        Either source layer missing, or shapes disagree.
    """
    if copy:
        ldata = ldata.copy()
    ldata.require(TRANSCRIPT, _caller="pp.full_length_ratio")
    tx_ad = ldata.tx
    if total_layer not in tx_ad.layers:
        raise ValidationError(
            f"pp.full_length_ratio: layer {total_layer!r} not found on "
            f"the transcript modality. Provide the totals via "
            f"`tx.layers[{total_layer!r}] = ...`."
        )
    if full_length_layer not in tx_ad.layers:
        raise ValidationError(
            f"pp.full_length_ratio: layer {full_length_layer!r} not "
            f"found. FLAMES emits this when --add_full_length=TRUE; "
            f"other pipelines must supply it manually."
        )
    total = tx_ad.layers[total_layer]
    full = tx_ad.layers[full_length_layer]
    if total.shape != full.shape:
        raise ValidationError(
            f"pp.full_length_ratio: shape mismatch — "
            f"{total_layer}={total.shape}, {full_length_layer}={full.shape}."
        )
    total_dense = total.toarray() if sp.issparse(total) else np.asarray(total)
    full_dense = full.toarray() if sp.issparse(full) else np.asarray(full)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(
            total_dense >= min_total,
            full_dense / np.maximum(total_dense, 1),
            np.nan,
        )
    tx_ad.layers[output_layer] = ratio.astype(np.float32)
    return ldata if copy else None
