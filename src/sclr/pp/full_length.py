"""Per-(cell, tx) full-length-read fraction.

The ``full_length_ratio`` layer on the transcript modality records,
per cell and per transcript, the fraction of reads that were
"full-length" — the standard FLAMES / sicelore-2 QC metric for
polyA-primed long-read protocols.

**scLR does not define "full-length" and applies no threshold of its
own.** The predicate lives in the upstream caller that produced the
full-length count layer, and it differs between tools: FLAMES
(``--add_full_length=TRUE``) counts a read as full-length when its
alignment reaches both annotated transcript ends within the tolerance
its own config sets; sicelore-2 requires a matched TSO + polyA adapter
pair on the raw read. This function is pure arithmetic on two count
layers the pipeline already produced — so the ratio means exactly what
that pipeline's definition means, and mixing layers from two different
tools makes it meaningless.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from lrdata import LongData


def full_length_ratio(
    ldata: LongData,
    *,
    total_layer: str = "counts",
    full_length_layer: str = "full_length_counts",
    output_layer: str = "full_length_ratio",
    min_total: float = 1,
    copy: bool = False,
) -> Optional[LongData]:
    """Compute per-(cell, tx) full-length-read fraction.

    ``ratio = full_length_layer / total_layer``, elementwise, with
    under-covered entries set to ``NaN`` rather than 0 — see
    ``min_total``. The "full-length" predicate itself is the upstream
    pipeline's (see the module docstring); nothing is inferred here.

    Parameters
    ----------
    ldata
        :class:`LongData` with the transcript modality + both source
        layers populated.
    total_layer
        Layer carrying total read counts per (cell, tx). Default
        ``"counts"``.
    full_length_layer
        Layer carrying the full-length subset of reads — the same reads
        as ``total_layer``, counted the same way, so that the quotient
        is a fraction in ``[0, 1]``. Default ``"full_length_counts"``:
        the name FLAMES emits when ``--add_full_length=TRUE``; pipelines
        using different nomenclature can override.
    output_layer
        Where to write the ratio. Default ``"full_length_ratio"``.
    min_total
        Coverage gate, not a tuned constant: entries with
        ``total < min_total`` get ``NaN`` (the "unobserved" marker)
        because a fraction of zero reads is undefined, not 0. Default 1
        NaNs exactly the entries with no reads; raise it (e.g. 5, 10) to
        also mute ratios estimated from a handful of reads. Fractional
        (EM / Bambu) counts may pass a fractional gate.
    copy
        Standard semantics.

    Raises
    ------
    ValueError
        Either source layer missing; shapes disagree; ``min_total <= 0``
        (would divide by an unobserved total); or the full-length layer
        exceeds the total layer somewhere — that is not a subset, so the
        quotient would not be a fraction.
    """
    if copy:
        ldata = ldata.copy()
    if "transcript" not in ldata.mod:
        raise ValueError("pp.full_length_ratio requires modality 'transcript'.")
    if min_total <= 0:
        raise ValueError(
            f"pp.full_length_ratio: min_total={min_total!r}; expected > 0 — "
            f"entries with no reads have no defined full-length fraction."
        )
    tx_ad = ldata.mod["transcript"]
    if total_layer not in tx_ad.layers:
        raise ValueError(
            f"pp.full_length_ratio: layer {total_layer!r} not found on "
            f"the transcript modality. Provide the totals via "
            f"`tx.layers[{total_layer!r}] = ...`."
        )
    if full_length_layer not in tx_ad.layers:
        raise ValueError(
            f"pp.full_length_ratio: layer {full_length_layer!r} not "
            f"found. FLAMES emits this when --add_full_length=TRUE; "
            f"other pipelines must supply it manually."
        )
    total = tx_ad.layers[total_layer]
    full = tx_ad.layers[full_length_layer]
    if total.shape != full.shape:
        raise ValueError(
            f"pp.full_length_ratio: shape mismatch — "
            f"{total_layer}={total.shape}, {full_length_layer}={full.shape}."
        )
    total_dense = total.toarray() if sp.issparse(total) else np.asarray(total)
    full_dense = full.toarray() if sp.issparse(full) else np.asarray(full)
    over = full_dense > total_dense
    if over.any():
        rows, cols = over.nonzero()
        i, j = int(rows[0]), int(cols[0])
        raise ValueError(
            f"pp.full_length_ratio: {int(over.sum())} entr(ies) have "
            f"{full_length_layer}={float(full_dense[i, j])} > {total_layer}="
            f"{float(total_dense[i, j])} (first at cell "
            f"{tx_ad.obs_names[i]!r}, transcript {tx_ad.var_names[j]!r}). The "
            f"full-length layer must be a subset of the totals — check the "
            f"two layer names are not swapped and that both count the same "
            f"reads (e.g. both UMI-deduplicated, not one deduplicated and "
            f"one raw)."
        )
    # Substitute 1 for zero totals only so the unselected branch of np.where
    # stays finite; those entries are the ones being replaced with NaN.
    ratio = np.where(
        total_dense >= min_total,
        full_dense / np.where(total_dense > 0, total_dense, 1),
        np.nan,
    )
    tx_ad.layers[output_layer] = ratio.astype(np.float32)
    return ldata if copy else None
