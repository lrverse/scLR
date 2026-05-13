"""Cell-type-specific intron retention.

Thin wrapper over :func:`tl.dsplice` that filters to ``event_type='RI'``
and applies an extra IR-specific post-filter: events where ``mod['event']``
``var['ri_approximate']`` is True get an ``"approximate"`` flag in the
result table (these PSI values are derived from transcript proportions,
not BAM coverage — they're informative but not as precise as a
read-coverage-based RI ψ).
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from sclr.core.longdata import LongData
from sclr.tl.dsplice import DSPLICEMethod, dsplice


def intron_retention(
    ldata: LongData,
    groupby: str,
    *,
    method: DSPLICEMethod = "t_test",
    reference: Optional[str] = None,
    min_coverage: int = 10,
    min_cells_per_group: int = 5,
    assume_tx_derived_ok: bool = False,
    key_added: str = "intron_retention",
    copy: bool = False,
) -> Optional[LongData]:
    """RI-event subset of :func:`tl.dsplice` plus an `approximate` flag.

    The wrapper exists so that user code can express
    "test intron retention specifically" cleanly without remembering
    that "RI" is the right ``event_type`` filter — and so that future
    BAM-derived RI quantification (v0.2) gets its own entry point.
    """
    if copy:
        ldata = ldata.copy()

    dsplice(
        ldata, groupby,
        method=method, reference=reference,
        min_coverage=min_coverage, min_cells_per_group=min_cells_per_group,
        event_types=["RI"], assume_tx_derived_ok=assume_tx_derived_ok,
        key_added=key_added, copy=False,
    )

    # Add per-event approximate flag from the event var, if available
    if ldata.has_events and key_added in ldata.event.uns:
        ri_var = ldata.event.var
        if "ri_approximate" in ri_var.columns:
            res = ldata.event.uns[key_added]["results"]
            if len(res) > 0:
                flag_map = dict(zip(ri_var.index, ri_var["ri_approximate"].astype(bool)))
                res = res.copy()
                res["approximate"] = res.index.get_level_values("event_id").map(flag_map)
                ldata.event.uns[key_added]["results"] = res

    return ldata if copy else None
