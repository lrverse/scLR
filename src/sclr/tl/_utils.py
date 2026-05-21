"""Backward-compatibility shim for the pre-1.0 ``sclr.tl._utils`` module.

The helpers that used to live here moved to their canonical homes:

- ``bh_fdr`` and ``apply_bh_per_pair`` → :mod:`sclr._stats._fdr`
- ``resolve_group_pairs`` → :mod:`sclr._resolvers`
- ``gene_tx_groups`` → :func:`sclr._resolvers.resolve_gene_groups`

We keep re-exports here for one release so internal modules and any
external code that imported from the private ``tl._utils`` path keep
working. New code should import from the canonical locations.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from sclr._resolvers import resolve_group_pairs as _resolve_group_pairs
from sclr._stats._fdr import apply_bh_per_pair, bh_fdr


__all__ = [
    "apply_bh_per_pair",
    "bh_fdr",
    "gene_tx_groups",
    "resolve_group_pairs",
]


def resolve_group_pairs(
    group_labels, reference: Optional[str] = None
) -> list[tuple[str, str]]:
    """Legacy two-arg shim. New callers should use
    :func:`sclr._resolvers.resolve_group_pairs` directly."""
    return _resolve_group_pairs(group_labels, reference=reference)


def gene_tx_groups(tx_gene_map: pd.Series) -> dict[str, np.ndarray]:
    """Legacy shim accepting a ``Series(index=tx_id, value=gene_id)``.

    Equivalent to :func:`sclr._resolvers.resolve_gene_groups` applied
    to a transcript AnnData, but takes a Series directly for callers
    that already materialized one (e.g. event / APA tools that operate
    on non-transcript modalities).
    """
    out: dict[str, list[int]] = {}
    for i, g in enumerate(tx_gene_map.values):
        out.setdefault(str(g), []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}
