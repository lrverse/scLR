"""Per-cell PSI (ψ) computation for SUPPA2-style splicing events.

For each cell ``c`` and event ``e`` with inclusion-junction set ``I_e``
and exclusion-junction set ``X_e``::

    inclusion[c, e]  = Σ_{J ∈ I_e}  junction_counts[c, J]
    exclusion[c, e]  = Σ_{J ∈ X_e}  junction_counts[c, J]
    total[c, e]      = inclusion[c, e] + exclusion[c, e]

                       inclusion[c, e] / total[c, e]   if total ≥ min_total
    psi[c, e]      =  {
                       NaN                              otherwise

The output is written as a fresh ``mod['event']`` modality with::

    X            = ψ matrix, dense float32, NaN for under-covered events
    layers       = {'inclusion': sparse int, 'exclusion': sparse int}
    var          = catalog.events rows (filtered to requested event types)
                   plus 'coverage_min' (per-event min(total) across cells)
"""

from __future__ import annotations

import warnings
from typing import Iterable, Optional

import mudata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._constants import EVENT, EVENT_TYPES, JUNCTION
from sclr._exceptions import CatalogError, ValidationError
from sclr.core.longdata import LongData


def compute_psi(
    ldata: LongData,
    *,
    event_types: Iterable[str] = EVENT_TYPES,
    min_total: int = 10,
    detect_events_kwargs: Optional[dict] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Build ``mod['event']`` with per-cell ψ for SUPPA2 events.

    Parameters
    ----------
    event_types
        Which event types to include. Default: all seven
        (``SE``, ``A5SS``, ``A3SS``, ``RI``, ``MX``, ``AF``, ``AL``).
    min_total
        Minimum inclusion+exclusion read total per (cell, event) to
        assign a non-NaN ψ. Below this, ψ is NaN. Default 10.
    detect_events_kwargs
        If the catalog's ``events`` table isn't populated yet, we
        invoke :meth:`TranscriptCatalog.detect_events` with these
        kwargs. Default ``None`` (use detect_events defaults).
    copy
        Standard semantics.

    Raises
    ------
    ModalityMissingError
        Junction modality not present.
    CatalogError
        Catalog not attached.

    Warnings
    --------
    Emits :class:`RuntimeWarning` when the junction modality is
    ``derivation_method == "tx_derived"`` — see
    :func:`pp.derive_junctions_from_transcripts` for the gap analysis.
    The resulting ψ values are approximate and should NOT be compared
    directly with SUPPA2 / rMATS measurements.
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(JUNCTION, _caller="pp.compute_psi")
    if not ldata.has_catalog:
        raise CatalogError(
            "pp.compute_psi requires ldata.catalog (event definitions live "
            "on catalog.events; junction → event mapping needs it)."
        )

    cat = ldata.catalog
    if cat.events is None:
        cat.detect_events(**(detect_events_kwargs or {}))

    requested_types = set(event_types)
    unknown = requested_types - set(EVENT_TYPES)
    if unknown:
        raise ValidationError(
            f"pp.compute_psi: unknown event_types {sorted(unknown)!r}. "
            f"Valid: {EVENT_TYPES}."
        )

    events = cat.events
    if events is None or len(events) == 0:
        # Build an empty event modality so downstream code can branch
        # cleanly on `has_events` instead of `has_events and n_events > 0`.
        _attach_empty_event_modality(ldata, requested_types)
        return ldata if copy else None

    events_sub = events[events["event_type"].isin(requested_types)]

    # quality warning for tx-derived junctions
    jc_ad = ldata.jc
    if "derivation_method" in jc_ad.var.columns:
        methods = set(jc_ad.var["derivation_method"].astype(str).unique())
        if "tx_derived" in methods:
            warnings.warn(
                "pp.compute_psi: junction modality is tx_derived (an "
                "approximation; see pp.derive_junctions_from_transcripts). "
                "Resulting ψ values are approximate and not directly "
                "comparable to SUPPA2 / rMATS measurements.",
                RuntimeWarning,
                stacklevel=2,
            )

    if len(events_sub) == 0:
        _attach_empty_event_modality(ldata, requested_types)
        return ldata if copy else None

    inclusion_counts, exclusion_counts = _gather_inc_excl(
        jc_ad, events_sub,
    )

    total = inclusion_counts + exclusion_counts
    if sp.issparse(total):
        total_dense = np.asarray(total.todense())
    else:
        total_dense = np.asarray(total)
    if sp.issparse(inclusion_counts):
        incl_dense = np.asarray(inclusion_counts.todense())
    else:
        incl_dense = np.asarray(inclusion_counts)

    with np.errstate(invalid="ignore", divide="ignore"):
        psi = np.where(
            total_dense >= min_total,
            incl_dense / np.where(total_dense > 0, total_dense, 1.0),
            np.nan,
        )
    psi = psi.astype(np.float32)
    # under-covered → NaN; coverage_min per event
    coverage_min = total_dense.min(axis=0)

    var = events_sub.copy()
    var["coverage_min"] = coverage_min.astype(np.int64)
    # carry the RI approximation flag (empty events may not have it; we use
    # the catalog's columns as-is — the ri_approximate flag will be set when
    # we add BAM-derived RI in v0.2)
    if "ri_approximate" not in var.columns:
        var["ri_approximate"] = False

    ev_ad = AnnData(
        X=psi,
        obs=pd.DataFrame(index=jc_ad.obs_names.copy()),
        var=var,
        layers={
            "inclusion": sp.csr_matrix(inclusion_counts).astype(np.float32),
            "exclusion": sp.csr_matrix(exclusion_counts).astype(np.float32),
        },
    )

    if EVENT in ldata.mod:
        warnings.warn(
            "pp.compute_psi: replacing existing event modality.",
            UserWarning,
            stacklevel=2,
        )

    with mudata.set_options(pull_on_update=False):
        ldata.mod[EVENT] = ev_ad
        ldata.update()

    return ldata if copy else None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _gather_inc_excl(
    jc_ad: AnnData,
    events_sub: pd.DataFrame,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Compute inclusion & exclusion read counts per (cell, event).

    Uses sparse projection matrices ``M_incl``, ``M_excl`` of shape
    ``(n_junctions, n_events)``: each column is the indicator vector
    of which junctions are in that event's inclusion/exclusion set.
    Junction-IDs in the event lists that are *not* in the current
    junction modality are dropped (allowed — they're typically from
    junction filtering or catalog-vs-data drift).
    """
    n_junctions = jc_ad.n_vars
    jc_to_idx = {j: i for i, j in enumerate(jc_ad.var_names)}
    n_events = len(events_sub)

    def _build_projector(col_name: str) -> sp.csr_matrix:
        rows, cols = [], []
        for e_idx, (_, row) in enumerate(events_sub.iterrows()):
            for jid in row[col_name]:
                ji = jc_to_idx.get(jid)
                if ji is not None:
                    rows.append(ji)
                    cols.append(e_idx)
        data = np.ones(len(rows), dtype=np.float32)
        return sp.csr_matrix(
            (data, (rows, cols)), shape=(n_junctions, n_events)
        )

    M_incl = _build_projector("inclusion_junctions")
    M_excl = _build_projector("exclusion_junctions")

    X = jc_ad.X if sp.issparse(jc_ad.X) else sp.csr_matrix(jc_ad.X)
    inclusion = sp.csr_matrix(X @ M_incl)
    exclusion = sp.csr_matrix(X @ M_excl)
    return inclusion, exclusion


def _attach_empty_event_modality(
    ldata: LongData, requested_types: set
) -> None:
    """When no events match (catalog or filter empty), still create an
    empty mod['event'] so `has_events` is True and downstream branches
    don't have to special-case `n_events == 0`."""
    jc_ad = ldata.jc
    var = pd.DataFrame({
        "event_type": pd.Series([], dtype=str),
        "gene_id": pd.Series([], dtype=str),
        "alt_region": pd.Series([], dtype=str),
        "strand": pd.Series([], dtype=str),
        "coverage_min": pd.Series([], dtype=np.int64),
        "ri_approximate": pd.Series([], dtype=bool),
    })
    ev_ad = AnnData(
        X=np.zeros((jc_ad.n_obs, 0), dtype=np.float32),
        obs=pd.DataFrame(index=jc_ad.obs_names.copy()),
        var=var,
        layers={
            "inclusion": sp.csr_matrix((jc_ad.n_obs, 0), dtype=np.float32),
            "exclusion": sp.csr_matrix((jc_ad.n_obs, 0), dtype=np.float32),
        },
    )
    with mudata.set_options(pull_on_update=False):
        ldata.mod[EVENT] = ev_ad
        ldata.update()
