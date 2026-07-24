"""Per-cell PSI (ψ) computation for SUPPA2-style splicing events.

For each cell ``c`` and event ``e`` with inclusion-junction set ``I_e``
and exclusion-junction set ``X_e``::

    inclusion[c, e]  = mean_{J ∈ I_e present}  junction_counts[c, J]
    exclusion[c, e]  = mean_{J ∈ X_e present}  junction_counts[c, J]
    total[c, e]      = inclusion[c, e] + exclusion[c, e]

The mean is over the event's junctions that are present in the junction
modality (averaging avoids double-counting a read that spans several
inclusion junctions in asymmetric events; using the *present* count
avoids biasing PSI low when pp.filter_junctions dropped a junction). An
event missing a whole inclusion or exclusion side yields NaN.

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
from typing import Iterable, Literal, Optional

import mudata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata._core.events import EVENT_TYPES
from lrdata import LongData


def compute_psi(
    ldata: LongData,
    *,
    event_types: Iterable[str] = EVENT_TYPES,
    min_total: int = 10,
    junction_id_convention: Literal["auto", "intronic", "exonic_boundary"] = "auto",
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
    junction_id_convention
        Coordinate convention used by ``mod['junction'].var_names``.
        ``"intronic"`` matches catalog junction IDs exactly
        (``chrom:intron_start-intron_end:strand``); ``"exonic_boundary"``
        matches external matrices that store the adjacent exon boundary
        coordinates (``start-1``, ``end+1``). ``"auto"`` detects the
        convention from overlap with the event junction IDs and raises if
        both conventions match.
    detect_events_kwargs
        If the catalog's ``events`` table isn't populated yet, we
        invoke :meth:`TranscriptCatalog.detect_events` with these
        kwargs. Default ``None`` (use detect_events defaults).
    copy
        Standard semantics.

    Raises
    ------
    ValueError
        Junction modality not present.
    ValueError
        Catalog not attached.

    Warns
    -----
    UserWarning
        When event junction IDs are missing from ``mod['junction'].var_names``
        (e.g. after ``pp.filter_junctions``). PSI values may be biased."""
    if copy:
        ldata = ldata.copy()

    if "junction" not in ldata.mod:


        raise ValueError("pp.compute_psi" + f" requires modality {'junction'!r}.")
    if not (ldata.catalog is not None):
        raise ValueError(
            "pp.compute_psi requires ldata.catalog (event definitions live "
            "on catalog.events; junction → event mapping needs it)."
        )

    cat = ldata.catalog
    if cat.events is None:
        cat.detect_events(**(detect_events_kwargs or {}))

    requested_types = set(event_types)
    unknown = requested_types - set(EVENT_TYPES)
    if unknown:
        raise ValueError(
            f"pp.compute_psi: unknown event_types {sorted(unknown)!r}. "
            f"Valid: {EVENT_TYPES}."
        )

    events = cat.events
    if events is None or len(events) == 0:
        # Empty event modality so downstream code can branch cleanly on
        # `'event' in ldata.mod` instead of also checking n_events.
        _attach_empty_event_modality(ldata, requested_types)
        return ldata if copy else None

    events_sub = events[events["event_type"].isin(requested_types)]

    jc_ad = ldata.mod["junction"]

    if len(events_sub) == 0:
        _attach_empty_event_modality(ldata, requested_types)
        return ldata if copy else None

    inclusion_counts, exclusion_counts, resolved_convention, incomputable = (
        _gather_inc_excl(
            jc_ad, events_sub, junction_id_convention=junction_id_convention,
        )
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
    # Events missing a whole inclusion/exclusion side are not computable.
    if incomputable.any():
        psi[:, incomputable] = np.nan
    psi = psi.astype(np.float32)
    # NaN means uncovered (total < min_total), NOT psi=0
    coverage_min = total_dense.min(axis=0)

    var = events_sub.copy()
    var["coverage_min"] = coverage_min.astype(np.int64)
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
    ev_ad.uns["psi_params"] = {
        "event_types": sorted(requested_types),
        "min_total": int(min_total),
        "junction_id_convention": resolved_convention,
    }

    if "event" in ldata.mod:
        warnings.warn(
            "pp.compute_psi: replacing existing event modality.",
            UserWarning,
            stacklevel=2,
        )

    with mudata.set_options(pull_on_update=False):
        ldata.mod["event"] = ev_ad
        ldata.update()

    return ldata if copy else None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _gather_inc_excl(
    jc_ad: AnnData,
    events_sub: pd.DataFrame,
    *,
    junction_id_convention: Literal["auto", "intronic", "exonic_boundary"],
) -> tuple[sp.csr_matrix, sp.csr_matrix, str]:
    """Compute inclusion & exclusion read counts per (cell, event).

    Uses sparse projection matrices ``M_incl``, ``M_excl`` of shape
    ``(n_junctions, n_events)``: each column is the indicator vector
    of which junctions are in that event's inclusion/exclusion set.
    Junction IDs are first aligned to the coordinate convention used by
    the current junction modality. Each side is averaged over the
    junctions that are present in the modality; an event that loses a
    whole inclusion/exclusion side is flagged ``incomputable`` (its PSI
    is NaN'd by the caller). A complete convention mismatch raises before
    projection.

    Returns ``(inclusion, exclusion, resolved_convention, incomputable)``
    where ``incomputable`` is a per-event boolean mask.
    """
    n_junctions = jc_ad.n_vars
    jc_to_idx, resolved_convention = _resolve_event_junction_lookup(
        jc_ad.var_names,
        events_sub,
        convention=junction_id_convention,
    )
    n_events = len(events_sub)

    def _build_projector(col_name: str) -> tuple[sp.csr_matrix, set, np.ndarray]:
        rows, cols, vals = [], [], []
        missing: set = set()
        present_count = np.zeros(n_events, dtype=np.int64)
        for e_idx, (_, row) in enumerate(events_sub.iterrows()):
            jids = row[col_name]
            if len(jids) == 0:
                continue
            present = [ji for ji in (jc_to_idx.get(j) for j in jids)
                       if ji is not None]
            missing.update(j for j in jids if jc_to_idx.get(j) is None)
            if not present:
                continue
            # Average over the junctions actually present in the modality
            # (not over the number defined for the event): a filtered-out
            # junction would otherwise divide the denominator while
            # contributing nothing, biasing PSI low.
            weight = 1.0 / len(present)
            present_count[e_idx] = len(present)
            for ji in present:
                rows.append(ji)
                cols.append(e_idx)
                vals.append(weight)
        data = np.asarray(vals, dtype=np.float32)
        return (
            sp.csr_matrix((data, (rows, cols)), shape=(n_junctions, n_events)),
            missing,
            present_count,
        )

    M_incl, missing_incl, present_incl = _build_projector("inclusion_junctions")
    M_excl, missing_excl, present_excl = _build_projector("exclusion_junctions")

    # An event whose entire inclusion or exclusion side is absent from the
    # junction modality is not computable — its PSI is set to NaN by the
    # caller rather than a spurious 0 or 1.
    incomputable = (present_incl == 0) | (present_excl == 0)
    all_missing = missing_incl | missing_excl
    if all_missing:
        warnings.warn(
            f"pp.compute_psi: {len(all_missing)} junction(s) referenced by "
            f"events are missing from mod['junction'].var_names "
            f"(inclusion averaged over present junctions only). "
            f"{int(incomputable.sum())} event(s) lost a whole "
            f"inclusion/exclusion side and are set to NaN. "
            f"First few junctions: {sorted(all_missing)[:5]!r}. "
            f"Check whether pp.filter_junctions removed them.",
            UserWarning,
            stacklevel=3,
        )

    X = jc_ad.X if sp.issparse(jc_ad.X) else sp.csr_matrix(jc_ad.X)
    inclusion = sp.csr_matrix(X @ M_incl)
    exclusion = sp.csr_matrix(X @ M_excl)
    return inclusion, exclusion, resolved_convention, incomputable


def _resolve_event_junction_lookup(
    junction_var_names,
    events_sub: pd.DataFrame,
    *,
    convention: Literal["auto", "intronic", "exonic_boundary"],
) -> tuple[dict[str, int], str]:
    if convention not in {"auto", "intronic", "exonic_boundary"}:
        raise ValueError(
            "pp.compute_psi: junction_id_convention must be 'auto', "
            "'intronic', or 'exonic_boundary'."
        )

    raw_lookup = {str(j): i for i, j in enumerate(junction_var_names)}
    event_jids = _event_junction_ids(events_sub)
    if not event_jids:
        raise ValueError(
            "pp.compute_psi: selected events do not reference any junction IDs."
        )

    exact_hits = sum(j in raw_lookup for j in event_jids)
    shifted_lookup: dict[str, int] = {}
    parse_failures: list[str] = []
    for jid in event_jids:
        shifted = _intronic_to_exonic_boundary_id(jid)
        if shifted is None:
            parse_failures.append(jid)
            continue
        if shifted in raw_lookup:
            shifted_lookup[jid] = raw_lookup[shifted]
    shifted_hits = len(shifted_lookup)

    if convention == "intronic":
        if exact_hits == 0:
            raise ValueError(
                "pp.compute_psi: no event junction IDs match "
                "mod['junction'].var_names using intronic coordinates."
            )
        return raw_lookup, "intronic"

    if convention == "exonic_boundary":
        if shifted_hits == 0:
            raise ValueError(
                "pp.compute_psi: no event junction IDs match "
                "mod['junction'].var_names after converting intronic IDs to "
                "exonic-boundary coordinates."
            )
        return shifted_lookup, "exonic_boundary"

    # If both conventions match, refuse to guess — silently mixing
    # coordinate systems would produce wrong ψ.
    if exact_hits > 0 and shifted_hits == 0:
        return raw_lookup, "intronic"
    if shifted_hits > 0 and exact_hits == 0:
        return shifted_lookup, "exonic_boundary"
    if exact_hits > 0 and shifted_hits > 0:
        raise ValueError(
            "pp.compute_psi: both intronic and exonic-boundary junction ID "
            f"conventions match the junction modality (exact={exact_hits}, "
            f"shifted={shifted_hits}). Pass junction_id_convention= explicitly."
        )

    detail = ""
    if parse_failures:
        detail = f" Example unparsable event junction ID: {parse_failures[0]!r}."
    raise ValueError(
        "pp.compute_psi: none of the selected event junction IDs match "
        "mod['junction'].var_names under either supported coordinate "
        f"convention.{detail}"
    )


def _event_junction_ids(events_sub: pd.DataFrame) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for col in ("inclusion_junctions", "exclusion_junctions"):
        if col not in events_sub.columns:
            raise ValueError(
                f"pp.compute_psi: events table lacks required column {col!r}."
            )
        for values in events_sub[col]:
            for jid in values:
                text = str(jid)
                if text not in seen:
                    seen.add(text)
                    out.append(text)
    return out


def _intronic_to_exonic_boundary_id(junction_id: str) -> str | None:
    parts = junction_id.rsplit(":", 2)
    if len(parts) != 3:
        return None
    chrom, span, strand = parts
    bounds = span.split("-", 1)
    if len(bounds) != 2:
        return None
    try:
        start = int(bounds[0])
        end = int(bounds[1])
    except ValueError:
        return None
    return f"{chrom}:{start - 1}-{end + 1}:{strand}"


def _attach_empty_event_modality(
    ldata: LongData, requested_types: set
) -> None:
    """When no events match (catalog or filter empty), still create an
    empty mod['event'] so downstream branches don't have to
    special-case `n_events == 0`."""
    jc_ad = ldata.mod["junction"]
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
        ldata.mod["event"] = ev_ad
        ldata.update()
