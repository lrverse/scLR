"""Per-cell ψ (PSI) for SUPPA2-style splicing events → ``mod['event']``.

For each cell ``c`` and event ``e`` with inclusion-junction set ``I_e``
and exclusion-junction set ``X_e``::

    inclusion[c, e] = mean_{J ∈ I_e present in mod['junction']} counts[c, J]
    exclusion[c, e] = mean_{J ∈ X_e present in mod['junction']} counts[c, J]
    total[c, e]     = inclusion[c, e] + exclusion[c, e]

    psi[c, e]       = inclusion[c, e] / total[c, e]   if the event is
                                                      computable (below) and
                                                      min_total ≤ total[c, e]
                                                      and total[c, e] > 0
                      NaN                             otherwise

The mean (rather than the sum) keeps a read that spans several inclusion
junctions from being counted once per junction in asymmetric events such
as ``SE``; averaging over the junctions actually *present* keeps
:func:`pp.filter_junctions` from biasing ψ low. Because both sides are
means, ``total`` is an effective read total and can be fractional —
``min_total`` is compared against it directly.

What "inclusion" means depends on the event type
------------------------------------------------
The two junction sets come verbatim from ``catalog.detect_events`` and
are **not** uniformly "spliced in" vs "spliced out":

``SE``
    Inclusion = the two junctions flanking the cassette exon, so ψ is
    the exon-inclusion ratio.
``A5SS`` / ``A3SS`` / ``AF`` / ``AL`` / ``MX``
    Inclusion = the **smaller-coordinate** alternative (donor, acceptor,
    first/last exon, mutually-exclusive exon). That is a *positional*
    label on both strands, so ψ → 1 means "shifted towards the
    smaller-coordinate site", not "more spliced in".
``RI``
    Inclusion is an **empty junction list** — retention is the *absence*
    of splicing, so no junction measures it. Every ``RI`` event from
    ``detect_events`` is therefore incomputable here; a real RI ψ has to
    come from read pileup over the intron body.

Two different things produce a NaN, and ``var`` says which
----------------------------------------------------------
``var['psi_incomputable'] == True`` (whole event)
    One side has no junction at all in ``mod['junction']`` — an empty
    ``RI`` inclusion list, or every junction of a side removed by
    :func:`pp.filter_junctions`. ψ is NaN in *every* cell and that
    column of ``layers['inclusion']`` / ``['exclusion']`` is all-zero:
    the zero means "never measured", not "measured as zero". Downstream
    tests must drop these events instead of reading ψ = 0.
``var['psi_incomputable'] == False`` and ψ is NaN (single cell)
    ``total[c, e] < min_total``, or the cell has no reads on either
    side. The event is measurable; this cell just lacks coverage.

``var['n_inclusion_junctions_present']`` /
``var['n_exclusion_junctions_present']`` record how many junctions each
side was averaged over, so *partial* loss (a side that shrank from two
junctions to one) is visible too — compare against
``len(ldata.catalog.events.loc[event_id, 'inclusion_junctions'])``.

Output
------
``mod['event']`` is built fresh, replacing any existing one (with a
warning)::

    X       dense float32 ψ, NaN as described above
    layers  'inclusion' / 'exclusion' — CSR float32, the per-side
            averaged read totals ψ was formed from
    var     the ``catalog.events`` rows for the requested event types
            (minus the two junction-list columns, which stay on
            ``catalog.events``: h5/zarr cannot store a list-valued var
            column, and lrdata's writer already JSON-encodes them there)
            plus 'coverage_min' (floor of the per-event min over cells
            of ``total``), 'psi_incomputable',
            'n_inclusion_junctions_present',
            'n_exclusion_junctions_present' and 'ri_approximate'
    uns     'psi_params' — event_types, min_total and the *resolved*
            junction_id_convention
"""

from __future__ import annotations

import warnings
from itertools import chain
from typing import Iterable, Literal, Optional

import mudata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata._core.events import EVENT_TYPES
from lrdata import LongData

from sclr._resolvers import resolve_modality

__all__ = ["compute_psi"]

_JUNCTION_LIST_COLUMNS = ("inclusion_junctions", "exclusion_junctions")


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
        Read the module docstring before comparing ψ across types —
        "inclusion" is a positional label for five of the seven, and
        ``RI`` is never computable from junctions alone.
    min_total
        Minimum inclusion+exclusion total per (cell, event) for a
        non-NaN ψ. Default 10. ``total`` is a sum of two per-side
        *means*, so it may be fractional. A total of 0 is always NaN,
        including when ``min_total <= 0``: ``0/0`` is undefined, and
        writing ψ = 0 there would assert full exclusion.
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

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.

    Results
    -------
    A fresh ``ldata.mod['event']`` — see the module docstring for the
    exact contents of ``X``, ``layers``, ``var`` and ``uns``. When no
    event of a requested type exists, the modality is still created,
    with zero columns, so downstream code can branch on
    ``'event' in ldata.mod`` alone.

    Raises
    ------
    ValueError
        Junction modality not present, catalog not attached, unknown
        ``event_types``, or event junction IDs that match neither
        coordinate convention (or both).

    Warns
    -----
    UserWarning
        When event junction IDs are missing from
        ``mod['junction'].var_names`` (e.g. after
        ``pp.filter_junctions``), when any event ends up incomputable,
        and when an existing ``mod['event']`` is replaced.
    """
    if copy:
        ldata = ldata.copy()

    jc_ad = resolve_modality(ldata, "junction")
    cat = ldata.catalog
    if cat is None:
        raise ValueError(
            "pp.compute_psi requires ldata.catalog (event definitions live "
            "on catalog.events; junction → event mapping needs it)."
        )

    requested_types = set(event_types)
    unknown = requested_types - set(EVENT_TYPES)
    if unknown:
        raise ValueError(
            f"pp.compute_psi: unknown event_types {sorted(unknown)!r}. "
            f"Valid: {EVENT_TYPES}."
        )

    if cat.events is None:
        cat.detect_events(**(detect_events_kwargs or {}))
    events_sub = cat.events[cat.events["event_type"].isin(requested_types)]

    if len(events_sub):
        inclusion, exclusion, convention, n_incl, n_excl = _gather_inc_excl(
            jc_ad, events_sub, junction_id_convention=junction_id_convention,
        )
    else:
        empty = sp.csr_matrix((jc_ad.n_obs, 0), dtype=np.float32)
        inclusion, exclusion = empty, empty
        convention = junction_id_convention
        n_incl = n_excl = np.zeros(0, dtype=np.int64)

    computable = (n_incl > 0) & (n_excl > 0)
    n_incomputable = int((~computable).sum())
    if n_incomputable:
        n_both = int((n_incl == 0).sum() + (n_excl == 0).sum()) - n_incomputable
        warnings.warn(
            f"pp.compute_psi: {n_incomputable} of {len(computable)} event(s) "
            "have no junction at all on one whole side — never defined, or "
            "absent from mod['junction'] — so ψ is NaN in every cell and that "
            "inclusion/exclusion column is all-zero; the zero means 'never "
            "measured', not 'measured as zero'. They are flagged "
            "var['psi_incomputable']; drop them rather than reading ψ = 0. "
            "detect_events gives every RI event an empty inclusion-junction "
            "list, so RI is always in this state."
            + (f" ({n_both} event(s) lost both sides.)" if n_both else ""),
            UserWarning,
            stacklevel=2,
        )

    total = _dense(inclusion + exclusion)
    measured = computable & (total >= min_total) & (total > 0)

    # Divide in place into the densified inclusion counts: ψ, inclusion and
    # total are the three largest arrays here and only two need to coexist.
    psi = _dense(inclusion).astype(np.float32, copy=False)
    np.divide(psi, total, out=psi, where=measured)
    psi[~measured] = np.nan

    # The junction-list columns stay on catalog.events: they are the same
    # data under the same event_id index, lrdata's writer JSON-encodes them
    # there, and a list-valued var column makes the modality unwritable.
    var = events_sub.drop(columns=list(_JUNCTION_LIST_COLUMNS))
    var["coverage_min"] = total.min(axis=0).astype(np.int64)
    var["n_inclusion_junctions_present"] = n_incl
    var["n_exclusion_junctions_present"] = n_excl
    var["psi_incomputable"] = ~computable
    if "ri_approximate" not in var.columns:
        var["ri_approximate"] = np.zeros(len(var), dtype=bool)

    ev_ad = AnnData(
        X=psi,
        obs=pd.DataFrame(index=jc_ad.obs_names.copy()),
        var=var,
        layers={
            "inclusion": sp.csr_matrix(inclusion, dtype=np.float32),
            "exclusion": sp.csr_matrix(exclusion, dtype=np.float32),
        },
    )
    ev_ad.uns["psi_params"] = {
        "event_types": sorted(requested_types),
        "min_total": int(min_total),
        "junction_id_convention": convention,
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


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def _gather_inc_excl(
    jc_ad: AnnData,
    events_sub: pd.DataFrame,
    *,
    junction_id_convention: Literal["auto", "intronic", "exonic_boundary"],
) -> tuple[sp.csr_matrix, sp.csr_matrix, str, np.ndarray, np.ndarray]:
    """Inclusion & exclusion read totals per (cell, event).

    Builds sparse projectors ``M_incl``, ``M_excl`` of shape
    ``(n_junctions, n_events)`` whose column ``e`` holds ``1/k`` on the
    ``k`` junctions of that side that are present in the modality, so
    ``counts @ M`` is the per-side mean. Junction IDs are first aligned
    to the coordinate convention of the current junction modality; a
    complete mismatch raises before any projection.

    Returns ``(inclusion, exclusion, resolved_convention,
    n_inclusion_present, n_exclusion_present)``; the two count vectors
    are what the caller turns into ``var['psi_incomputable']``.
    """
    jc_to_idx, resolved_convention = _resolve_event_junction_lookup(
        jc_ad.var_names, events_sub, convention=junction_id_convention,
    )
    n_junctions = jc_ad.n_vars
    n_events = len(events_sub)

    def _build_projector(col_name: str) -> tuple[sp.csr_matrix, set, np.ndarray]:
        # Flatten every event's junction list once and assemble the COO
        # triplets with array ops: a per-event Python loop over the events
        # table otherwise dominates the whole call.
        jid_lists = events_sub[col_name].to_numpy()
        sizes = np.fromiter(map(len, jid_lists), dtype=np.int64, count=n_events)
        flat = list(chain.from_iterable(jid_lists))
        cols = np.repeat(np.arange(n_events, dtype=np.int64), sizes)
        rows = np.fromiter(
            (jc_to_idx.get(j, -1) for j in flat),
            dtype=np.int64, count=len(flat),
        )
        found = rows >= 0
        missing = {flat[i] for i in np.flatnonzero(~found)}
        rows, cols = rows[found], cols[found]
        # Average over the junctions actually present in the modality, not
        # over the number the event defines: a filtered-out junction would
        # otherwise divide the denominator while contributing nothing.
        n_present = np.bincount(cols, minlength=n_events)
        weights = (1.0 / n_present[cols]).astype(np.float32)
        projector = sp.csr_matrix(
            (weights, (rows, cols)), shape=(n_junctions, n_events),
        )
        return projector, missing, n_present

    M_incl, missing_incl, n_incl = _build_projector("inclusion_junctions")
    M_excl, missing_excl, n_excl = _build_projector("exclusion_junctions")

    missing = missing_incl | missing_excl
    if missing:
        warnings.warn(
            f"pp.compute_psi: {len(missing)} junction(s) referenced by events "
            "are missing from mod['junction'].var_names, so those sides are "
            "averaged over their surviving junctions only (see "
            "var['n_inclusion_junctions_present']). First few: "
            f"{sorted(missing)[:5]!r}. Check whether pp.filter_junctions "
            "removed them.",
            UserWarning,
            stacklevel=3,
        )

    X = jc_ad.X.tocsr() if sp.issparse(jc_ad.X) else sp.csr_matrix(jc_ad.X)
    return X @ M_incl, X @ M_excl, resolved_convention, n_incl, n_excl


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
