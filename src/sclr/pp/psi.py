"""Per-cell ψ for the catalog's splicing events → ``mod["event"]``."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from itertools import chain

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import EVENT_TYPES, LongData

from sclr._resolvers import distinct_events


def compute_psi(
    ldata: LongData,
    *,
    event_types: Iterable[str] = EVENT_TYPES,
    min_total: int = 10,
    copy: bool = False,
) -> LongData | None:
    """Build ``mod["event"]`` with per-cell ψ from junction counts.

    For each event, inclusion and exclusion are the per-side means of the
    counts of the junctions present in ``mod["junction"]``, and
    ``ψ = inclusion / (inclusion + exclusion)``. ψ is NaN when the total is
    below ``min_total`` or zero. The events and their inclusion side are
    SUPPA2's, so ψ has SUPPA2's meaning; events with the same inclusion and
    exclusion junctions have the same ψ and enter once, as the first in
    catalog order. RI has no inclusion junction, so RI events are never
    computable here.

    Parameters
    ----------
    ldata
        Container with ``mod["junction"]`` and a catalog whose ``events``
        table has been built (:meth:`~lrdata.TranscriptCatalog.detect_events`).
    event_types
        Event types to include.
    min_total
        Minimum inclusion + exclusion for a non-NaN ψ.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy). ``mod["event"]`` holds ``X`` (dense float32 ψ),
    layers ``inclusion`` / ``exclusion``, the ``catalog.events`` columns in
    ``var`` plus ``coverage_min``, ``n_inclusion_junctions_present``,
    ``n_exclusion_junctions_present`` and ``psi_incomputable`` (True when
    a whole side has no junction in the modality: ψ is NaN in every cell
    and that side's layer column is all-zero because it was never
    measured), and ``uns["psi_params"]``.
    """
    if copy:
        ldata = ldata.copy()
    jc = ldata.require("junction")
    cat = ldata.catalog
    if cat is None:
        msg = "ldata.catalog is required: event definitions live on catalog.events"
        raise ValueError(msg)
    requested = set(event_types)
    unknown = requested - set(EVENT_TYPES)
    if unknown:
        msg = f"unknown event_types {sorted(unknown)!r}; valid: {EVENT_TYPES}"
        raise ValueError(msg)
    if cat.events is None:
        msg = "catalog has no events; call ldata.catalog.detect_events() first"
        raise ValueError(msg)
    events = distinct_events(cat.events[cat.events["event_type"].isin(requested)])

    if len(events):
        inclusion, exclusion, n_incl, n_excl = _gather_inc_excl(jc, events)
    else:
        inclusion = exclusion = sp.csr_matrix((jc.n_obs, 0), dtype=np.float32)
        n_incl = n_excl = np.zeros(0, dtype=np.int64)

    computable = (n_incl > 0) & (n_excl > 0)
    if not computable.all():
        warnings.warn(
            f"{int((~computable).sum())} of {computable.size} event(s) have no junction on one "
            "whole side (RI always; otherwise the junctions are absent from mod['junction']): "
            "ψ is NaN in every cell and var['psi_incomputable'] flags them",
            UserWarning, stacklevel=2,
        )

    total = (inclusion + exclusion).toarray()
    measured = computable & (total >= min_total) & (total > 0)
    psi = inclusion.toarray().astype(np.float32)
    np.divide(psi, total, out=psi, where=measured)
    psi[~measured] = np.nan

    # The list-valued junction columns stay on catalog.events; a list column
    # would make the modality unwritable.
    var = events.drop(columns=["inclusion_junctions", "exclusion_junctions"])
    var["coverage_min"] = total.min(axis=0).astype(np.int64) if total.size else np.zeros(0, np.int64)
    var["n_inclusion_junctions_present"] = n_incl
    var["n_exclusion_junctions_present"] = n_excl
    var["psi_incomputable"] = ~computable

    ev = AnnData(
        X=psi,
        obs=pd.DataFrame(index=jc.obs_names.copy()),
        var=var,
        layers={
            "inclusion": sp.csr_matrix(inclusion, dtype=np.float32),
            "exclusion": sp.csr_matrix(exclusion, dtype=np.float32),
        },
    )
    ev.uns["psi_params"] = {"event_types": sorted(requested), "min_total": int(min_total)}
    if "event" in ldata.mod:
        warnings.warn("replacing the existing event modality", UserWarning, stacklevel=2)
    ldata.mod["event"] = ev
    ldata.update()
    return ldata if copy else None


def _gather_inc_excl(jc: AnnData, events: pd.DataFrame):
    """Compute per-(cell, event) inclusion and exclusion means via sparse projectors.

    Each projector holds ``1/k`` on the ``k`` junctions of its side present in ``jc``.
    """
    lookup = {str(j): i for i, j in enumerate(jc.var_names)}
    event_jids = set(chain.from_iterable(events["inclusion_junctions"])) | set(
        chain.from_iterable(events["exclusion_junctions"])
    )
    if not event_jids:
        msg = "the selected events reference no junction ids"
        raise ValueError(msg)
    if not event_jids & lookup.keys():
        msg = (
            "none of the selected event junction ids are in mod['junction'].var_names; "
            "ids must be the catalog's chrom:start-end:strand intron spans "
            "(pp.harmonize_junction_ids realigns an externally keyed matrix)"
        )
        raise ValueError(msg)

    n_events = len(events)
    missing: set[str] = set()

    def projector(col: str) -> tuple[sp.csr_matrix, np.ndarray]:
        lists = events[col].to_numpy()
        sizes = np.fromiter(map(len, lists), dtype=np.int64, count=n_events)
        flat = list(chain.from_iterable(lists))
        cols = np.repeat(np.arange(n_events), sizes)
        rows = np.fromiter((lookup.get(j, -1) for j in flat), dtype=np.int64, count=len(flat))
        found = rows >= 0
        missing.update(flat[i] for i in np.flatnonzero(~found))
        rows, cols = rows[found], cols[found]
        n_present = np.bincount(cols, minlength=n_events)
        weights = (1.0 / n_present[cols]).astype(np.float32)
        return sp.csr_matrix((weights, (rows, cols)), shape=(jc.n_vars, n_events)), n_present

    M_incl, n_incl = projector("inclusion_junctions")
    M_excl, n_excl = projector("exclusion_junctions")
    if missing:
        warnings.warn(
            f"{len(missing)} junction(s) referenced by events are missing from "
            f"mod['junction'].var_names (e.g. {sorted(missing)[:5]!r}); those sides are "
            "averaged over the junctions that remain",
            UserWarning, stacklevel=3,
        )
    X = jc.X.tocsr() if sp.issparse(jc.X) else sp.csr_matrix(jc.X)
    return X @ M_incl, X @ M_excl, n_incl, n_excl
