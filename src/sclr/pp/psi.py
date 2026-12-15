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

from sclr._resolvers import distinct_events, resolve_counts_matrix


def _sparse_col_min(mat: sp.csr_matrix, n_rows: int) -> np.ndarray:
    """Per-column minimum of a non-negative sparse CSR matrix in O(nnz)."""
    n_cols = mat.shape[1]
    out = np.zeros(n_cols, dtype=np.float32)
    if n_rows == 0 or n_cols == 0 or mat.nnz == 0:
        return out
    col_nnz = np.bincount(mat.indices, minlength=n_cols)
    dense_cols = np.flatnonzero(col_nnz == n_rows)
    if dense_cols.size:
        csc = mat.tocsc()
        for j in dense_cols:
            s, e = int(csc.indptr[j]), int(csc.indptr[j + 1])
            out[j] = np.float32(csc.data[s:e].min())
    return out


def compute_psi(
    ldata: LongData,
    *,
    event_types: Iterable[str] = EVENT_TYPES,
    min_total: float = 10,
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
    if (
        isinstance(min_total, bool)
        or not isinstance(min_total, (int, float, np.integer, np.floating))
        or not np.isfinite(min_total)
        or float(min_total) < 0.0
    ):
        msg = f"min_total must be a finite number >= 0, got {min_total!r}"
        raise ValueError(msg)

    requested = set(event_types)
    if not requested:
        msg = "event_types must be non-empty"
        raise ValueError(msg)
    unknown = requested - set(EVENT_TYPES)
    if unknown:
        msg = f"unknown event_types {sorted(unknown)!r}; valid: {EVENT_TYPES}"
        raise ValueError(msg)

    jc_check = ldata.require("junction")
    cat = ldata.catalog
    if cat is None:
        msg = "ldata.catalog is required: event definitions live on catalog.events"
        raise ValueError(msg)
    if cat.events is None:
        msg = "catalog has no events; call ldata.catalog.detect_events() first"
        raise ValueError(msg)
    if not jc_check.var_names.is_unique:
        msg = "mod['junction'].var_names must be unique"
        raise ValueError(msg)
    if not cat.events.index.is_unique:
        msg = "catalog.events.index must be unique"
        raise ValueError(msg)
    if "log1p" in jc_check.uns:
        msg = "mod['junction'].X is log-transformed (uns['log1p']); compute_psi requires raw junction counts"
        raise ValueError(msg)

    X_raw = resolve_counts_matrix(jc_check, None, require_nonnegative_int=False, sparse=True)
    events = distinct_events(cat.events[cat.events["event_type"].isin(requested)])
    n_obs = jc_check.n_obs
    n_events = len(events)

    if n_events:
        inclusion, exclusion, n_incl, n_excl = _gather_inc_excl(jc_check, X_raw, events)
    else:
        inclusion = sp.csr_matrix((n_obs, 0), dtype=np.float32)
        exclusion = sp.csr_matrix((n_obs, 0), dtype=np.float32)
        n_incl = np.zeros(0, dtype=np.int64)
        n_excl = np.zeros(0, dtype=np.int64)

    computable = (n_incl > 0) & (n_excl > 0)
    if not computable.all():
        warnings.warn(
            f"{int((~computable).sum())} of {computable.size} event(s) have no junction on one "
            "whole side (RI always; otherwise the junctions are absent from mod['junction']): "
            "ψ is NaN in every cell and var['psi_incomputable'] flags them",
            UserWarning, stacklevel=2,
        )

    total_csr = (inclusion.astype(np.float64) + exclusion.astype(np.float64)).tocsr()
    total_csr.sum_duplicates()
    total_csr.eliminate_zeros()

    psi = np.full((n_obs, n_events), np.nan, dtype=np.float32)
    min_tot = float(min_total)
    if total_csr.nnz:
        t_rows = np.repeat(np.arange(n_obs, dtype=np.int64), np.diff(total_csr.indptr))
        t_cols = total_csr.indices
        t_vals = total_csr.data
        meas = computable[t_cols] & (t_vals >= min_tot) & (t_vals > 0.0)
        if meas.any():
            m_rows = t_rows[meas]
            m_cols = t_cols[meas]
            m_tot = t_vals[meas]
            psi[m_rows, m_cols] = 0.0
            if inclusion.nnz:
                i_rows = np.repeat(np.arange(n_obs, dtype=np.int64), np.diff(inclusion.indptr))
                ok = ~np.isnan(psi[i_rows, inclusion.indices])
                if ok.any():
                    psi[i_rows[ok], inclusion.indices[ok]] = inclusion.data[ok]
            psi[m_rows, m_cols] = (psi[m_rows, m_cols].astype(np.float64) / m_tot).astype(np.float32)

    # Sequence-valued columns stay on catalog.events; tuple columns cannot be
    # serialized on AnnData.var.
    var = events.drop(
        columns=[
            "inclusion_junctions",
            "exclusion_junctions",
            "inclusion_transcripts",
            "exclusion_transcripts",
        ],
        errors="ignore",
    ).copy()
    var["coverage_min"] = _sparse_col_min(total_csr, n_obs)
    var["n_inclusion_junctions_present"] = n_incl
    var["n_exclusion_junctions_present"] = n_excl
    var["psi_incomputable"] = ~computable

    ev = AnnData(
        X=psi,
        obs=pd.DataFrame(index=jc_check.obs_names.copy()),
        var=var,
        layers={"inclusion": inclusion, "exclusion": exclusion},
    )
    ev.uns["psi_params"] = {"event_types": sorted(requested), "min_total": float(min_total) if not float(min_total).is_integer() else int(min_total)}

    if copy:
        ldata = ldata.copy()
    if "event" in ldata.mod:
        warnings.warn("replacing the existing event modality", UserWarning, stacklevel=2)
    ldata.mod["event"] = ev
    return ldata if copy else None


def _gather_inc_excl(jc: AnnData, X_raw, events: pd.DataFrame):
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
        weights = (1.0 / n_present[cols]).astype(np.float64)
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
    X = X_raw.tocsr(copy=False) if sp.issparse(X_raw) else sp.csr_matrix(X_raw)
    inc = (X @ M_incl).tocsr().astype(np.float32, copy=False)
    inc.sum_duplicates()
    inc.eliminate_zeros()
    exc = (X @ M_excl).tocsr().astype(np.float32, copy=False)
    exc.sum_duplicates()
    exc.eliminate_zeros()
    return inc, exc, n_incl, n_excl
