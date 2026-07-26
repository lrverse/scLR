"""Cell-type-specific intron retention.

Thin wrapper over :func:`tl.dsplice` restricted to ``event_type='RI'``,
plus an ``approximate`` column that carries ``mod['event']``
``var['ri_approximate']`` onto every result row. A True flag means that
event's ψ came from transcript proportions rather than BAM read
coverage — informative, but less precise than a coverage-based RI ψ.

Nothing in scLR currently writes ``ri_approximate``: the only event
producer, :func:`pp.compute_psi`, is junction-derived throughout, so it
leaves the column absent and the ``approximate`` column does not appear.
The flag exists for a proportion-derived RI producer to set. It is
deliberately **not** defaulted to False — a column that is always False
reads as "checked, and this ψ is coverage-based", a claim nothing here
has verified.

Caveat — RI ψ is not measurable from ``detect_events`` alone
------------------------------------------------------------
``catalog.detect_events`` gives every RI event an **empty**
``inclusion_junctions`` list (retention is the absence of a junction, so
there is no junction to count). :func:`pp.compute_psi` consequently
writes ψ = NaN and inclusion = 0 for those events, and
:func:`tl.dsplice` drops them with a ``UserWarning`` instead of
reporting a spurious "no difference". On a purely junction-derived
event modality this wrapper therefore returns an empty table — the RI
inclusion signal has to come from read coverage over the intron body.
"""

from __future__ import annotations

from typing import Optional

from lrdata import LongData
from sclr.tl.dsplice import DSPLICEMethod, dsplice


__all__ = ["intron_retention"]


def intron_retention(
    ldata: LongData,
    groupby: str,
    *,
    method: DSPLICEMethod = "t_test",
    reference: Optional[str] = None,
    min_coverage: int = 10,
    min_cells_per_group: int = 5,
    key_added: str = "intron_retention",
    copy: bool = False,
) -> Optional[LongData]:
    """RI-event subset of :func:`tl.dsplice` plus an ``approximate`` flag.

    The wrapper exists so that user code can express "test intron
    retention specifically" without remembering that ``"RI"`` is the
    right ``event_type`` filter, and so that BAM-derived RI
    quantification gets its own entry point.

    Parameters
    ----------
    ldata
        Target container with an ``event`` modality.
    groupby, method, reference, min_coverage, min_cells_per_group, copy
        Forwarded verbatim to :func:`tl.dsplice` (with
        ``event_types=["RI"]``).
    key_added
        ``ldata.mod["event"].uns[key_added]``.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.

    Results
    -------
    The :func:`tl.dsplice` payload at
    ``ldata.mod["event"].uns[key_added]``, whose ``tables["results"]``
    gains an ``approximate`` column when ``mod['event'].var`` carries
    ``ri_approximate``. :func:`pp.compute_psi` does not write that
    column — its ψ is junction-derived by construction — so the column
    appears only if a coverage-based RI producer set it. Read the module
    docstring before interpreting an empty table.
    """
    if copy:
        ldata = ldata.copy()

    dsplice(
        ldata, groupby,
        method=method, reference=reference,
        min_coverage=min_coverage, min_cells_per_group=min_cells_per_group,
        event_types=["RI"],
        key_added=key_added, copy=False,
    )

    ev = ldata.mod["event"]
    payload = ev.uns[key_added]
    results = payload["tables"]["results"]
    if "ri_approximate" in ev.var.columns and len(results) > 0:
        results = results.copy()
        results["approximate"] = (
            results.index.get_level_values("event_id")
            .map(ev.var["ri_approximate"].astype(bool))
        )
        payload["tables"]["results"] = results
        payload["results"] = results

    return ldata if copy else None
