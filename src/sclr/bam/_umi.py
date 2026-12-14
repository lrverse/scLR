"""One molecule, one vote: collapse per-(cell, UMI) read evidence into molecule counts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping

#: Tag values emitted by long-read pipelines (wf-single-cell ``-``, IsoQuant ``*``/``.``)
#: to denote an absent or unassigned barcode / UMI.
_MISSING_TAGS: frozenset[str] = frozenset(("", "-", "*", "."))


def is_missing_tag(value: object) -> bool:
    """Return True when a SAM barcode/UMI tag is empty or a known missing sentinel."""
    if value is None:
        return True
    if isinstance(value, str):
        return value in _MISSING_TAGS
    return str(value) in _MISSING_TAGS


def umi_majority_vote(
    evidence: Mapping[tuple[str, str], Mapping[Hashable, int]],
    *,
    min_reads_per_umi: int = 1,
    umi_read_totals: Mapping[tuple[str, str], int] | None = None,
    strict_majority: bool = False,
) -> tuple[dict[tuple[str, Hashable], int], dict[str, int]]:
    """Majority outcome per ``(cell, umi)``, summed into ``{(cell, outcome): n_molecules}``.

    Parameters
    ----------
    evidence
        ``{(cell, umi): {outcome: n_reads}}``.
    min_reads_per_umi
        Molecules seen in fewer reads do not vote. Read totals come from
        ``umi_read_totals`` when given (so reads that carried no callable
        outcome still count toward the total), else from ``evidence``.
    umi_read_totals
        ``{(cell, umi): n_reads}`` override for the per-molecule total.
        Keys present in ``umi_read_totals`` with no entry in ``evidence``
        are tallied under ``umi_below_min_reads`` or ``umi_empty``.
    strict_majority
        When ``True``, require the leading outcome to hold strictly more than
        half of the molecule's callable reads (``2 * max_n > callable_total``);
        otherwise require a unique plurality leader.

    Returns
    -------
    counts, metrics
        ``metrics`` tallies ``n_umis``, ``umi_below_min_reads``,
        ``umi_empty``, ``umi_ambiguous`` (no clear winner; the molecule
        contributes nothing) and ``umi_voted``.
    """
    counts: dict[tuple[str, Hashable], int] = defaultdict(int)
    metrics: dict[str, int] = defaultdict(int)

    all_keys = (
        evidence.keys()
        if umi_read_totals is None
        else (evidence.keys() | umi_read_totals.keys())
    )
    metrics["n_umis"] = len(all_keys)

    for key in all_keys:
        outcomes = evidence.get(key)
        if umi_read_totals is not None and key in umi_read_totals:
            rn = umi_read_totals[key]
        else:
            rn = sum(outcomes.values()) if outcomes else 0
        if rn < min_reads_per_umi:
            metrics["umi_below_min_reads"] += 1
            continue
        if not outcomes:
            metrics["umi_empty"] += 1
            continue
        total_obs = 0
        max_n = 0
        leader: Hashable = None
        tied = False
        for o, n in outcomes.items():
            total_obs += n
            if n > max_n:
                max_n, leader, tied = n, o, False
            elif n == max_n and n > 0:
                tied = True
        if max_n == 0:
            metrics["umi_empty"] += 1
            continue
        if tied or (strict_majority and 2 * max_n <= rn):
            metrics["umi_ambiguous"] += 1
            continue
        counts[(key[0], leader)] += 1
        metrics["umi_voted"] += 1
    return dict(counts), dict(metrics)


def collect_umi_evidence(
    triples: Iterable[tuple[str, str, Hashable]],
) -> dict[tuple[str, str], dict[Hashable, int]]:
    """``{(cell, umi): {outcome: n_reads}}`` from ``(cell, umi, outcome)`` reads; UMI-less reads are dropped."""
    out: dict[tuple[str, str], dict[Hashable, int]] = defaultdict(lambda: defaultdict(int))
    for cell, umi, outcome in triples:
        if not is_missing_tag(umi):
            out[(cell, str(umi))][outcome] += 1
    return {k: dict(v) for k, v in out.items()}
