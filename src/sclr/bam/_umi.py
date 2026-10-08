"""One molecule, one vote: collapse per-(cell, UMI) read evidence into molecule counts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping


def umi_majority_vote(
    evidence: Mapping[tuple[str, str], Mapping[Hashable, int]],
    *,
    min_reads_per_umi: int = 1,
    umi_read_totals: Mapping[tuple[str, str], int] | None = None,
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

    Returns
    -------
    counts, metrics
        ``metrics`` tallies ``n_umis``, ``umi_below_min_reads``,
        ``umi_empty``, ``umi_ambiguous`` (two outcomes tied for the lead;
        the molecule contributes nothing) and ``umi_voted``.
    """
    counts: dict[tuple[str, Hashable], int] = defaultdict(int)
    metrics: dict[str, int] = defaultdict(int)
    metrics["n_umis"] = len(evidence)
    for key, outcomes in evidence.items():
        rn = sum(outcomes.values()) if umi_read_totals is None else umi_read_totals.get(key, sum(outcomes.values()))
        if rn < min_reads_per_umi:
            metrics["umi_below_min_reads"] += 1
            continue
        max_n = max(outcomes.values(), default=0)
        if max_n == 0:
            metrics["umi_empty"] += 1
            continue
        leaders = [o for o, n in outcomes.items() if n == max_n]
        if len(leaders) > 1:
            metrics["umi_ambiguous"] += 1
            continue
        counts[(key[0], leaders[0])] += 1
        metrics["umi_voted"] += 1
    return dict(counts), dict(metrics)


def collect_umi_evidence(
    triples: Iterable[tuple[str, str, Hashable]],
) -> dict[tuple[str, str], dict[Hashable, int]]:
    """``{(cell, umi): {outcome: n_reads}}`` from ``(cell, umi, outcome)`` reads; UMI-less reads are dropped."""
    out: dict[tuple[str, str], dict[Hashable, int]] = defaultdict(lambda: defaultdict(int))
    for cell, umi, outcome in triples:
        if umi:
            out[(cell, umi)][outcome] += 1
    return {k: dict(v) for k, v in out.items()}
