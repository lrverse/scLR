"""Per-UMI majority-vote primitive.

DESIGN Principle 4: any rate computed from BAM uses per-UMI majority
vote on read-collapsed UMIs, *not* per-read counting — long-read PCR
duplicates are large and biased. This primitive is the canonical
implementation. It is used by every ``bam.recover_*`` function so the
biology stays consistent (one molecule → one vote regardless of PCR
depth).

The vote model intentionally distinguishes:

  - **ambiguous** UMIs (equal evidence for ≥2 outcomes, total ≥ 1)
  - **empty** UMIs (no callable evidence — e.g., every read had a
    deletion at the editing site)

These are reported back to the caller for QC; neither one contributes
to a count. Callers that want to be lenient can post-process the
metrics — *but the default behavior is strict and silent fallbacks are
NOT inserted here*.

This module has no I/O dependencies; it operates on pre-collected
``(cell, umi) -> Counter[outcome]`` dictionaries, so it can be unit-
tested without a BAM.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Hashable, Iterable, Mapping


@dataclass(slots=True)
class UmiVoteResult:
    """Outcome of :func:`umi_majority_vote`.

    Attributes
    ----------
    counts
        ``{(cell, outcome) -> n_umis_supporting}``. The unit is
        *molecules*, not reads.
    metrics
        Bookkeeping: how many UMIs were ambiguous / empty / total.
    """

    counts: dict[tuple[str, Hashable], int] = field(default_factory=dict)
    metrics: dict[str, int] = field(default_factory=dict)


def umi_majority_vote(
    evidence: Mapping[tuple[str, str], Mapping[Hashable, int]],
    *,
    min_reads_per_umi: int = 1,
    umi_read_totals: Mapping[tuple[str, str], int] | None = None,
) -> UmiVoteResult:
    """Collapse per-(cell, umi) read-level evidence into per-cell molecule counts.

    Parameters
    ----------
    evidence
        ``{(cell, umi) -> {outcome -> n_reads}}``. ``outcome`` is any
        hashable — a base ('A'/'G'), a junction ID, a polyA-site ID,
        etc. The mapping value is the number of reads supporting that
        outcome within the (cell, umi) cluster.
    min_reads_per_umi
        Skip (cell, umi) clusters with fewer than this many total reads
        (sicelore-2's ``RN`` filter). Read totals come from
        ``umi_read_totals`` if supplied — that lets the caller count
        reads that were filtered downstream (e.g., reads with a
        deletion at the editing site) toward ``RN`` without letting
        them participate in the vote. When ``umi_read_totals`` is
        ``None``, ``RN`` is just the sum of read counts in ``evidence``.
    umi_read_totals
        Optional ``{(cell, umi) -> n_reads_total}`` override. Reads
        that pass BC/MAPQ filters but contribute no callable outcome
        (deletion at site, indeterminate base, ...) should still count
        toward ``RN`` — pass that count here so the filter behaves like
        sicelore-2's ``--MIN_RN``.

    Returns
    -------
    UmiVoteResult
        ``counts`` keyed by ``(cell, winning_outcome)``; ``metrics``
        with keys ``n_umis``, ``umi_below_min_reads``, ``umi_empty``,
        ``umi_ambiguous``, ``umi_voted``.

    Notes
    -----
    A UMI is **ambiguous** when two or more outcomes tie for the lead
    AND the leading count is > 0. An ambiguous UMI contributes zero
    counts; the caller can look at ``metrics['umi_ambiguous']`` to
    decide whether to expose this as a QC warning.
    """
    counts: dict[tuple[str, Hashable], int] = defaultdict(int)
    metrics: dict[str, int] = defaultdict(int)
    metrics["n_umis"] = len(evidence)

    for key, outcomes in evidence.items():
        rn = (
            umi_read_totals.get(key, sum(outcomes.values()))
            if umi_read_totals is not None
            else sum(outcomes.values())
        )
        if rn < min_reads_per_umi:
            metrics["umi_below_min_reads"] += 1
            continue
        if not outcomes:
            metrics["umi_empty"] += 1
            continue

        # Find the leading outcome(s).
        max_n = max(outcomes.values())
        if max_n == 0:
            metrics["umi_empty"] += 1
            continue
        leaders = [o for o, n in outcomes.items() if n == max_n]
        if len(leaders) > 1:
            metrics["umi_ambiguous"] += 1
            continue
        winner = leaders[0]
        cell = key[0]
        counts[(cell, winner)] += 1
        metrics["umi_voted"] += 1

    return UmiVoteResult(counts=dict(counts), metrics=dict(metrics))


def collect_umi_evidence(
    triples: Iterable[tuple[str, str, Hashable]],
) -> dict[tuple[str, str], dict[Hashable, int]]:
    """Convenience: turn an iterable of ``(cell, umi, outcome)`` into the
    nested-dict shape :func:`umi_majority_vote` wants.

    Used by :mod:`sclr.bam.editing` / :mod:`sclr.bam.apa` /
    :mod:`sclr.bam.junction` to assemble evidence in one pass over reads.
    """
    out: dict[tuple[str, str], dict[Hashable, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for cell, umi, outcome in triples:
        if not umi:
            continue
        out[(cell, umi)][outcome] += 1
    # Convert inner defaultdicts to plain dicts so callers can't keep adding.
    return {k: dict(v) for k, v in out.items()}
