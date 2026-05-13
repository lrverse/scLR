"""Local splicing event detection (SUPPA2-style).

Detects seven event types from a :class:`TranscriptCatalog`:

==========  =========================================================
Type        Definition
==========  =========================================================
SE          Skipped exon — middle exon E flanked by exons U and D,
            included via two junctions and excluded via one.
A5SS        Alternative 5' splice site — alternative donor (intron
            5' end varies; acceptor shared).
A3SS        Alternative 3' splice site — alternative acceptor (intron
            3' end varies; donor shared).
RI          Retained intron — a junction whose coordinates lie inside
            another transcript's exon of the same gene.
MX          Mutually exclusive exons — pair of exons sharing flanking
            U and D, never co-occurring in a transcript.
AF          Alternative first exon — different first exons sharing a
            common second exon.
AL          Alternative last exon — different last exons sharing a
            common penultimate exon.
==========  =========================================================

Event IDs follow SUPPA2 convention::

    <gene_id>;<TYPE>:<chrom>:<key_coords>:<strand>

where ``<key_coords>`` use **exonic boundary positions adjacent to the
intron(s)**, not intronic coordinates. (Junction IDs in :mod:`sclr.core.gtf`
use 1-based intronic coordinates; the two conventions are intentional —
event IDs match SUPPA2 / SUPPA2 GTF tools.)

Strand handling
---------------
All coordinate references are genomic. The donor / acceptor *role*
flips on the negative strand, but the coordinate values do not. The
``strand`` field is the last token of the event ID.

The output table has the columns specified in
``sclr._constants.VAR_EVENT_COLS`` (minus ``coverage_min`` and
``ri_approximate``, which are populated per-cell by ``pp.compute_psi``):

- ``event_type``     str (SE/A5SS/A3SS/RI/MX/AF/AL)
- ``gene_id``        str
- ``alt_region``     str ("chrom:start-end") — the alternatively spliced region
- ``strand``         str ("+", "-", or ".")
- ``inclusion_junctions``  list[str] of junction IDs
- ``exclusion_junctions``  list[str] of junction IDs
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd

from sclr._constants import EVENT_TYPES

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def detect_events(
    transcripts: pd.DataFrame,
    exons: pd.DataFrame,
    junctions: pd.DataFrame,
    *,
    types: Iterable[str] = EVENT_TYPES,
    min_transcripts_per_gene: int = 2,
) -> pd.DataFrame:
    """Detect splicing events from catalog tables.

    Parameters
    ----------
    transcripts
        Catalog transcripts table (indexed by tx_id, must have ``gene_id``,
        ``strand``, ``chrom``).
    exons
        Long-form exons table (columns: tx_id, chrom, start, end, strand,
        and optionally exon_number).
    junctions
        Catalog junctions table (indexed by junction_id, columns:
        chrom, start, end, strand, gene_id, gene_ids_all).
    types
        Event types to detect. Default: all seven.
    min_transcripts_per_gene
        Skip genes with fewer than this many transcripts.

    Returns
    -------
    pandas.DataFrame
        Events indexed by SUPPA2-format event_id. Empty (with columns
        defined) if no events found.
    """
    requested = set(types)
    unknown = requested - set(EVENT_TYPES)
    if unknown:
        raise ValueError(
            f"Unknown event types: {sorted(unknown)!r}. "
            f"Valid: {EVENT_TYPES}."
        )

    # --- pre-index ---------------------------------------------------------
    # exons grouped by tx_id, each sorted by genomic start
    exons_by_tx: dict[str, pd.DataFrame] = {
        tid: grp.sort_values("start", kind="stable").reset_index(drop=True)
        for tid, grp in exons.groupby("tx_id", sort=False)
    }
    txs_by_gene: dict[str, list[str]] = {
        g: list(grp.index)
        for g, grp in transcripts.groupby("gene_id", sort=False)
    }

    # Per-gene junction sets. A junction may belong to multiple genes
    # (antisense / overlapping loci); we honor gene_ids_all.
    junc_set_by_gene: dict[str, set[tuple[str, int, int, str]]] = defaultdict(set)
    junc_id_by_key: dict[tuple[str, int, int, str], str] = {}
    if len(junctions) > 0:
        for jid, jrow in junctions.iterrows():
            key = (jrow["chrom"], int(jrow["start"]), int(jrow["end"]), jrow["strand"])
            junc_id_by_key[key] = jid
            for g in str(jrow["gene_ids_all"]).split("|"):
                junc_set_by_gene[g].add(key)

    # accumulators
    rows: list[dict[str, object]] = []

    # --- per-gene loop -----------------------------------------------------
    for gene_id, gene_tx_ids in txs_by_gene.items():
        if len(gene_tx_ids) < min_transcripts_per_gene:
            continue

        gene_strand = transcripts.loc[gene_tx_ids[0], "strand"]
        gene_junc_set = junc_set_by_gene.get(gene_id, set())

        # collect per-tx sorted exon coord lists
        tx_exons: dict[str, list[tuple[int, int]]] = {}
        chrom_of_gene: str | None = None
        for tid in gene_tx_ids:
            if tid not in exons_by_tx:
                continue
            ex_df = exons_by_tx[tid]
            chrom_of_gene = ex_df["chrom"].iloc[0]
            tx_exons[tid] = list(
                zip(ex_df["start"].astype(int), ex_df["end"].astype(int))
            )
        if not tx_exons or chrom_of_gene is None:
            continue

        if "SE" in requested:
            rows.extend(
                _detect_se(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    gene_junc_set, junc_id_by_key,
                )
            )
        if "A5SS" in requested or "A3SS" in requested:
            rows.extend(
                _detect_alt_ss(
                    gene_id, chrom_of_gene, gene_strand,
                    gene_junc_set, junc_id_by_key, requested,
                )
            )
        if "RI" in requested:
            rows.extend(
                _detect_ri(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    gene_junc_set, junc_id_by_key,
                )
            )
        if "MX" in requested:
            rows.extend(
                _detect_mx(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    junc_id_by_key,
                )
            )
        if "AF" in requested:
            rows.extend(
                _detect_af(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    junc_id_by_key,
                )
            )
        if "AL" in requested:
            rows.extend(
                _detect_al(
                    gene_id, chrom_of_gene, gene_strand, tx_exons,
                    junc_id_by_key,
                )
            )

    columns = [
        "event_type",
        "gene_id",
        "alt_region",
        "strand",
        "inclusion_junctions",
        "exclusion_junctions",
    ]
    if not rows:
        return pd.DataFrame(columns=columns).rename_axis("event_id")

    # Dedupe on event_id (multiple transcripts can imply same event triple).
    df = pd.DataFrame(rows).drop_duplicates(subset=["event_id"], keep="first")
    df = df.set_index("event_id")[columns]
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _intron_to_junction_id(
    chrom: str, intron_start: int, intron_end: int, strand: str,
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> str | None:
    """Resolve an intron (1-based inclusive) to a known junction ID, or None."""
    return junc_id_by_key.get((chrom, intron_start, intron_end, strand))


# ---------------------------------------------------------------------------
# SE
# ---------------------------------------------------------------------------


def _detect_se(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    gene_junc_set: set[tuple[str, int, int, str]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    """Detect skipped exons via the (U, E, D) triple search."""
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    for tid, exs in tx_exons.items():
        if len(exs) < 3:
            continue
        for i in range(1, len(exs) - 1):
            u_start, u_end = exs[i - 1]
            e_start, e_end = exs[i]
            d_start, d_end = exs[i + 1]

            # Exclusion intron (U → D): if it exists in the gene's junction
            # set, we have a transcript that skips E.
            excl_intron = (chrom, u_end + 1, d_start - 1, strand)
            if excl_intron not in gene_junc_set:
                continue
            # Inclusion introns must also exist (they should, since we got
            # here from a real transcript that includes E).
            incl1 = (chrom, u_end + 1, e_start - 1, strand)
            incl2 = (chrom, e_end + 1, d_start - 1, strand)
            if incl1 not in gene_junc_set or incl2 not in gene_junc_set:
                continue

            event_id = (
                f"{gene_id};SE:{chrom}:"
                f"{u_end}-{e_start}:{e_end}-{d_start}:{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            events.append({
                "event_id": event_id,
                "event_type": "SE",
                "gene_id": gene_id,
                "alt_region": f"{chrom}:{e_start}-{e_end}",
                "strand": strand,
                "inclusion_junctions": [
                    junc_id_by_key[incl1], junc_id_by_key[incl2],
                ],
                "exclusion_junctions": [junc_id_by_key[excl_intron]],
            })

    return events


# ---------------------------------------------------------------------------
# A5SS / A3SS
# ---------------------------------------------------------------------------


def _detect_alt_ss(
    gene_id: str,
    chrom: str,
    strand: str,
    gene_junc_set: set[tuple[str, int, int, str]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
    requested: set[str],
) -> list[dict[str, object]]:
    """Detect A5SS and A3SS by grouping junctions on shared endpoints."""
    events: list[dict[str, object]] = []

    # group junctions in this gene by (chrom, end, strand) — varying start
    by_end: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    # group by (chrom, start, strand) — varying end
    by_start: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for c, s, e, st in gene_junc_set:
        if c != chrom or st != strand:
            continue
        by_end[(c, e, st)].append(s)
        by_start[(c, s, st)].append(e)

    # Junctions with same end, different starts:
    #   + strand → same acceptor (intron end = exon start - 1 = same downstream
    #              exon start) → alt donor → A5SS
    #   - strand → same donor → alt acceptor → A3SS
    end_event = "A5SS" if strand == "+" else "A3SS"
    if end_event in requested:
        for (c, e, st), starts in by_end.items():
            uniq_starts = sorted(set(starts))
            if len(uniq_starts) < 2:
                continue
            # All pairwise events:
            for a, b in _pairs(uniq_starts):
                j_a = junc_id_by_key[(c, a, e, st)]
                j_b = junc_id_by_key[(c, b, e, st)]
                # event_id: shorter intron first (= longer upstream exon =
                # alternative form 1), then longer intron
                # for + strand: smaller start = longer upstream exon
                # We always sort ascending by start, so (a, b) with a < b
                # → on + strand: a is "long upstream form", b is "short upstream form"
                event_id = (
                    f"{gene_id};{end_event}:{c}:"
                    f"{a - 1}-{e + 1}:{b - 1}-{e + 1}:{st}"
                )
                # alt_region: bases ambiguous between the two forms — i.e.,
                # genomic positions intronic in one form and exonic in the
                # other. For the shared-acceptor branch with intron starts
                # a < b, those bases are [a, b - 1] (intronic in form 1
                # whose intron is [a, e]; exonic in form 2 whose upstream
                # exon ends at b - 1).
                events.append({
                    "event_id": event_id,
                    "event_type": end_event,
                    "gene_id": gene_id,
                    "alt_region": f"{c}:{a}-{b - 1}",
                    "strand": st,
                    "inclusion_junctions": [j_a],
                    "exclusion_junctions": [j_b],
                })

    # Junctions with same start, different ends:
    #   + strand → same donor, alt acceptor → A3SS
    #   - strand → same acceptor, alt donor → A5SS
    start_event = "A3SS" if strand == "+" else "A5SS"
    if start_event in requested:
        for (c, s, st), ends in by_start.items():
            uniq_ends = sorted(set(ends))
            if len(uniq_ends) < 2:
                continue
            for a, b in _pairs(uniq_ends):
                j_a = junc_id_by_key[(c, s, a, st)]
                j_b = junc_id_by_key[(c, s, b, st)]
                event_id = (
                    f"{gene_id};{start_event}:{c}:"
                    f"{s - 1}-{a + 1}:{s - 1}-{b + 1}:{st}"
                )
                # alt_region: bases ambiguous between forms. With shared
                # donor s and intron ends a < b, those bases are [a + 1, b]
                # (exonic in form 1 whose downstream exon starts at a + 1;
                # intronic in form 2 whose intron is [s, b]).
                events.append({
                    "event_id": event_id,
                    "event_type": start_event,
                    "gene_id": gene_id,
                    "alt_region": f"{c}:{a + 1}-{b}",
                    "strand": st,
                    "inclusion_junctions": [j_a],
                    "exclusion_junctions": [j_b],
                })

    return events


def _pairs(xs: list[int]) -> list[tuple[int, int]]:
    """Return all 2-combinations preserving sorted order (i < j)."""
    out: list[tuple[int, int]] = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            out.append((xs[i], xs[j]))
    return out


# ---------------------------------------------------------------------------
# RI
# ---------------------------------------------------------------------------


def _detect_ri(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    gene_junc_set: set[tuple[str, int, int, str]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    """Detect retained introns.

    A junction J = (intron_start, intron_end) is retained in transcript T
    if some exon E of T spans (E.start ≤ intron_start - 1 and
    E.end ≥ intron_end + 1). In other words: the intronic region of J
    is fully contained inside an exon E of another transcript.
    """
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    # Collect unique exon intervals in this gene
    unique_exons: set[tuple[int, int]] = set()
    for exs in tx_exons.values():
        unique_exons.update(exs)

    # For every junction (intron) in the gene, check exon containment
    for c, j_start, j_end, st in gene_junc_set:
        if c != chrom or st != strand:
            continue
        # We require an exon E in any transcript such that
        #   E.start <= j_start - 1 AND E.end >= j_end + 1
        # i.e. the exon strictly contains both flanking exonic bases.
        for e_start, e_end in unique_exons:
            if e_start <= j_start - 1 and e_end >= j_end + 1:
                event_id = (
                    f"{gene_id};RI:{chrom}:"
                    f"{e_start}:{j_start - 1}-{j_end + 1}:{e_end}:{strand}"
                )
                if event_id in seen:
                    continue
                seen.add(event_id)
                events.append({
                    "event_id": event_id,
                    "event_type": "RI",
                    "gene_id": gene_id,
                    "alt_region": f"{chrom}:{j_start}-{j_end}",
                    "strand": strand,
                    # inclusion form = retained intron (no junction crosses it)
                    "inclusion_junctions": [],
                    "exclusion_junctions": [
                        junc_id_by_key[(chrom, j_start, j_end, strand)]
                    ],
                })
                # one exon containment is enough per junction
                break

    return events


# ---------------------------------------------------------------------------
# MX
# ---------------------------------------------------------------------------


def _detect_mx(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    """Detect mutually exclusive exon pairs.

    Algorithm: for every transcript, walk middle exons and record each
    triple (U, M, D). MX is a pair of triples (U, M1, D) and (U, M2, D)
    sharing the same U and D but with M1 != M2 (non-overlapping), where
    no single transcript contains both M1 and M2.
    """
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    # Map (U, D) → set of {M tuples we see in some transcript}
    middles_by_flank: dict[
        tuple[tuple[int, int], tuple[int, int]], set[tuple[int, int]]
    ] = defaultdict(set)
    # transcripts that contain each unique exon
    txs_with_exon: dict[tuple[int, int], set[str]] = defaultdict(set)
    for tid, exs in tx_exons.items():
        for e in exs:
            txs_with_exon[e].add(tid)
        for i in range(1, len(exs) - 1):
            U = exs[i - 1]
            M = exs[i]
            D = exs[i + 1]
            middles_by_flank[(U, D)].add(M)

    for (U, D), ms in middles_by_flank.items():
        if len(ms) < 2:
            continue
        m_list = sorted(ms)
        for m1, m2 in _pairs(m_list):
            # m_list is sorted, so m1.start <= m2.start; with closed
            # intervals [start, end], overlap iff m1.end >= m2.start.
            if m1[1] >= m2[0]:
                continue
            # require: no transcript contains both m1 and m2
            both = txs_with_exon[m1] & txs_with_exon[m2]
            if both:
                continue
            u_end = U[1]
            d_start = D[0]
            event_id = (
                f"{gene_id};MX:{chrom}:"
                f"{u_end}-{m1[0]}:{m1[1]}-{d_start}:"
                f"{u_end}-{m2[0]}:{m2[1]}-{d_start}:{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            # junction IDs
            j_m1_in = junc_id_by_key.get((chrom, u_end + 1, m1[0] - 1, strand))
            j_m1_out = junc_id_by_key.get((chrom, m1[1] + 1, d_start - 1, strand))
            j_m2_in = junc_id_by_key.get((chrom, u_end + 1, m2[0] - 1, strand))
            j_m2_out = junc_id_by_key.get((chrom, m2[1] + 1, d_start - 1, strand))
            if not all([j_m1_in, j_m1_out, j_m2_in, j_m2_out]):
                # any missing means our triple isn't fully supported by
                # actual catalog junctions — drop.
                continue
            events.append({
                "event_id": event_id,
                "event_type": "MX",
                "gene_id": gene_id,
                "alt_region": f"{chrom}:{m1[0]}-{m2[1]}",
                "strand": strand,
                "inclusion_junctions": [j_m1_in, j_m1_out],
                "exclusion_junctions": [j_m2_in, j_m2_out],
            })

    return events


# ---------------------------------------------------------------------------
# AF / AL
# ---------------------------------------------------------------------------


def _detect_af(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    """Alternative first exon: different first exons sharing a second exon."""
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    # For each transcript with >= 2 exons:
    #   on +: first = exon[0], second = exon[1]
    #   on -: first = exon[-1], second = exon[-2]
    # group by second exon → if multiple distinct firsts → AF event(s)
    by_second: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    for tid, exs in tx_exons.items():
        if len(exs) < 2:
            continue
        if strand == "-":
            first, second = exs[-1], exs[-2]
        else:
            first, second = exs[0], exs[1]
        by_second[second].add(first)

    for second, firsts in by_second.items():
        if len(firsts) < 2:
            continue
        firsts_sorted = sorted(firsts)
        for f1, f2 in _pairs(firsts_sorted):
            # junction from each alt first to the common second
            if strand == "-":
                # intron after first exon (in transcription direction)
                # which is BEFORE first exon in genomic coords
                # second_genomic_end + 1 to first_genomic_start - 1
                j1_intron = (chrom, second[1] + 1, f1[0] - 1, strand)
                j2_intron = (chrom, second[1] + 1, f2[0] - 1, strand)
            else:
                # intron from first.end + 1 to second.start - 1
                j1_intron = (chrom, f1[1] + 1, second[0] - 1, strand)
                j2_intron = (chrom, f2[1] + 1, second[0] - 1, strand)
            j1 = junc_id_by_key.get(j1_intron)
            j2 = junc_id_by_key.get(j2_intron)
            if j1 is None or j2 is None:
                continue
            event_id = (
                f"{gene_id};AF:{chrom}:"
                f"{f1[0]}:{f1[1]}-{second[0] if strand != '-' else second[1]}:"
                f"{f2[0]}:{f2[1]}-{second[0] if strand != '-' else second[1]}:"
                f"{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            events.append({
                "event_id": event_id,
                "event_type": "AF",
                "gene_id": gene_id,
                "alt_region": f"{chrom}:{min(f1[0], f2[0])}-{max(f1[1], f2[1])}",
                "strand": strand,
                "inclusion_junctions": [j1],
                "exclusion_junctions": [j2],
            })

    return events


def _detect_al(
    gene_id: str,
    chrom: str,
    strand: str,
    tx_exons: dict[str, list[tuple[int, int]]],
    junc_id_by_key: dict[tuple[str, int, int, str], str],
) -> list[dict[str, object]]:
    """Alternative last exon: different last exons sharing a penultimate."""
    events: list[dict[str, object]] = []
    seen: set[str] = set()

    by_penultimate: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    for tid, exs in tx_exons.items():
        if len(exs) < 2:
            continue
        if strand == "-":
            last, penult = exs[0], exs[1]
        else:
            last, penult = exs[-1], exs[-2]
        by_penultimate[penult].add(last)

    for penult, lasts in by_penultimate.items():
        if len(lasts) < 2:
            continue
        lasts_sorted = sorted(lasts)
        for l1, l2 in _pairs(lasts_sorted):
            if strand == "-":
                j1_intron = (chrom, l1[1] + 1, penult[0] - 1, strand)
                j2_intron = (chrom, l2[1] + 1, penult[0] - 1, strand)
            else:
                j1_intron = (chrom, penult[1] + 1, l1[0] - 1, strand)
                j2_intron = (chrom, penult[1] + 1, l2[0] - 1, strand)
            j1 = junc_id_by_key.get(j1_intron)
            j2 = junc_id_by_key.get(j2_intron)
            if j1 is None or j2 is None:
                continue
            event_id = (
                f"{gene_id};AL:{chrom}:"
                f"{penult[1] if strand != '-' else penult[0]}-{l1[0]}:{l1[1]}:"
                f"{penult[1] if strand != '-' else penult[0]}-{l2[0]}:{l2[1]}:"
                f"{strand}"
            )
            if event_id in seen:
                continue
            seen.add(event_id)
            events.append({
                "event_id": event_id,
                "event_type": "AL",
                "gene_id": gene_id,
                "alt_region": f"{chrom}:{min(l1[0], l2[0])}-{max(l1[1], l2[1])}",
                "strand": strand,
                "inclusion_junctions": [j1],
                "exclusion_junctions": [j2],
            })

    return events
