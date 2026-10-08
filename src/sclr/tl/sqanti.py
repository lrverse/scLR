"""SQANTI3 structural categories for every transcript of a catalog.

Port of ``classification_classifiers.py`` / ``classification_utils.py``
from ``github.com/ConesaLab/SQANTI3`` (Tardaguila et al. 2018): FSM /
ISM / NIC / NNC / Genic / GenicIntron / Antisense / Intergenic / Fusion
with SQANTI3's subcategories, plus the RT-switching and intra-priming
artifact scans when a genome FASTA is given.
"""

from __future__ import annotations

import bisect
import itertools
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd

from sclr._fasta import require_contigs, reverse_complement

SqantiCategory = Literal[
    "FSM", "ISM", "NIC", "NNC",
    "Genic", "GenicIntron", "Antisense", "Intergenic", "Fusion",
]
SQANTI_CATEGORIES: tuple[SqantiCategory, ...] = get_args(SqantiCategory)


def classify_sqanti(
    catalog,
    reference,
    *,
    tss_tolerance: int = 50,
    polya_tolerance: int = 50,
    fasta: str | Path | None = None,
    write: bool = True,
) -> pd.DataFrame:
    """Assign a SQANTI3 structural category to every query transcript.

    Parameters
    ----------
    catalog
        Query :class:`~lrdata.TranscriptCatalog`.
    reference
        Reference :class:`~lrdata.TranscriptCatalog` (GENCODE / Ensembl).
    tss_tolerance, polya_tolerance
        Slack in bp for the FSM termini subcategories (SQANTI3: 50).
    fasta
        Indexed genome FASTA. Enables the ``RTS_stage`` (direct repeat
        across a junction) and ``intra_priming_flag`` (A-rich 20 nt
        downstream of the 3' end) scans.
    write
        Attach the result columns to ``catalog.transcripts``.

    Returns
    -------
    DataFrame indexed by ``tx_id``: ``sqanti_category`` (Categorical),
    ``sqanti_subcategory``, ``reference_tx_id`` (best-matching reference
    transcript; the parent gene set for Fusion), ``RTS_stage`` and
    ``intra_priming_flag`` (nullable boolean, ``<NA>`` without ``fasta``
    or, for ``RTS_stage``, on mono-exon transcripts) and
    ``all_canonical_junctions`` (from ``catalog.junctions["canonical"]``).
    """
    ref_idx = _build_reference_index(reference)
    query_idx = _build_query_index(catalog)
    tx_ids = list(query_idx)

    rows = [
        _classify_one_tx(
            tx_info=query_idx[tx_id],
            ref_idx=ref_idx,
            tss_tolerance=tss_tolerance,
            polya_tolerance=polya_tolerance,
        )
        for tx_id in tx_ids
    ]
    df = pd.DataFrame(
        rows,
        index=pd.Index(tx_ids, name="tx_id"),
        columns=["sqanti_category", "sqanti_subcategory", "reference_tx_id"],
    )
    df["sqanti_category"] = pd.Categorical(
        df["sqanti_category"], categories=list(SQANTI_CATEGORIES)
    )

    if fasta is None:
        rts = [pd.NA] * len(tx_ids)
        priming = [pd.NA] * len(tx_ids)
    else:
        from sclr.bam import require_pysam

        with require_pysam().FastaFile(str(fasta)) as fa:
            require_contigs(
                fa, {info["chrom"] for info in query_idx.values()}, fasta
            )
            rts = [_detect_rts(fa, info=query_idx[t]) for t in tx_ids]
            priming = [_detect_intra_priming(fa, info=query_idx[t]) for t in tx_ids]
    df["RTS_stage"] = pd.array(rts, dtype="boolean")
    df["intra_priming_flag"] = pd.array(priming, dtype="boolean")

    junctions = catalog.junctions
    canonical = set(junctions.index[junctions["canonical"].to_numpy(dtype=bool)].astype(str))
    df["all_canonical_junctions"] = [
        canonical.issuperset(query_idx[t]["junction_ids"]) for t in tx_ids
    ]

    if write:
        catalog.annotate_transcripts(df)
    return df


# ---------------------------------------------------------------------------
# Catalog indexing
# ---------------------------------------------------------------------------


def _interval_groups(df: pd.DataFrame | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Group intervals into ``tx_id -> (starts, ends)`` sorted by start.

    Transcripts come in order of first occurrence, which breaks ties between
    equally good reference hits.
    """
    if df is None or df.empty:
        return {}
    codes, tx_ids = pd.factorize(df["tx_id"].astype(str), sort=False)
    starts = df["start"].to_numpy(dtype=np.int64)
    ends = df["end"].to_numpy(dtype=np.int64)
    order = np.lexsort((starts, codes))
    codes, starts, ends = codes[order], starts[order], ends[order]
    edges = np.concatenate(
        ([0], np.flatnonzero(codes[:-1] != codes[1:]) + 1, [len(codes)])
    ).tolist()
    return {
        str(tx_ids[codes[a]]): (starts[a:b], ends[a:b])
        for a, b in itertools.pairwise(edges)
    }


def _intron_chain(starts: np.ndarray, ends: np.ndarray) -> tuple[tuple[int, int], ...]:
    """``((donor, acceptor), ...)`` as 1-based inclusive intron bounds; ``()`` if mono-exon."""
    if len(starts) <= 1:
        return ()
    return tuple(zip((ends[:-1] + 1).tolist(), (starts[1:] - 1).tolist(), strict=False))


def _build_reference_index(reference) -> dict:
    """Build the lookup tables over the reference.

    Intron chains, per-gene junction sets, per-chromosome splice-site
    universes (SQANTI3 tests NIC vs NNC at the chromosome level), sorted
    introns, gene spans and exon unions.
    """
    tx_tab = reference.transcripts
    gene_of_tx = {str(k): str(v) for k, v in tx_tab["gene_id"].items()}
    chrom_of_tx = {str(k): str(v) for k, v in tx_tab["chrom"].items()}
    strand_of_tx = {str(k): str(v) for k, v in tx_tab["strand"].items()}

    ref_chains: dict[tuple, list[str]] = defaultdict(list)
    tx_by_gene: dict[str, list[str]] = defaultdict(list)
    tx_info: dict[str, dict] = {}
    gene_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for tx_id, (starts, ends) in _interval_groups(reference.exons).items():
        gene_id = gene_of_tx[tx_id]
        chrom, strand = chrom_of_tx[tx_id], strand_of_tx[tx_id]
        chain = _intron_chain(starts, ends)
        ref_chains[(chrom, strand, chain)].append(tx_id)
        tx_by_gene[gene_id].append(tx_id)
        tx_info[tx_id] = {
            "strand": strand,
            "chrom": chrom,
            "gene_id": gene_id,
            "tx_start": int(starts[0]),
            "tx_end": int(ends[-1]),
            "chain": chain,
        }
        gene_exons[gene_id].extend(zip(starts.tolist(), ends.tolist(), strict=False))

    # Chains indexed by each junction they contain: an ISM query can only
    # be a sub-chain of a reference chain carrying its first junction.
    subchain_index: dict[tuple, list[tuple]] = defaultdict(list)
    for key, tx_ids in ref_chains.items():
        chrom, strand, chain = key
        for junction in set(chain):
            subchain_index[(chrom, strand, junction)].append((key, tx_ids))

    gene_junctions: dict[str, set[tuple[int, int]]] = defaultdict(set)
    chr_donors: dict[tuple[str, str], set[int]] = defaultdict(set)
    chr_acceptors: dict[tuple[str, str], set[int]] = defaultdict(set)
    chr_introns: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
    for info in tx_info.values():
        key_cs = (info["chrom"], info["strand"])
        for d, a in info["chain"]:
            gene_junctions[info["gene_id"]].add((d, a))
            chr_donors[key_cs].add(d)
            chr_acceptors[key_cs].add(a)
            chr_introns[key_cs].add((d, a))
    chr_introns_sorted = {k: sorted(v) for k, v in chr_introns.items()}
    # Running max acceptor over donor-sorted introns: containment is one bisect.
    chr_intron_reach = {
        k: np.maximum.accumulate([a for _, a in ivs]).tolist()
        for k, ivs in chr_introns_sorted.items()
    }

    genes = reference.genes
    gene_spans: dict[str, list[tuple]] = defaultdict(list)
    for gid, chrom, strand, start, end in zip(
        genes.index.astype(str),
        genes["chrom"].astype(str),
        genes["strand"].astype(str),
        genes["start"].to_numpy(dtype=np.int64).tolist(),
        genes["end"].to_numpy(dtype=np.int64).tolist(), strict=False,
    ):
        gene_spans[chrom].append((chrom, strand, start, end, gid))
    gene_index = {}
    for chrom, spans in gene_spans.items():
        spans.sort(key=lambda t: t[2])
        gene_index[chrom] = (
            [s[2] for s in spans],
            np.maximum.accumulate([s[3] for s in spans]).tolist(),
            spans,
        )

    return {
        "ref_chains": dict(ref_chains),
        "subchain_index": dict(subchain_index),
        "tx_by_gene": dict(tx_by_gene),
        "gene_junctions": dict(gene_junctions),
        "chr_donors": dict(chr_donors),
        "chr_acceptors": dict(chr_acceptors),
        "chr_introns_sorted": chr_introns_sorted,
        "chr_intron_reach": chr_intron_reach,
        "gene_index": gene_index,
        "gene_exons": {gid: _merge_intervals(ivs) for gid, ivs in gene_exons.items()},
        "tx_info": tx_info,
    }


def _build_query_index(catalog) -> dict[str, dict]:
    """Per-transcript chain, span, exon intervals and junction ids of the query."""
    exon_groups = _interval_groups(catalog.exons)
    tx_tab = catalog.transcripts
    chroms = tx_tab["chrom"].astype(str).to_numpy()
    strands = tx_tab["strand"].astype(str).to_numpy()
    out: dict[str, dict] = {}
    for tx_id, chrom, strand in zip(tx_tab.index.astype(str), chroms, strands, strict=False):
        starts, ends = exon_groups[tx_id]
        chain = _intron_chain(starts, ends)
        out[tx_id] = {
            "chrom": chrom,
            "strand": strand,
            "tx_start": int(starts[0]),
            "tx_end": int(ends[-1]),
            "chain": chain,
            "junction_ids": [f"{chrom}:{d}-{a}:{strand}" for d, a in chain],
            "exon_intervals": list(zip(starts.tolist(), ends.tolist(), strict=False)),
        }
    return out


def _merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ivs = sorted(ivs)
    out = [ivs[0]]
    for s, e in ivs[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# ---------------------------------------------------------------------------
# Per-transcript classification
# ---------------------------------------------------------------------------


def _classify_one_tx(
    *,
    tx_info: dict,
    ref_idx: dict,
    tss_tolerance: int,
    polya_tolerance: int,
) -> tuple[str, str, str]:
    """Classify one transcript as ``(category, subcategory, reference_tx_id)``.

    This is the SQANTI3 cascade ``transcriptsKnownSpliceSites`` ->
    ``novelIsoformsKnownGenes`` -> ``associationOverlapping``.
    """
    chrom = tx_info["chrom"]
    strand = tx_info["strand"]
    chain = tx_info["chain"]

    overlaps = _overlapping_ref_genes(
        chrom=chrom, start=tx_info["tx_start"], end=tx_info["tx_end"],
        gene_index=ref_idx["gene_index"],
    )
    same_strand_genes = [g for g in overlaps if g[1] == strand]
    opp_strand_genes = [g for g in overlaps if g[1] != strand]

    if chain:
        ref_tx_ids = ref_idx["ref_chains"].get((chrom, strand, chain))
        if ref_tx_ids is not None:
            ref_tx_id, subcat = _fsm_subcategory(
                query=tx_info,
                ref_tx_ids=ref_tx_ids,
                ref_tx_info=ref_idx["tx_info"],
                tss_tolerance=tss_tolerance,
                polya_tolerance=polya_tolerance,
            )
            return "FSM", subcat, ref_tx_id

        candidates = ref_idx["subchain_index"].get((chrom, strand, chain[0]))
        if candidates:
            ism_match = _find_ism_match(
                query_chain=chain, strand=strand, query_info=tx_info,
                candidates=candidates, ref_tx_info=ref_idx["tx_info"],
            )
            if ism_match is not None:
                return "ISM", ism_match[1], ism_match[0]

        if same_strand_genes:
            return _categorize_novel_isoform(
                tx_info=tx_info,
                same_strand_genes=same_strand_genes, ref_idx=ref_idx,
            )
        return _categorize_no_chain_overlap(
            tx_info=tx_info,
            same_strand_genes=same_strand_genes,
            opp_strand_genes=opp_strand_genes, ref_idx=ref_idx,
        )

    # Mono-exon: single-exon references, then exon containment in a
    # multi-exon reference, then a whole retained reference intron.
    query_span = (tx_info["tx_start"], tx_info["tx_end"])
    mono_match = _find_monoexonic_fsm(
        query_span=query_span,
        mono_ref_tx_ids=ref_idx["ref_chains"].get((chrom, strand, ())),
        ref_tx_info=ref_idx["tx_info"],
    )
    if mono_match is not None:
        return "FSM", "mono-exon", mono_match

    ism_mono = _find_monoexonic_ism(
        query_span=query_span,
        same_strand_genes=same_strand_genes, ref_idx=ref_idx,
    )
    if ism_mono is not None:
        return "ISM", "mono-exon", ism_mono

    nic_ir = _find_monoexonic_nic_by_intron_retention(
        query_span=query_span,
        same_strand_genes=same_strand_genes, ref_idx=ref_idx,
    )
    if nic_ir is not None:
        return "NIC", "mono-exon_by_intron_retention", nic_ir

    return _categorize_no_chain_overlap(
        tx_info=tx_info,
        same_strand_genes=same_strand_genes,
        opp_strand_genes=opp_strand_genes, ref_idx=ref_idx,
    )


# ---------------------------------------------------------------------------
# FSM / ISM helpers
# ---------------------------------------------------------------------------


def _fsm_subcategory(
    *,
    query: dict,
    ref_tx_ids: list[str],
    ref_tx_info: dict,
    tss_tolerance: int,
    polya_tolerance: int,
) -> tuple[str, str]:
    """Pick the closest reference transcript and its ``categorize_full_matches`` subcategory.

    Closeness is the summed termini distance; the subcategory follows SQANTI3.
    """
    best_tx = ""
    best_subcat = "alternative_3end5end"
    best_distance = None
    strand = query["strand"]
    q_start, q_end = query["tx_start"], query["tx_end"]
    for r_id in ref_tx_ids:
        r = ref_tx_info[r_id]
        diff_start = abs(q_start - r["tx_start"])
        diff_end = abs(q_end - r["tx_end"])
        diff_tss, diff_tts = (
            (diff_start, diff_end) if strand == "+" else (diff_end, diff_start)
        )
        if diff_tss <= tss_tolerance:
            subcat = (
                "reference_match" if diff_tts <= polya_tolerance
                else "alternative_3end"
            )
        else:
            subcat = (
                "alternative_5end" if diff_tts <= polya_tolerance
                else "alternative_3end5end"
            )
        d = diff_tss + diff_tts
        if best_distance is None or d < best_distance:
            best_distance = d
            best_tx = r_id
            best_subcat = subcat
    return best_tx, best_subcat


def _find_ism_match(
    *,
    query_chain: tuple,
    strand: str,
    query_info: dict,
    candidates: Iterable[tuple[tuple, list[str]]],
    ref_tx_info: dict,
) -> tuple[str, str] | None:
    """Find the first reference containing the query chain and span, labelled per SQANTI3.

    The chain must contain the query chain contiguously and the span the
    query; the label follows ``categorize_incomplete_matches``.
    ``candidates`` are the ``(chrom, strand, chain) -> tx_ids`` entries of
    the query's own chromosome and strand.
    """
    q_start, q_end = query_info["tx_start"], query_info["tx_end"]
    n = len(query_chain)
    for (_, _, rchain), tx_ids in candidates:
        if len(rchain) <= n:
            continue
        for offset in range(len(rchain) - n + 1):
            if rchain[offset : offset + n] != query_chain:
                continue
            ref_tx_id = tx_ids[0]
            r = ref_tx_info[ref_tx_id]
            if q_start < r["tx_start"] or q_end > r["tx_end"]:
                continue
            if _query_has_intron_retention(
                query_exons=query_info["exon_intervals"],
                ref_exons=_ref_exons_from_chain(
                    rchain, (r["tx_start"], r["tx_end"])
                ),
            ):
                return ref_tx_id, "intron_retention"
            if offset == 0:
                return ref_tx_id, (
                    "5prime_fragment" if strand == "+" else "3prime_fragment"
                )
            if offset + n == len(rchain):
                return ref_tx_id, (
                    "3prime_fragment" if strand == "+" else "5prime_fragment"
                )
            return ref_tx_id, "internal_fragment"
    return None


def _query_has_intron_retention(
    *,
    query_exons: list[tuple[int, int]],
    ref_exons: list[tuple[int, int]],
) -> bool:
    """Test whether any query exon overlaps two or more reference exons."""
    for qs, qe in query_exons:
        covered = 0
        for rs, re_ in ref_exons:
            if not (qe < rs or qs > re_):
                covered += 1
                if covered > 1:
                    return True
    return False


def _ref_exons_from_chain(
    chain: tuple[tuple[int, int], ...],
    span: tuple[int, int],
) -> list[tuple[int, int]]:
    """Exon intervals of a transcript from its intron chain and span."""
    s, e = span
    out: list[tuple[int, int]] = []
    prev_end = s
    for donor, acceptor in chain:
        out.append((prev_end, donor - 1))
        prev_end = acceptor + 1
    out.append((prev_end, e))
    return out


def _find_monoexonic_fsm(
    *,
    query_span: tuple[int, int],
    mono_ref_tx_ids: list[str] | None,
    ref_tx_info: dict,
) -> str | None:
    """Closest overlapping single-exon reference on the same strand."""
    if not mono_ref_tx_ids:
        return None
    q_start, q_end = query_span
    best = None
    best_dist = None
    for ref_tx_id in mono_ref_tx_ids:
        r = ref_tx_info[ref_tx_id]
        if r["tx_end"] < q_start or r["tx_start"] > q_end:
            continue
        d = abs(q_start - r["tx_start"]) + abs(q_end - r["tx_end"])
        if best_dist is None or d < best_dist:
            best_dist = d
            best = ref_tx_id
    return best


def _find_monoexonic_ism(
    *,
    query_span: tuple[int, int],
    same_strand_genes: list[tuple],
    ref_idx: dict,
) -> str | None:
    """Multi-exon same-strand reference with one exon containing the query."""
    q_start, q_end = query_span
    tx_info = ref_idx["tx_info"]
    for g in same_strand_genes:
        for r_id in ref_idx["tx_by_gene"].get(g[4], ()):
            r = tx_info[r_id]
            if not r["chain"]:
                continue
            for rs, re_ in _ref_exons_from_chain(
                r["chain"], (r["tx_start"], r["tx_end"])
            ):
                if rs <= q_start and q_end <= re_:
                    return r_id
    return None


def _find_monoexonic_nic_by_intron_retention(
    *,
    query_span: tuple[int, int],
    same_strand_genes: list[tuple],
    ref_idx: dict,
) -> str | None:
    """Same-strand reference with a whole intron inside the query span."""
    q_start, q_end = query_span
    tx_info = ref_idx["tx_info"]
    for g in same_strand_genes:
        for r_id in ref_idx["tx_by_gene"].get(g[4], ()):
            for d, a in tx_info[r_id]["chain"]:
                if q_start < d and a < q_end:
                    return r_id
    return None


# ---------------------------------------------------------------------------
# NIC / NNC / Fusion (multi-exon, no chain match)
# ---------------------------------------------------------------------------


def _categorize_novel_isoform(
    *,
    tx_info: dict,
    same_strand_genes: list[tuple],
    ref_idx: dict,
) -> tuple[str, str, str]:
    """Categorize a novel isoform as NIC / NNC / Fusion per SQANTI3 ``novelIsoformsKnownGenes``.

    The intron-retention subcategory is overlaid afterwards.
    """
    chain = tx_info["chain"]
    cs = (tx_info["chrom"], tx_info["strand"])
    gene_junctions = ref_idx["gene_junctions"]

    chr_donors = ref_idx["chr_donors"].get(cs, frozenset())
    chr_acceptors = ref_idx["chr_acceptors"].get(cs, frozenset())
    all_known = all(d in chr_donors and a in chr_acceptors for d, a in chain)

    hit_gene_sets = [
        [
            g[4] for g in same_strand_genes
            if junction in gene_junctions.get(g[4], frozenset())
        ]
        for junction in chain
    ]
    distinct_gene_hits = {gid for hits in hit_gene_sets for gid in hits}
    if (
        len(distinct_gene_hits) >= 2
        and all(len(hits) == 1 for hits in hit_gene_sets)
    ):
        return "Fusion", "multi-exon", ",".join(sorted(distinct_gene_hits))

    if all_known:
        category = "NIC"
        ckj = any(
            gene_junctions.get(g[4], frozenset()).issuperset(chain)
            for g in same_strand_genes
        )
        subcat = (
            "combination_of_known_junctions"
            if ckj else "combination_of_known_splicesites"
        )
    else:
        category = "NNC"
        subcat = "at_least_one_novel_splicesite"

    if _has_intron_retention(
        query_exons=tx_info["exon_intervals"],
        chr_introns=ref_idx["chr_introns_sorted"].get(cs, []),
    ):
        subcat = "intron_retention"

    return category, subcat, ""


def _has_intron_retention(
    *,
    query_exons: list[tuple[int, int]],
    chr_introns: list[tuple[int, int]],
) -> bool:
    """Test whether a query exon strictly contains a known intron.

    Containment is ``e.start <= d < a < e.end``; *chr_introns* must be sorted.
    """
    n = len(chr_introns)
    for qs, qe in query_exons:
        i = bisect.bisect_left(chr_introns, (qs,))
        while i < n:
            d, a = chr_introns[i]
            if d >= qe:
                break
            if a < qe:
                return True
            i += 1
    return False


# ---------------------------------------------------------------------------
# Genic / GenicIntron / Antisense / Intergenic
# ---------------------------------------------------------------------------


def _categorize_no_chain_overlap(
    *,
    tx_info: dict,
    same_strand_genes: list[tuple],
    opp_strand_genes: list[tuple],
    ref_idx: dict,
) -> tuple[str, str, str]:
    """Categorize a transcript with no chain match per SQANTI3 ``associationOverlapping``.

    Same-strand exon overlap -> Genic; same-strand intron containment ->
    GenicIntron; other same-strand overlap -> Genic; opposite strand ->
    Antisense; else Intergenic.
    """
    chrom = tx_info["chrom"]
    span = (tx_info["tx_start"], tx_info["tx_end"])
    subcat = "mono-exon" if not tx_info["chain"] else "multi-exon"

    if same_strand_genes:
        gene_exons = ref_idx["gene_exons"]
        for g in same_strand_genes:
            if _overlaps_any_exon(
                tx_info["exon_intervals"], gene_exons.get(g[4], ())
            ):
                return "Genic", subcat, ""
        if _inside_some_intron(ref_idx, (chrom, tx_info["strand"]), span):
            return "GenicIntron", subcat, ""
        return "Genic", subcat, ""

    if opp_strand_genes:
        return "Antisense", subcat, ""

    # A reference intron can cover the query even when no gene span does.
    for s in ("+", "-"):
        if _inside_some_intron(ref_idx, (chrom, s), span):
            return "GenicIntron", subcat, ""

    return "Intergenic", subcat, ""


def _inside_some_intron(
    ref_idx: dict, cs: tuple[str, str], span: tuple[int, int],
) -> bool:
    """Test whether ``span`` lies inside a reference intron of ``cs``."""
    introns = ref_idx["chr_introns_sorted"].get(cs)
    if not introns:
        return False
    start, end = span
    i = bisect.bisect_left(introns, (start + 1,))
    return i > 0 and ref_idx["chr_intron_reach"][cs][i - 1] >= end


def _overlaps_any_exon(
    query_exons: list[tuple[int, int]],
    ref_exons,
) -> bool:
    for qs, qe in query_exons:
        for rs, re_ in ref_exons:
            if not (qe < rs or qs > re_):
                return True
    return False


def _overlapping_ref_genes(
    *, chrom: str, start: int, end: int, gene_index: dict,
) -> list[tuple]:
    """Return the reference gene spans on *chrom* overlapping ``[start, end]``.

    Spans come back in ascending gene-start order.
    """
    entry = gene_index.get(chrom)
    if entry is None:
        return []
    starts, reach, spans = entry
    out = []
    i = bisect.bisect_right(starts, end) - 1
    while i >= 0 and reach[i] >= start:
        if spans[i][3] >= start:
            out.append(spans[i])
        i -= 1
    out.reverse()
    return out


# ---------------------------------------------------------------------------
# FASTA-based artifact detection
# ---------------------------------------------------------------------------

#: SQANTI3 ``checkSJforRTS`` run with ``-a``: a direct repeat of
#: ``_RTS_MIN_MATCH`` bp (one mismatch beyond the seed allowed) within
#: ``_PATSEQLEN``-bp windows widened by ``_RTS_WIGGLE`` on each side.
_RTS_MIN_MATCH: int = 8
_RTS_WIGGLE: int = 1
_PATSEQLEN: int = 10
#: SQANTI3 intra-priming: ``_PRIMING_A_RUN`` A's (60 %) in the
#: ``_PRIMING_WINDOW`` bp downstream of the 3' end.
_PRIMING_WINDOW: int = 20
_PRIMING_A_RUN: int = 12


def _check_repeat_pat(seq_exon: str, seq_intron: str) -> bool:
    """Search for a direct repeat of ``_RTS_MIN_MATCH`` bp between the two windows.

    Seed-and-extend with at most one mismatch beyond the seed (SQANTI3
    ``checkForRepeatPat``).
    """
    min_match = _RTS_MIN_MATCH
    seedsize = min_match // 2
    n = len(seq_exon)
    if n < seedsize + 1:
        return False

    for i in range(n - seedsize + 1):
        seed = seq_exon[i:i + seedsize]
        offset = 0
        while True:
            j = seq_intron.find(seed, offset)
            if j == -1:
                break
            offset = j + 1

            k = seedsize
            while (
                i + k < n
                and j + k < len(seq_intron)
                and seq_exon[i + k] == seq_intron[j + k]
            ):
                k += 1

            m = min_match - k
            if m == 0:
                return True

            if (i + k + m <= n) and (j + k + m <= len(seq_intron)) and _seq_match(
                seq_exon[i + k:i + k + m],
                seq_intron[j + k:j + k + m],
            ):
                return True

            if (i - m >= 0) and (j - m >= 0) and _seq_match(
                seq_exon[i - m:i],
                seq_intron[j - m:j],
            ):
                return True

    return False


def _seq_match(seq_a: str, seq_b: str) -> bool:
    """Equal-length strings with at most one mismatch."""
    if len(seq_a) != len(seq_b):
        return False
    return sum(1 for a, b in zip(seq_a, seq_b, strict=False) if a != b) <= 1


def _detect_rts(fa, *, info: dict) -> bool | None:
    """Detect reverse-transcription switching (SQANTI3 ``checkSJforRTS`` with ``-a``).

    RTS is a direct repeat between the 3' end of the upstream exon and the
    3' end of the intron at any junction. ``None`` for mono-exon.
    """
    chain = info["chain"]
    if not chain:
        return None
    chrom = info["chrom"]
    strand = info["strand"]
    wiggle = _RTS_WIGGLE
    cnt = 2 * wiggle + _PATSEQLEN

    for donor, acceptor in chain:
        if strand == "+":
            exon_start_0b = donor - cnt + wiggle - 1
            seq_exon = fa.fetch(chrom, max(0, exon_start_0b), exon_start_0b + cnt)
            intron_start_0b = acceptor - cnt + wiggle
            seq_intron = fa.fetch(
                chrom, max(0, intron_start_0b), intron_start_0b + cnt,
            )
        else:
            intron_start_0b = donor - wiggle - 1
            seq_intron = reverse_complement(fa.fetch(
                chrom, max(0, intron_start_0b), intron_start_0b + cnt,
            ))
            exon_start_0b = acceptor - wiggle
            seq_exon = reverse_complement(fa.fetch(
                chrom, max(0, exon_start_0b), exon_start_0b + cnt,
            ))

        seq_exon = seq_exon.upper()
        seq_intron = seq_intron.upper()
        if seq_exon and seq_intron and _check_repeat_pat(seq_exon, seq_intron):
            return True

    return False


def _detect_intra_priming(fa, *, info: dict) -> bool:
    """Detect intra-priming: at least ``_PRIMING_A_RUN`` A's downstream of the 3' end.

    The window is ``_PRIMING_WINDOW`` bp (SQANTI3's 60 % threshold).
    """
    window, a_run = _PRIMING_WINDOW, _PRIMING_A_RUN
    chrom = info["chrom"]
    if info["strand"] == "+":
        seq = fa.fetch(chrom, info["tx_end"], info["tx_end"] + window)
    else:
        seq = reverse_complement(fa.fetch(
            chrom, max(0, info["tx_start"] - window - 1), info["tx_start"] - 1,
        ))
    return seq.upper().count("A") >= a_run
