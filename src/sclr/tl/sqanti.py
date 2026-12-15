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

from sclr._fasta import open_fasta, require_contigs, reverse_complement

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
        across a junction), ``intra_priming_flag`` (A-rich 20 nt
        downstream of the 3' end), and ``all_canonical_junctions``
        (``GT-AG`` / ``GC-AG`` / ``AT-AC`` intron dinucleotide) scans.
    write
        Attach the result columns to ``catalog.transcripts``.

    Returns
    -------
    DataFrame indexed by ``tx_id``: ``sqanti_category`` (Categorical),
    ``sqanti_subcategory``, ``reference_tx_id`` (best-matching reference
    transcript; the parent gene set for Fusion), and nullable booleans
    ``RTS_stage``, ``intra_priming_flag``, and ``all_canonical_junctions``
    (all ``<NA>`` without ``fasta``; ``RTS_stage`` is ``<NA>`` on mono-exon
    transcripts).
    """
    if tss_tolerance < 0 or polya_tolerance < 0:
        msg = (
            f"tss_tolerance ({tss_tolerance}) and polya_tolerance "
            f"({polya_tolerance}) must be >= 0."
        )
        raise ValueError(msg)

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
        all_canonical = [pd.NA] * len(tx_ids)
    else:
        rts, priming, all_canonical = _scan_fasta_artifacts(fasta, tx_ids, query_idx)
    df["RTS_stage"] = pd.array(rts, dtype="boolean")
    df["intra_priming_flag"] = pd.array(priming, dtype="boolean")
    df["all_canonical_junctions"] = pd.array(all_canonical, dtype="boolean")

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
    codes, raw_tx_ids = pd.factorize(df["tx_id"], sort=False)
    valid = codes >= 0
    if not np.all(valid):
        codes = codes[valid]
        starts = df["start"].to_numpy(dtype=np.int64)[valid]
        ends = df["end"].to_numpy(dtype=np.int64)[valid]
    else:
        starts = df["start"].to_numpy(dtype=np.int64)
        ends = df["end"].to_numpy(dtype=np.int64)
    if len(codes) == 0:
        return {}
    tx_ids = [str(t) for t in raw_tx_ids]
    order = np.lexsort((starts, codes))
    codes, starts, ends = codes[order], starts[order], ends[order]
    edges = np.concatenate(
        ([0], np.flatnonzero(codes[:-1] != codes[1:]) + 1, [len(codes)])
    ).tolist()
    return {
        tx_ids[codes[a]]: (starts[a:b], ends[a:b])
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
    introns, mono-exon interval index, gene spans and exon unions.
    """
    tx_tab = reference.transcripts
    raw_gids = tx_tab["gene_id"]
    clean_gids = np.where(raw_gids.isna(), "", raw_gids.astype(str).str.strip())
    tx_meta: dict[str, tuple[str, str, str]] = {
        str(tid): (str(gid), str(chrom), str(strand))
        for tid, gid, chrom, strand in zip(
            tx_tab.index,
            clean_gids,
            tx_tab["chrom"].astype(str),
            tx_tab["strand"].astype(str),
            strict=False,
        )
    }

    ref_chains: dict[tuple, list[str]] = defaultdict(list)
    tx_by_gene: dict[str, list[str]] = defaultdict(list)
    tx_info: dict[str, dict] = {}
    gene_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for tx_id, (starts, ends) in _interval_groups(reference.exons).items():
        meta = tx_meta.get(tx_id)
        if meta is None:
            continue
        gene_id, chrom, strand = meta
        chain = _intron_chain(starts, ends)
        ref_chains[(chrom, strand, chain)].append(tx_id)
        if gene_id:
            tx_by_gene[gene_id].append(tx_id)
            gene_exons[gene_id].extend(zip(starts.tolist(), ends.tolist(), strict=False))
        tx_info[tx_id] = {
            "strand": strand,
            "chrom": chrom,
            "gene_id": gene_id,
            "tx_start": int(starts[0]),
            "tx_end": int(ends[-1]),
            "chain": chain,
        }

    # Chains indexed by each junction they contain: an ISM query can only
    # be a sub-chain of a reference chain carrying its first junction.
    subchain_index: dict[tuple, list[tuple]] = defaultdict(list)
    mono_index: dict[tuple[str, str], tuple[list[int], list[int], list[tuple[int, int, int, str]]]] = {}
    for key, tx_ids in ref_chains.items():
        chrom, strand, chain = key
        if chain:
            for junction in set(chain):
                subchain_index[(chrom, strand, junction)].append((key, tx_ids))
        else:
            spans = [
                (tx_info[tid]["tx_start"], tx_info[tid]["tx_end"], idx, tid)
                for idx, tid in enumerate(tx_ids)
            ]
            spans.sort(key=lambda t: t[0])
            mono_index[(chrom, strand)] = (
                [s[0] for s in spans],
                np.maximum.accumulate([s[1] for s in spans]).tolist(),
                spans,
            )

    gene_junctions: dict[str, set[tuple[int, int]]] = defaultdict(set)
    chr_donors: dict[tuple[str, str], set[int]] = defaultdict(set)
    chr_acceptors: dict[tuple[str, str], set[int]] = defaultdict(set)
    chr_introns: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
    for info in tx_info.values():
        key_cs = (info["chrom"], info["strand"])
        gid = info["gene_id"]
        for d, a in info["chain"]:
            if gid:
                gene_junctions[gid].add((d, a))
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
        genes["end"].to_numpy(dtype=np.int64).tolist(),
        strict=False,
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
        "mono_index": mono_index,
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
    """Per-transcript chain, span and exon intervals of the query."""
    exon_groups = _interval_groups(catalog.exons)
    tx_tab = catalog.transcripts
    chroms = tx_tab["chrom"].astype(str).to_numpy()
    strands = tx_tab["strand"].astype(str).to_numpy()
    out: dict[str, dict] = {}
    for tx_id, chrom, strand in zip(tx_tab.index.astype(str), chroms, strands, strict=False):
        if tx_id not in exon_groups:
            msg = f"query transcript {tx_id!r} has no rows in catalog.exons."
            raise ValueError(msg)
        starts, ends = exon_groups[tx_id]
        chain = _intron_chain(starts, ends)
        out[tx_id] = {
            "chrom": chrom,
            "strand": strand,
            "tx_start": int(starts[0]),
            "tx_end": int(ends[-1]),
            "chain": chain,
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
            gene_junctions = ref_idx["gene_junctions"]
            gene_exons = ref_idx["gene_exons"]
            if any(
                gene_junctions.get(g[4])
                and _overlaps_any_exon(tx_info["exon_intervals"], gene_exons.get(g[4], ()))
                for g in same_strand_genes
            ):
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
        mono_entry=ref_idx["mono_index"].get((chrom, strand)),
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
    """Find the closest reference containing the query chain contiguously, labelled per SQANTI3.

    Matches SQANTI3 ``compare_junctions(max_5_diff=999999, max_3_diff=999999)``
    and ``categorize_incomplete_matches``: extended 5'/3' termini are allowed
    unless query exon 0 overlaps reference exon ``offset - 1``; ties across
    candidate references are broken by summed termini distance, then first
    occurrence.
    """
    q_start, q_end = query_info["tx_start"], query_info["tx_end"]
    n = len(query_chain)
    first_j = query_chain[0]
    best: tuple[str, str] | None = None
    best_dist: int | None = None

    for (_, _, rchain), tx_ids in candidates:
        rlen = len(rchain)
        if rlen <= n:
            continue
        offset = bisect.bisect_left(rchain, first_j)
        while offset + n <= rlen and rchain[offset] == first_j:
            if rchain[offset : offset + n] == query_chain:
                if offset > 0 and q_start <= rchain[offset - 1][0] - 1:
                    offset += 1
                    continue
                for ref_tx_id in tx_ids:
                    r = ref_tx_info[ref_tx_id]
                    d = abs(q_start - r["tx_start"]) + abs(q_end - r["tx_end"])
                    if best_dist is not None and d >= best_dist:
                        continue
                    if _query_has_intron_retention(
                        query_exons=query_info["exon_intervals"],
                        ref_exons=_ref_exons_from_chain(
                            rchain, (r["tx_start"], r["tx_end"])
                        ),
                    ):
                        subcat = "intron_retention"
                    elif offset == 0:
                        subcat = "5prime_fragment" if strand == "+" else "3prime_fragment"
                    elif offset + n == rlen:
                        subcat = "3prime_fragment" if strand == "+" else "5prime_fragment"
                    else:
                        subcat = "internal_fragment"
                    best_dist = d
                    best = (ref_tx_id, subcat)
            offset += 1
    return best


def _query_has_intron_retention(
    *,
    query_exons: list[tuple[int, int]],
    ref_exons: list[tuple[int, int]],
) -> bool:
    """Test whether any query exon overlaps two or more reference exons."""
    n_ref = len(ref_exons)
    j = 0
    for qs, qe in query_exons:
        while j < n_ref and ref_exons[j][1] < qs:
            j += 1
        covered = 0
        k = j
        while k < n_ref and ref_exons[k][0] <= qe:
            covered += 1
            if covered > 1:
                return True
            k += 1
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
    mono_entry: tuple[list[int], list[int], list[tuple[int, int, int, str]]] | None,
) -> str | None:
    """Closest overlapping single-exon reference on the same strand."""
    if mono_entry is None:
        return None
    starts, reach, spans = mono_entry
    q_start, q_end = query_span
    best: str | None = None
    best_key: tuple[int, int] | None = None
    i = bisect.bisect_right(starts, q_end) - 1
    while i >= 0 and reach[i] >= q_start:
        rs, re_, orig_idx, ref_tx_id = spans[i]
        if re_ >= q_start:
            key = (abs(q_start - rs) + abs(q_end - re_), orig_idx)
            if best_key is None or key < best_key:
                best_key = key
                best = ref_tx_id
        i -= 1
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
            if not r["chain"] or q_start < r["tx_start"] or q_end > r["tx_end"]:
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
            r = tx_info[r_id]
            if not r["chain"] or r["tx_end"] <= q_start or r["tx_start"] >= q_end:
                continue
            for d, a in r["chain"]:
                if q_start < d and a < q_end:
                    return r_id
    return None


# ---------------------------------------------------------------------------
# NIC / NNC / Fusion (multi-exon, no chain match)
# ---------------------------------------------------------------------------


def _has_non_overlapping_genes(gids: set[str], same_strand_genes: list[tuple]) -> bool:
    """Return True if at least two genes in ``gids`` have disjoint genomic spans."""
    hit_spans = [g for g in same_strand_genes if g[4] in gids]
    if len(hit_spans) < 2:
        return False
    return min(g[3] for g in hit_spans) < max(g[2] for g in hit_spans)


def _categorize_novel_isoform(
    *,
    tx_info: dict,
    same_strand_genes: list[tuple],
    ref_idx: dict,
) -> tuple[str, str, str]:
    """Categorize a novel isoform as NIC / NNC / Fusion per SQANTI3 ``novelIsoformsKnownGenes``.

    The intron-retention subcategory is overlaid afterwards on NIC/NNC.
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
        and all(len(hits) <= 1 for hits in hit_gene_sets)
        and _has_non_overlapping_genes(distinct_gene_hits, same_strand_genes)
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
            if d < a < qe:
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
    GenicIntron; other same-strand overlap -> Genic; opposite strand exon
    overlap (or multi-exon opposite-strand overlap) -> Antisense; intron
    containment on either strand -> GenicIntron; else Intergenic.
    """
    chrom = tx_info["chrom"]
    span = (tx_info["tx_start"], tx_info["tx_end"])
    is_mono = not tx_info["chain"]
    subcat = "mono-exon" if is_mono else "multi-exon"
    gene_exons = ref_idx["gene_exons"]

    if same_strand_genes:
        for g in same_strand_genes:
            if _overlaps_any_exon(
                tx_info["exon_intervals"], gene_exons.get(g[4], ())
            ):
                return "Genic", subcat, ""
        if _inside_some_intron(ref_idx, (chrom, tx_info["strand"]), span):
            return "GenicIntron", subcat, ""
        return "Genic", subcat, ""

    if opp_strand_genes and (
        not is_mono
        or any(
            _overlaps_any_exon(tx_info["exon_intervals"], gene_exons.get(g[4], ()))
            for g in opp_strand_genes
        )
    ):
        return "Antisense", subcat, ""

    # A reference intron can cover the query (same strand or opposite strand for mono-exon).
    for s in ("+", "-"):
        if _inside_some_intron(ref_idx, (chrom, s), span):
            return "GenicIntron", subcat, ""

    if opp_strand_genes:
        return "Antisense", subcat, ""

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
    n_ref = len(ref_exons)
    j = 0
    for qs, qe in query_exons:
        while j < n_ref and ref_exons[j][1] < qs:
            j += 1
        if j < n_ref and ref_exons[j][0] <= qe:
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
# FASTA-based artifact detection (chromosome-batched & deduplicated)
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
            if m <= 0:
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


def _junction_has_rts(chrom_seq: str, strand: str, donor: int, acceptor: int) -> bool:
    """Test one unique junction for RT-switching on an uppercase chromosome string."""
    wiggle = _RTS_WIGGLE
    cnt = 2 * wiggle + _PATSEQLEN
    if strand == "+":
        exon_start_0b = donor - cnt + wiggle - 1
        intron_start_0b = acceptor - cnt + wiggle
        seq_exon = chrom_seq[max(0, exon_start_0b) : max(0, exon_start_0b + cnt)]
        seq_intron = chrom_seq[max(0, intron_start_0b) : max(0, intron_start_0b + cnt)]
    else:
        intron_start_0b = donor - wiggle - 1
        exon_start_0b = acceptor - wiggle
        seq_intron = reverse_complement(
            chrom_seq[max(0, intron_start_0b) : max(0, intron_start_0b + cnt)]
        )
        seq_exon = reverse_complement(
            chrom_seq[max(0, exon_start_0b) : max(0, exon_start_0b + cnt)]
        )
    return bool(seq_exon and seq_intron and _check_repeat_pat(seq_exon, seq_intron))


def _tts_has_intra_priming(chrom_seq: str, strand: str, tts_1b: int) -> bool:
    """Test one unique 3' end for downstream A-richness on an uppercase chromosome string."""
    window, a_run = _PRIMING_WINDOW, _PRIMING_A_RUN
    if strand == "+":
        seq = chrom_seq[max(0, tts_1b) : max(0, tts_1b + window)]
    else:
        seq = reverse_complement(
            chrom_seq[max(0, tts_1b - window - 1) : max(0, tts_1b - 1)]
        )
    return seq.count("A") >= a_run


_CANONICAL_SPLICE_SITES: frozenset[str] = frozenset({"GTAG", "GCAG", "ATAC"})


def _junction_is_canonical(chrom_seq: str, strand: str, donor: int, acceptor: int) -> bool:
    """Test whether 1-based inclusive intron ``[donor, acceptor]`` has canonical dinucleotides."""
    if donor < 1 or acceptor > len(chrom_seq) or acceptor - donor + 1 < 4:
        return False
    left = chrom_seq[donor - 1 : donor + 1]
    right = chrom_seq[acceptor - 2 : acceptor]
    motif = left + right if strand == "+" else reverse_complement(right) + reverse_complement(left)
    return motif in _CANONICAL_SPLICE_SITES


def _scan_fasta_artifacts(
    fasta: str | Path,
    tx_ids: list[str],
    query_idx: dict[str, dict],
) -> tuple[list[bool | object], list[bool | object], list[bool | object]]:
    """Batch RTS, intra-priming, and canonical-dinucleotide scans by chromosome."""
    by_chrom_juncs: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    by_chrom_tts: dict[str, set[tuple[str, int]]] = defaultdict(set)
    needed_chroms: set[str] = set()

    for t in tx_ids:
        info = query_idx[t]
        chrom = info["chrom"]
        strand = info["strand"]
        needed_chroms.add(chrom)
        if strand not in ("+", "-"):
            continue
        tts = info["tx_end"] if strand == "+" else info["tx_start"]
        by_chrom_tts[chrom].add((strand, tts))
        for d, a in info["chain"]:
            by_chrom_juncs[chrom].add((strand, d, a))

    junc_rts: dict[tuple[str, str, int, int], bool] = {}
    junc_can: dict[tuple[str, str, int, int], bool] = {}
    tts_priming: dict[tuple[str, str, int], bool] = {}

    with open_fasta(fasta) as fa:
        require_contigs(fa, needed_chroms, fasta)
        for chrom in sorted(by_chrom_juncs.keys() | by_chrom_tts.keys()):
            chrom_seq = fa.fetch(chrom).upper()
            for strand, d, a in by_chrom_juncs.get(chrom, ()):
                junc_rts[(chrom, strand, d, a)] = _junction_has_rts(chrom_seq, strand, d, a)
                junc_can[(chrom, strand, d, a)] = _junction_is_canonical(chrom_seq, strand, d, a)
            for strand, tts in by_chrom_tts.get(chrom, ()):
                tts_priming[(chrom, strand, tts)] = _tts_has_intra_priming(chrom_seq, strand, tts)

    rts: list[bool | object] = []
    priming: list[bool | object] = []
    all_can: list[bool | object] = []
    for t in tx_ids:
        info = query_idx[t]
        chrom = info["chrom"]
        strand = info["strand"]
        if strand not in ("+", "-"):
            rts.append(pd.NA)
            priming.append(pd.NA)
            all_can.append(pd.NA)
            continue
        chain = info["chain"]
        if not chain:
            rts.append(pd.NA)
            all_can.append(True)
        else:
            rts.append(any(junc_rts[(chrom, strand, d, a)] for d, a in chain))
            all_can.append(all(junc_can[(chrom, strand, d, a)] for d, a in chain))
        tts = info["tx_end"] if strand == "+" else info["tx_start"]
        priming.append(tts_priming[(chrom, strand, tts)])
    return rts, priming, all_can
