"""SQANTI3-style transcript novelty classification.

For every transcript in the query catalog, compare
its intron chain against a reference catalog and assign one of the
nine SQANTI3 structural categories. This module is a faithful
re-implementation of the SQANTI3 categorization defined in
``github.com/ConesaLab/SQANTI3/src/classification_classifiers.py``
(functions ``transcriptsKnownSpliceSites``, ``novelIsoformsKnownGenes``,
``associationOverlapping``) and ``classification_utils.py`` helpers
``categorize_full_matches`` / ``categorize_incomplete_matches``.

Categories (1:1 with SQANTI3, renamed to TitleCase column-style):

  - **FSM** ( ``full-splice_match`` ): same intron chain as some
    reference transcript on the same strand.
  - **ISM** ( ``incomplete-splice_match`` ): query intron chain is a
    contiguous sub-chain of some reference transcript on the same
    strand, and the query span is contained inside the reference span.
  - **NIC** ( ``novel_in_catalog`` ): all donors and acceptors are
    individually known across the chromosome, but the query combines
    them in a new pattern. Subcategorized by whether each pair (d,a)
    exists in the hit gene (``combination_of_known_junctions``) or
    only the splice sites do (``combination_of_known_splicesites``).
  - **NNC** ( ``novel_not_in_catalog`` ): at least one donor or
    acceptor is unseen anywhere in the chromosome reference.
  - **Antisense** ( ``antisense`` ): no same-strand reference gene
    overlap; opposite-strand reference gene overlap exists.
  - **Genic** ( ``genic`` ): same-strand reference gene overlap at
    the exon level, no junction match (typically a mono-exon query
    that lands inside a multi-exon gene's exon region but isn't a
    proper ISM match).
  - **GenicIntron** ( ``genic_intron`` ): query span is fully
    contained inside a single reference intron of some gene.
  - **Intergenic** ( ``intergenic`` ): no reference gene overlap on
    either strand.
  - **Fusion** ( ``fusion`` ): junctions span ≥ 2 reference genes
    with no shared junction across the hit gene set.

Subcategories
-------------

FSM:  ``reference_match`` / ``alternative_3end`` /
      ``alternative_5end`` / ``alternative_3end5end`` / ``mono-exon``
ISM:  ``intron_retention`` / ``5prime_fragment`` /
      ``3prime_fragment`` / ``internal_fragment`` / ``mono-exon``
NIC:  ``combination_of_known_junctions`` /
      ``combination_of_known_splicesites`` / ``intron_retention`` /
      ``mono-exon_by_intron_retention`` (a mono-exon query that
      contains a whole ref intron — SQANTI3 reroutes this from ISM
      to NIC; we follow)
NNC:  ``at_least_one_novel_splicesite`` / ``intron_retention``
Genic / GenicIntron / Antisense / Intergenic / Fusion: ``mono-exon``
      or ``multi-exon``; Fusion may additionally carry the parent
      gene set in ``reference_tx_id``.

Artifact flags
--------------

- ``RTS_stage`` (reverse-transcription switching): SQANTI3 flags a
  junction whose donor side and acceptor side share a direct repeat,
  found by a tolerant seed-and-extend search (``min_match=8``,
  ``wiggle=1``, ≤ 1 mismatch — matching SQANTI3's QC pipeline, which
  passes ``-a``). Requires ``fasta=`` (else empty).
- ``intra_priming_flag``: ≥ 12 A's (by count) in the 20 nt downstream
  of the 3' end (~60%, matching SQANTI3 defaults). Requires ``fasta=``.
- ``all_canonical_junctions``: reads ``catalog.junctions["canonical"]``.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd

from sclr._fasta import require_contigs


SqantiCategory = Literal[
    "FSM", "ISM", "NIC", "NNC",
    "Genic", "GenicIntron", "Antisense", "Intergenic", "Fusion",
]
SQANTI_CATEGORIES: tuple[SqantiCategory, ...] = get_args(SqantiCategory)

_RESULT_COLUMNS = (
    "sqanti_category",
    "sqanti_subcategory",
    "reference_tx_id",
    "RTS_stage",
    "intra_priming_flag",
    "all_canonical_junctions",
    "coding_potential",
)


def classify_sqanti(
    catalog,
    reference,
    *,
    tss_tolerance: int = 50,
    polya_tolerance: int = 50,
    fasta: str | Path | None = None,
    write: bool = True,
) -> pd.DataFrame:
    """Assign SQANTI3-style novelty category to every query transcript.

    Parameters
    ----------
    catalog
        Query :class:`~lrdata.TranscriptCatalog`. Every transcript
        must have rows in ``exons``.
    reference
        Reference :class:`TranscriptCatalog` (e.g. built from
        GENCODE / Ensembl). ``exons``, ``transcripts`` and ``genes``
        must be populated and mutually consistent.
    tss_tolerance, polya_tolerance
        Bp of slack for "termini match" determination in FSM
        subcategorization. Default 50 (SQANTI3 default).
    fasta
        Optional reference FASTA (indexed, ``.fai`` alongside). When
        supplied, ``RTS_stage`` and ``intra_priming_flag`` are
        populated by sequence scans; otherwise they are ``""`` and
        ``False``.
    write
        When True (default), the result columns are attached to
        ``catalog.transcripts`` in place; the standalone DataFrame is
        returned either way.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``tx_id``, columns in this order:
        ``sqanti_category`` (Categorical over
        :data:`SQANTI_CATEGORIES`), ``sqanti_subcategory`` (str),
        ``reference_tx_id`` (str; the best-matching reference
        transcript for FSM/ISM/NIC-by-IR, the comma-joined parent
        gene set for Fusion, ``""`` otherwise), ``RTS_stage``
        (``"TRUE"`` / ``"FALSE"`` / ``""``), ``intra_priming_flag``
        (bool), ``all_canonical_junctions`` (bool),
        ``coding_potential`` (always ``""``).

    Raises
    ------
    ValueError
        A tolerance is negative; the query catalog has a transcript
        with no exons; the reference has exons for a transcript
        absent from ``reference.transcripts``; ``catalog.junctions``
        lacks the ``canonical`` column; or ``fasta`` does not contain
        every chromosome the query catalog refers to.
    ImportError
        ``fasta`` was supplied but ``pysam`` is not installed.

    Notes
    -----
    ``coding_potential`` is emitted as ``""`` — SQANTI3 fills it via
    CPC2 / CPAT; scLR does not run those tools.
    """
    if not isinstance(tss_tolerance, int) or tss_tolerance < 0:
        raise ValueError(
            f"classify_sqanti: tss_tolerance must be ≥ 0 (got {tss_tolerance!r})."
        )
    if not isinstance(polya_tolerance, int) or polya_tolerance < 0:
        raise ValueError(
            f"classify_sqanti: polya_tolerance must be ≥ 0 (got {polya_tolerance!r})."
        )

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

    if fasta is None:
        df["RTS_stage"] = ""
        df["intra_priming_flag"] = False
    else:
        from sclr.bam._pysam import require_pysam

        with require_pysam().FastaFile(str(fasta)) as fa:
            require_contigs(
                fa, {info["chrom"] for info in query_idx.values()}, fasta, "classify_sqanti"
            )
            scans = [
                (_detect_rts(fa, info=query_idx[t]),
                 _detect_intra_priming(fa, info=query_idx[t]))
                for t in tx_ids
            ]
        df["RTS_stage"] = [rts for rts, _ in scans]
        df["intra_priming_flag"] = [priming for _, priming in scans]

    canonical_ids = _canonical_junction_ids(catalog.junctions)
    df["all_canonical_junctions"] = [
        canonical_ids.issuperset(query_idx[t]["junction_ids"]) for t in tx_ids
    ]
    df["coding_potential"] = ""

    df["sqanti_category"] = pd.Categorical(
        df["sqanti_category"], categories=list(SQANTI_CATEGORIES)
    )
    df = df[list(_RESULT_COLUMNS)]

    if write:
        catalog.transcripts = catalog.transcripts.copy()
        for col in _RESULT_COLUMNS:
            catalog.transcripts[col] = df[col].values
    return df


# ---------------------------------------------------------------------------
# Exon grouping
# ---------------------------------------------------------------------------


def _exon_groups(
    exons_df: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray, str, str]]:
    """``tx_id -> (starts, ends, chrom, strand)``, exons sorted by start.

    Transcripts appear in order of first occurrence in *exons_df*
    (i.e. ``groupby(sort=False)`` order); that ordering is what breaks
    ties when several reference transcripts match a query equally well.
    """
    if exons_df is None or exons_df.empty:
        return {}
    codes, tx_ids = pd.factorize(exons_df["tx_id"].astype(str), sort=False)
    starts = exons_df["start"].to_numpy(dtype=np.int64)
    ends = exons_df["end"].to_numpy(dtype=np.int64)
    chroms = exons_df["chrom"].astype(str).to_numpy()
    strands = exons_df["strand"].astype(str).to_numpy()

    order = np.lexsort((starts, codes))
    codes, starts, ends = codes[order], starts[order], ends[order]
    chroms, strands = chroms[order], strands[order]
    edges = np.concatenate(
        ([0], np.flatnonzero(codes[:-1] != codes[1:]) + 1, [len(codes)])
    ).tolist()

    return {
        str(tx_ids[codes[a]]): (starts[a:b], ends[a:b], chroms[a], strands[a])
        for a, b in zip(edges, edges[1:])
    }


def _intron_chain(
    starts: np.ndarray, ends: np.ndarray,
) -> tuple[tuple[int, int], ...]:
    """``((donor, acceptor), ...)`` in genomic order; ``()`` if mono-exon.

    Coordinates are 1-based inclusive intronic bounds (GTF-native),
    the same convention as ``catalog.junctions``.
    """
    if len(starts) <= 1:
        return ()
    return tuple(zip((ends[:-1] + 1).tolist(), (starts[1:] - 1).tolist()))


# ---------------------------------------------------------------------------
# Reference indexing
# ---------------------------------------------------------------------------


def _build_reference_index(reference) -> dict:
    """Build lookup tables on the reference catalog.

    Mirrors SQANTI3's preprocessing: per-chromosome splice-site
    universes (the "all donors/acceptors known" test for NIC vs NNC
    is at the chromosome level in SQANTI3, NOT restricted to
    overlapping genes), per-gene junction sets (for the NIC
    ``combination_of_known_junctions`` vs ``combination_of_known_splicesites``
    discrimination), and sorted intron intervals per (chrom, strand)
    (for ``GenicIntron`` containment + intron-retention detection).

    Adds three pure-lookup accelerators that carry no semantics of
    their own: a first-junction → candidate-chain index for ISM, a
    gene → transcript-id index, and per-chromosome sorted gene spans.
    """
    gene_of_tx = {
        str(k): str(v)
        for k, v in reference.transcripts["gene_id"].items()
    }
    exon_groups = _exon_groups(reference.exons)
    orphans = [t for t in exon_groups if t not in gene_of_tx]
    if orphans:
        raise ValueError(
            f"classify_sqanti: {len(orphans)} reference transcript(s) have "
            f"rows in reference.exons but no row in reference.transcripts "
            f"(e.g. {orphans[:5]}), so their gene assignment is unknown. "
            f"Rebuild the reference catalog from a single GTF, or drop the "
            f"orphan exon rows."
        )

    ref_chains: dict[tuple, list[str]] = defaultdict(list)
    tx_by_gene: dict[str, list[str]] = defaultdict(list)
    tx_info: dict[str, dict] = {}
    for tx_id, (starts, ends, chrom, strand) in exon_groups.items():
        gene_id = gene_of_tx[tx_id]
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

    # A query chain can only be a sub-chain of a reference chain that
    # carries the query's first junction, so index chains by junction.
    # Candidates come out in ``ref_chains`` insertion order, which is
    # the order the equivalent exhaustive scan would have visited them.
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
    # Running max acceptor over the donor-sorted introns: lets
    # "is the query inside some intron?" be a single bisect.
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

    gene_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for tx_id, (starts, ends, _chrom, _strand) in exon_groups.items():
        gene_exons[gene_of_tx[tx_id]].extend(
            zip(starts.tolist(), ends.tolist())
        )
    gene_exons = {gid: _merge_intervals(ivs) for gid, ivs in gene_exons.items()}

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
        "gene_exons": gene_exons,
        "tx_info": tx_info,
    }


def _build_query_index(catalog) -> dict[str, dict]:
    """One pass over the query catalog: per-tx intron chain and span."""
    exon_groups = _exon_groups(catalog.exons)
    out: dict[str, dict] = {}
    for tx_id in catalog.transcripts.index.astype(str):
        group = exon_groups.get(tx_id)
        if group is None:
            raise ValueError(
                f"classify_sqanti: tx_id={tx_id!r} has no exons in catalog.exons."
            )
        starts, ends, chrom, strand = group
        chain = _intron_chain(starts, ends)
        out[tx_id] = {
            "chrom": chrom,
            "strand": strand,
            "tx_start": int(starts[0]),
            "tx_end": int(ends[-1]),
            "chain": chain,
            "junction_ids": [f"{chrom}:{d}-{a}:{strand}" for d, a in chain],
            "exon_intervals": list(zip(starts.tolist(), ends.tolist())),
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
    """``(category, subcategory, reference_tx_id)`` for one query tx.

    The control flow mirrors the canonical
    ``transcriptsKnownSpliceSites`` → ``novelIsoformsKnownGenes`` →
    ``associationOverlapping`` cascade.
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
                query_chain=chain, chrom=chrom, strand=strand,
                query_info=tx_info, ref_chains=dict(candidates),
                ref_tx_info=ref_idx["tx_info"],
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

    # Mono-exon: SQANTI3 looks for single-exon refs first, then multi-exon
    # refs with exon containment, then NIC-by-intron-retention.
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
    """Pick best-matching ref tx + label the FSM subcategory.

    Follows SQANTI3 ``categorize_full_matches`` exactly:
      * |Δtss| ≤ tol AND |Δtts| ≤ tol → ``reference_match``
      * |Δtss| ≤ tol AND |Δtts| > tol → ``alternative_3end``
      * |Δtss| > tol AND |Δtts| ≤ tol → ``alternative_5end``
      * |Δtss| > tol AND |Δtts| > tol → ``alternative_3end5end``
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
    chrom: str,
    strand: str,
    query_info: dict,
    ref_chains: dict,
    ref_tx_info: dict,
) -> tuple[str, str] | None:
    """Multi-exon ISM detection over the candidate reference chains.

    *ref_chains* maps ``(chrom, strand, chain) -> [tx_id, ...]``; only
    chains that could contain *query_chain* need be passed in.

    Mirrors SQANTI3 ``categorize_incomplete_matches`` semantics:

    1. Find a ref tx whose chain contains the query chain as a
       contiguous sub-chain and whose span contains the query.
    2. If any query exon spans ≥ 2 ref exons of that ref, label
       ``intron_retention``.
    3. Else label by which side of the ref the query agrees with:
       ``5prime_fragment`` / ``3prime_fragment`` / ``internal_fragment``,
       flipping for negative strand.
    """
    q_start, q_end = query_info["tx_start"], query_info["tx_end"]
    n = len(query_chain)
    for (rchrom, rstrand, rchain), tx_ids in ref_chains.items():
        if rchrom != chrom or rstrand != strand or len(rchain) <= n:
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
            # A sub-chain that agreed at both ends would have to be the
            # full ref chain, which ``len(rchain) <= n`` already excluded.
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
    """True iff any query exon spans ≥ 2 ref-exon segments."""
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
    """Reconstruct ref exon intervals from intron chain + tx span."""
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
    """Closest overlapping single-exon reference on the same strand.

    SQANTI3 always assigns the ``mono-exon`` subcategory here
    regardless of end distances, so only the ref id is returned.
    """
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
    """Mono-exon query contained inside a single exon of some
    multi-exon same-strand ref tx → ISM mono-exon."""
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
    """Mono-exon query that contains a whole reference intron → NIC
    (SQANTI3's ``mono-exon_by_intron_retention``)."""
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
    """Multi-exon query with no FSM/ISM hit but overlapping same-strand gene(s).

    Decides NIC / NNC / Fusion per SQANTI3 ``novelIsoformsKnownGenes``.
    Then overlays ``intron_retention`` subcategory if applicable.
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
        # combination_of_known_junctions = every (d,a) pair of the query
        # exists in a single same-strand hit gene; otherwise only the
        # splice sites themselves are known.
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

    # SQANTI3 applies the intron-retention overlay AFTER the NIC/NNC call.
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
    """True iff any query exon strictly contains a known intron.

    Matches SQANTI3's ``has_intron_retention`` in ``novelIsoformsKnownGenes``:
    ``e.start <= d < a < e.end``. *chr_introns* must be sorted.
    """
    n = len(chr_introns)
    for qs, qe in query_exons:
        # (qs,) sorts before every (qs, acceptor), so this is the first
        # intron whose donor is ≥ qs — no separate donor list needed.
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
# Genic / GenicIntron / Antisense / Intergenic (no chain match, no NIC/NNC)
# ---------------------------------------------------------------------------


def _categorize_no_chain_overlap(
    *,
    tx_info: dict,
    same_strand_genes: list[tuple],
    opp_strand_genes: list[tuple],
    ref_idx: dict,
) -> tuple[str, str, str]:
    """The ``associationOverlapping`` dispatch in SQANTI3.

    Priority (preserving SQANTI3 semantics):
      1. same-strand exon overlap → Genic
      2. same-strand intron containment → GenicIntron
      3. any same-strand gene overlap → Genic
      4. opp-strand overlap → Antisense
      5. else → Intergenic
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

    # No gene overlap at all. A reference intron can still cover the query
    # when the reference's gene spans do not cover their own transcripts.
    for s in ("+", "-"):
        if _inside_some_intron(ref_idx, (chrom, s), span):
            return "GenicIntron", subcat, ""

    return "Intergenic", subcat, ""


def _inside_some_intron(
    ref_idx: dict, cs: tuple[str, str], span: tuple[int, int],
) -> bool:
    """True iff ``span`` lies inside a reference intron of ``cs``."""
    introns = ref_idx["chr_introns_sorted"].get(cs)
    if not introns:
        return False
    start, end = span
    # Introns are donor-sorted and ``chr_intron_reach`` is the running max
    # acceptor, so the widest reach among introns starting at or before
    # ``start`` decides containment in one lookup.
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


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def _overlapping_ref_genes(
    *, chrom: str, start: int, end: int, gene_index: dict,
) -> list[tuple]:
    """Reference gene spans on *chrom* overlapping ``[start, end]``.

    Returned in ascending gene-start order; that order decides which
    reference transcript a mono-exon ISM / NIC call reports.
    """
    entry = gene_index.get(chrom)
    if entry is None:
        return []
    starts, reach, spans = entry
    out = []
    # ``reach`` is the running max gene end, so once it drops below
    # ``start`` no earlier gene can reach the query either.
    i = bisect.bisect_right(starts, end) - 1
    while i >= 0 and reach[i] >= start:
        if spans[i][3] >= start:
            out.append(spans[i])
        i -= 1
    out.reverse()
    return out


def _canonical_junction_ids(junctions_df: pd.DataFrame) -> set[str]:
    """Ids of junctions flagged ``canonical`` in the query catalog."""
    if "canonical" not in junctions_df.columns:
        raise ValueError(
            "classify_sqanti: catalog.junctions has no 'canonical' column, so "
            "'all_canonical_junctions' cannot be computed. Rebuild the catalog "
            "with TranscriptCatalog.from_gtf, or add the column."
        )
    mask = junctions_df["canonical"].to_numpy(dtype=bool)
    return set(junctions_df.index[mask].astype(str))


# ---------------------------------------------------------------------------
# FASTA-augmented artifact detection
# ---------------------------------------------------------------------------

#: SQANTI3 ``PATSEQLEN`` — base window size before adding wiggle.
_PATSEQLEN: int = 10

_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _reverse_complement(seq: str) -> str:
    """Reverse complement a nucleotide sequence."""
    return seq.translate(_RC)[::-1]


def _check_repeat_pat(
    seq_exon: str,
    seq_intron: str,
    min_match: int,
    allow_mismatch: bool = True,
) -> bool:
    """Seed-and-extend repeat search, faithfully ported from SQANTI3
    :func:`checkForRepeatPat` in ``src/utilities/rt_switching.py``.

    Searches for a direct repeat of at least ``min_match`` bp between
    *seq_exon* (the 3\' end of the 5\' exon) and *seq_intron* (the 3\'
    end of the intron). Both sequences are expected in 5\'→3\'
    orientation and must be the same length.

    The seed size is ``min_match // 2``. When a seed match is found,
    the algorithm attempts to extend forward and backward. If
    *allow_mismatch* is True, at most one mismatch is tolerated in the
    remaining bases beyond the seed.

    Returns True iff a qualifying repeat is found.
    """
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

            if (i + k + m <= n) and (j + k + m <= len(seq_intron)):
                if _seq_match(
                    seq_exon[i + k:i + k + m],
                    seq_intron[j + k:j + k + m],
                    allow_mismatch,
                ):
                    return True

            if (i - m >= 0) and (j - m >= 0):
                if _seq_match(
                    seq_exon[i - m:i],
                    seq_intron[j - m:j],
                    allow_mismatch,
                ):
                    return True

    return False


def _seq_match(
    seq_a: str, seq_b: str, allow_mismatch: bool
) -> bool:
    """Return True if *seq_a* and *seq_b* are identical, or differ by
    at most one mismatch (when *allow_mismatch* is True).

    Ported from SQANTI3 :func:`seq_match`.
    """
    if len(seq_a) != len(seq_b):
        return False
    if seq_a == seq_b:
        return True
    if allow_mismatch:
        return sum(1 for a, b in zip(seq_a, seq_b) if a != b) <= 1
    return False


def _detect_rts(
    fa,
    *,
    info: dict,
    min_match: int = 8,
    wiggle: int = 1,
    allow_mismatch: bool = True,
) -> str:
    """Reverse-transcription switching per SQANTI3's algorithm.

    For each junction in the transcript, compares a window of
    ``2 * wiggle + PATSEQLEN`` bp from:

    * the 3\' end of the 5\' exon (just upstream of the donor), and
    * the 3\' end of the intron (just upstream of the acceptor).

    A seed-and-extend search looks for a direct repeat of at least
    *min_match* bp. Matches SQANTI3's :func:`checkSJforRTS` /
    :func:`checkForRepeatPat`.

    Parameters
    ----------
    fa
        pysam FastaFile handle.
    info
        Per-transcript metadata dict from :func:`_build_query_index`.
    min_match
        Minimum repeat length (default 8, matching SQANTI3 default).
    wiggle
        Bases allowed to shift on each side (default 1, matching
        SQANTI3 default).
    allow_mismatch
        If True, tolerate ≤ 1 mismatch in the non-seed extension.
        Default True — SQANTI3's QC pipeline invokes RTS with ``-a``
        (``process_rts`` in ``qc_computations.py``), so exact-match-only
        (``False``) under-calls RTS relative to a real SQANTI3 run.

    Returns
    -------
    str
        ``"TRUE"`` / ``"FALSE"`` / ``""`` (no junctions).
    """
    chain = info["chain"]
    if not chain:
        return ""
    chrom = info["chrom"]
    strand = info["strand"]
    cnt = 2 * wiggle + _PATSEQLEN

    # donor    = first intron base, 1-based (SQANTI3: sj.strpos)
    # acceptor = last  intron base, 1-based (SQANTI3: sj.endpos)
    # The caller validated chromosome presence and starts are clamped to
    # 0, so a fetch error here is a genuine fault and is left to
    # propagate rather than silently blanking the RTS column.
    for donor, acceptor in chain:
        if strand == "+":
            # 3' end of 5' exon: cnt bp ending at donor - 1
            exon_start_0b = donor - cnt + wiggle - 1
            seq_exon = fa.fetch(chrom, max(0, exon_start_0b), exon_start_0b + cnt)
            # 3' end of intron: cnt bp ending at acceptor
            intron_start_0b = acceptor - cnt + wiggle
            seq_intron = fa.fetch(
                chrom, max(0, intron_start_0b), intron_start_0b + cnt,
            )
        else:
            # On - strand the transcript's 5' end is at higher genomic
            # coords; SQANTI3 fetches raw genomic sequence and reverse-
            # complements each window back into 5'→3' orientation.
            intron_start_0b = donor - wiggle - 1
            seq_intron = _reverse_complement(fa.fetch(
                chrom, max(0, intron_start_0b), intron_start_0b + cnt,
            ))
            exon_start_0b = acceptor - wiggle
            seq_exon = _reverse_complement(fa.fetch(
                chrom, max(0, exon_start_0b), exon_start_0b + cnt,
            ))

        seq_exon = seq_exon.upper()
        seq_intron = seq_intron.upper()
        if seq_exon and seq_intron and _check_repeat_pat(
            seq_exon, seq_intron, min_match, allow_mismatch,
        ):
            return "TRUE"

    return "FALSE"


def _detect_intra_priming(
    fa, *, info: dict, window: int = 20, a_run: int = 12,
) -> bool:
    """≥ ``a_run`` A's (by count, not necessarily consecutive) in the
    ``window`` bp downstream of the 3' end. Matches SQANTI3's percentage
    threshold (~60% ≈ 12/20). ``a_run == 12`` over ``window == 20`` flags
    at exactly 60% A, matching SQANTI3's rules-filter default
    (``perc_A_downstream_TTS`` in [0, 59] → flag when ≥ 60%)."""
    chrom = info["chrom"]
    # The caller validated chromosome presence; a genuine fetch failure
    # propagates rather than being silently read as "no A".
    if info["strand"] == "+":
        seq = fa.fetch(chrom, info["tx_end"], info["tx_end"] + window)
    else:
        seq = _reverse_complement(fa.fetch(
            chrom, max(0, info["tx_start"] - window - 1), info["tx_start"] - 1,
        ))
    return seq.upper().count("A") >= a_run
