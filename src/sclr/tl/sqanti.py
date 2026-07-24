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
      ``3prime_fragment`` / ``internal_fragment`` / ``mono-exon`` /
      ``mono-exon_by_intron_retention`` (mono-exon contains a whole
      ref intron — SQANTI3 reroutes this from ISM to NIC; we follow)
NIC:  ``combination_of_known_junctions`` /
      ``combination_of_known_splicesites`` / ``intron_retention`` /
      ``mono-exon_by_intron_retention``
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
import itertools
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd



SqantiCategory = Literal[
    "FSM", "ISM", "NIC", "NNC",
    "Genic", "GenicIntron", "Antisense", "Intergenic", "Fusion",
]
SQANTI_CATEGORIES: tuple[SqantiCategory, ...] = (
    "FSM", "ISM", "NIC", "NNC",
    "Genic", "GenicIntron", "Antisense", "Intergenic", "Fusion",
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
        Query :class:`~lrdata.TranscriptCatalog`.
    reference
        Reference :class:`TranscriptCatalog` (e.g. built from
        GENCODE / Ensembl). ``exons`` and ``transcripts`` must be
        populated; ``genes`` is built from ``transcripts`` if missing.
    tss_tolerance, polya_tolerance
        Bp of slack for "termini match" determination in FSM
        subcategorization. Default 50 (SQANTI3 default).
    fasta
        Optional reference FASTA. When supplied, ``RTS_stage`` and
        ``intra_priming_flag`` columns are populated by sequence
        scans.
    write
        When True (default), the result columns are attached to
        ``catalog.transcripts`` in place; otherwise returned as a
        standalone DataFrame indexed by ``tx_id``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``tx_id``; columns ``sqanti_category``,
        ``sqanti_subcategory``, ``reference_tx_id``, ``RTS_stage``,
        ``intra_priming_flag``, ``all_canonical_junctions``,
        ``coding_potential``.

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

    out_rows: list[dict] = []
    for tx_id in catalog.transcripts.index.astype(str):
        info = query_idx[tx_id]
        row = _classify_one_tx(
            tx_id=tx_id,
            tx_info=info,
            ref_idx=ref_idx,
            tss_tolerance=tss_tolerance,
            polya_tolerance=polya_tolerance,
        )
        out_rows.append(row)

    df = pd.DataFrame(out_rows).set_index("tx_id")

    if fasta is not None:
        from sclr.bam._pysam import require_pysam

        pysam = require_pysam()
        with pysam.FastaFile(str(fasta)) as fa:
            # Fail loud on a chromosome-name mismatch (e.g. 'chr1' vs '1')
            # up front, instead of every per-junction fetch silently
            # blanking the RTS / intra-priming columns.
            ref_chroms = set(fa.references)
            needed = {str(query_idx[tx_id]["chrom"]) for tx_id in df.index}
            missing_chroms = sorted(needed - ref_chroms)
            if missing_chroms:
                raise ValueError(
                    f"classify_sqanti: {len(missing_chroms)} chromosome(s) "
                    f"referenced by the catalog are absent from the FASTA "
                    f"{str(fasta)!r} (e.g. {missing_chroms[:5]}). The FASTA "
                    f"and annotation must use the same chromosome naming "
                    f"(e.g. both 'chr1' or both '1')."
                )
            df["RTS_stage"] = [
                _detect_rts(fa, info=query_idx[tx_id]) for tx_id in df.index
            ]
            df["intra_priming_flag"] = [
                _detect_intra_priming(fa, info=query_idx[tx_id]) for tx_id in df.index
            ]

    df["all_canonical_junctions"] = [
        _all_canonical(query_idx[tx_id], catalog.junctions)
        for tx_id in df.index
    ]
    df["coding_potential"] = ""

    columns_order = [
        "sqanti_category",
        "sqanti_subcategory",
        "reference_tx_id",
        "RTS_stage",
        "intra_priming_flag",
        "all_canonical_junctions",
        "coding_potential",
    ]
    for c in columns_order:
        if c not in df.columns:
            df[c] = "" if c not in ("intra_priming_flag", "all_canonical_junctions") else False
    df = df[columns_order]
    df["sqanti_category"] = pd.Categorical(
        df["sqanti_category"], categories=list(SQANTI_CATEGORIES)
    )

    if write:
        catalog.transcripts = catalog.transcripts.copy()
        for col in columns_order:
            catalog.transcripts[col] = df[col].values
    return df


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
    discrimination), and a sorted intron-interval list per gene
    (for ``GenicIntron`` containment + intron-retention detection).
    """
    ref_chains: dict[tuple, list[str]] = defaultdict(list)
    tx_info: dict[str, dict] = {}
    exons_by_tx = _exons_by_tx(reference.exons)
    for tx_id, exons in exons_by_tx.items():
        chain, _ = _intron_chain_from_exons(exons)
        strand = str(exons.iloc[0]["strand"])
        chrom = str(exons.iloc[0]["chrom"])
        tx_start = int(exons["start"].min())
        tx_end = int(exons["end"].max())
        gene_id = (
            str(reference.transcripts.loc[tx_id, "gene_id"])
            if tx_id in reference.transcripts.index else ""
        )
        ref_chains[(chrom, strand, chain)].append(tx_id)
        tx_info[tx_id] = {
            "strand": strand,
            "chrom": chrom,
            "gene_id": gene_id,
            "tx_start": tx_start,
            "tx_end": tx_end,
            "chain": chain,
        }

    # Per-gene junction sets (for NIC ckj vs cks discrimination).
    gene_junctions: dict[str, set[tuple[int, int]]] = defaultdict(set)
    # Per-chromosome donor/acceptor universes (for "known" splice-site test).
    chr_donors: dict[tuple[str, str], set[int]] = defaultdict(set)
    chr_acceptors: dict[tuple[str, str], set[int]] = defaultdict(set)
    # Per-(chrom,strand) sorted intron list (donor, acceptor) — for the
    # intron-retention check in NIC/NNC and the GenicIntron containment.
    chr_introns_sorted: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for info in tx_info.values():
        key_cs = (info["chrom"], info["strand"])
        for d, a in info["chain"]:
            gene_junctions[info["gene_id"]].add((d, a))
            chr_donors[key_cs].add(d)
            chr_acceptors[key_cs].add(a)
            chr_introns_sorted[key_cs].append((d, a))
    for k in chr_introns_sorted:
        chr_introns_sorted[k] = sorted(set(chr_introns_sorted[k]))

    # Gene span index for overlap detection. If reference.genes is empty
    # (e.g. catalog built without explicit genes table), derive from tx.
    if hasattr(reference, "genes") and reference.genes is not None and len(reference.genes) > 0:
        gene_overlap: list[tuple] = []
        for gid, row in reference.genes.iterrows():
            gene_overlap.append(
                (str(row["chrom"]), str(row["strand"]),
                 int(row["start"]), int(row["end"]), str(gid))
            )
    else:
        # Fall back: derive gene spans from transcript spans
        derived: dict[tuple[str, str, str], tuple[int, int]] = {}
        for tx_id, info in tx_info.items():
            key = (info["chrom"], info["strand"], info["gene_id"])
            if key in derived:
                derived[key] = (
                    min(derived[key][0], info["tx_start"]),
                    max(derived[key][1], info["tx_end"]),
                )
            else:
                derived[key] = (info["tx_start"], info["tx_end"])
        gene_overlap = [
            (chrom, strand, s, e, gid)
            for (chrom, strand, gid), (s, e) in derived.items()
        ]
    gene_overlap.sort(key=lambda t: (t[0], t[2]))

    # Per-gene exon intervals (for Genic vs GenicIntron discrimination).
    gene_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for tx_id, info in tx_info.items():
        gid = info["gene_id"]
        ex_rows = exons_by_tx[tx_id]
        for s, e in zip(ex_rows["start"].astype(int), ex_rows["end"].astype(int)):
            gene_exons[gid].append((int(s), int(e)))
    for gid in list(gene_exons):
        gene_exons[gid] = _merge_intervals(gene_exons[gid])

    return {
        "ref_chains": dict(ref_chains),
        "gene_junctions": dict(gene_junctions),
        "chr_donors": dict(chr_donors),
        "chr_acceptors": dict(chr_acceptors),
        "chr_introns_sorted": dict(chr_introns_sorted),
        "gene_overlap": gene_overlap,
        "gene_exons": dict(gene_exons),
        "tx_info": tx_info,
    }


def _build_query_index(catalog) -> dict[str, dict]:
    """One pass over the query catalog: per-tx exons, intron chain, span."""
    exons_by_tx = _exons_by_tx(catalog.exons)
    out: dict[str, dict] = {}
    for tx_id in catalog.transcripts.index.astype(str):
        if tx_id not in exons_by_tx:
            raise ValueError(
                f"classify_sqanti: tx_id={tx_id!r} has no exons in catalog.exons."
            )
        exons = exons_by_tx[tx_id]
        chain, junction_ids = _intron_chain_from_exons(exons)
        out[tx_id] = {
            "chrom": str(exons.iloc[0]["chrom"]),
            "strand": str(exons.iloc[0]["strand"]),
            "tx_start": int(exons["start"].min()),
            "tx_end": int(exons["end"].max()),
            "chain": chain,
            "junction_ids": junction_ids,
            "gene_id": str(catalog.transcripts.loc[tx_id, "gene_id"]),
            "exons": exons,
            "exon_intervals": [
                (int(s), int(e))
                for s, e in zip(exons["start"].astype(int), exons["end"].astype(int))
            ],
        }
    return out


def _exons_by_tx(exons_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if exons_df is None or exons_df.empty:
        return {}
    return {
        str(k): v.sort_values("start", kind="stable")
        for k, v in exons_df.groupby("tx_id", sort=False)
    }


def _intron_chain_from_exons(
    exons: pd.DataFrame,
) -> tuple[tuple[tuple[int, int], ...], list[str]]:
    """``((donor, acceptor), ...)`` intron chain in genomic order.

    Single-exon transcript → empty chain. Coordinates are 1-based
    half-open in the canonical SQANTI3 GFF/GTF convention used
    throughout scLR.
    """
    starts = exons["start"].astype(int).to_numpy()
    ends = exons["end"].astype(int).to_numpy()
    chrom = str(exons.iloc[0]["chrom"])
    strand = str(exons.iloc[0]["strand"])
    if len(starts) <= 1:
        return tuple(), []
    chain: list[tuple[int, int]] = []
    junction_ids: list[str] = []
    for i in range(len(starts) - 1):
        donor = int(ends[i]) + 1
        acceptor = int(starts[i + 1]) - 1
        chain.append((donor, acceptor))
        junction_ids.append(f"{chrom}:{donor}-{acceptor}:{strand}")
    return tuple(chain), junction_ids


def _merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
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
    tx_id: str,
    tx_info: dict,
    ref_idx: dict,
    tss_tolerance: int,
    polya_tolerance: int,
) -> dict:
    """SQANTI3 classifier dispatch.

    The control flow mirrors the canonical
    ``transcriptsKnownSpliceSites`` → ``novelIsoformsKnownGenes`` →
    ``associationOverlapping`` cascade.
    """
    chrom = tx_info["chrom"]
    strand = tx_info["strand"]
    chain = tx_info["chain"]
    is_mono_exon = len(chain) == 0

    overlaps = _overlapping_ref_genes(
        chrom=chrom, start=tx_info["tx_start"], end=tx_info["tx_end"],
        gene_overlap=ref_idx["gene_overlap"],
    )
    same_strand_genes = [g for g in overlaps if g[1] == strand]
    opp_strand_genes = [g for g in overlaps if g[1] != strand]

    # =====================================================================
    # MULTI-EXON: chain comparison cascade
    # =====================================================================
    if not is_mono_exon:
        # ---- FSM ----
        key = (chrom, strand, chain)
        if key in ref_idx["ref_chains"]:
            ref_tx_id, subcat = _fsm_subcategory(
                query=tx_info,
                ref_tx_ids=ref_idx["ref_chains"][key],
                ref_tx_info=ref_idx["tx_info"],
                tss_tolerance=tss_tolerance,
                polya_tolerance=polya_tolerance,
            )
            return _row(tx_id, "FSM", subcat, ref_tx_id)

        # ---- ISM (contiguous sub-chain, query contained in ref span) ----
        ism_match = _find_ism_match(
            query_chain=chain, chrom=chrom, strand=strand,
            query_info=tx_info, ref_chains=ref_idx["ref_chains"],
            ref_tx_info=ref_idx["tx_info"],
        )
        if ism_match is not None:
            ref_tx_id, subcat = ism_match
            return _row(tx_id, "ISM", subcat, ref_tx_id)

        # ---- NIC / NNC / Fusion (overlapping same-strand gene required) ----
        if same_strand_genes:
            return _categorize_novel_isoform(
                tx_id=tx_id, tx_info=tx_info,
                same_strand_genes=same_strand_genes, ref_idx=ref_idx,
            )

        # Multi-exon but no same-strand overlap → Antisense / Intergenic.
        return _categorize_no_chain_overlap(
            tx_id=tx_id, tx_info=tx_info,
            same_strand_genes=same_strand_genes,
            opp_strand_genes=opp_strand_genes, ref_idx=ref_idx,
        )

    # =====================================================================
    # MONO-EXON: SQANTI3 looks for single-exon refs first, then multi-exon
    # refs with exon containment, then NIC-by-intron-retention.
    # =====================================================================
    # 1. Single-exon ref same-strand match → FSM mono-exon
    mono_match = _find_monoexonic_fsm(
        query_span=(tx_info["tx_start"], tx_info["tx_end"]),
        chrom=chrom, strand=strand,
        ref_chains=ref_idx["ref_chains"],
        ref_tx_info=ref_idx["tx_info"],
        tss_tolerance=tss_tolerance,
        polya_tolerance=polya_tolerance,
    )
    if mono_match is not None:
        ref_tx_id, _ = mono_match
        return _row(tx_id, "FSM", "mono-exon", ref_tx_id)

    # 2. Multi-exon ref same-strand, query fully inside one ref exon → ISM
    ism_mono = _find_monoexonic_ism(
        query_span=(tx_info["tx_start"], tx_info["tx_end"]),
        chrom=chrom, strand=strand,
        same_strand_genes=same_strand_genes, ref_idx=ref_idx,
    )
    if ism_mono is not None:
        return _row(tx_id, "ISM", "mono-exon", ism_mono)

    # 3. Multi-exon ref same-strand, query spans a whole ref intron → NIC
    nic_ir = _find_monoexonic_nic_by_intron_retention(
        query_span=(tx_info["tx_start"], tx_info["tx_end"]),
        chrom=chrom, strand=strand,
        same_strand_genes=same_strand_genes, ref_idx=ref_idx,
    )
    if nic_ir is not None:
        return _row(tx_id, "NIC", "mono-exon_by_intron_retention", nic_ir)

    # 4. Fall through to gene-level overlap (Genic / GenicIntron / Antisense / Intergenic).
    return _categorize_no_chain_overlap(
        tx_id=tx_id, tx_info=tx_info,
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
    best_tx = None
    best_subcat = "alternative_3end5end"
    best_distance = None
    strand = query["strand"]
    q_start, q_end = query["tx_start"], query["tx_end"]
    for r_id in ref_tx_ids:
        r = ref_tx_info[r_id]
        r_start, r_end = r["tx_start"], r["tx_end"]
        if strand == "+":
            diff_tss = abs(q_start - r_start)
            diff_tts = abs(q_end - r_end)
        else:
            diff_tss = abs(q_end - r_end)
            diff_tts = abs(q_start - r_start)
        if diff_tss <= tss_tolerance and diff_tts <= polya_tolerance:
            subcat = "reference_match"
        elif diff_tss <= tss_tolerance and diff_tts > polya_tolerance:
            subcat = "alternative_3end"
        elif diff_tss > tss_tolerance and diff_tts <= polya_tolerance:
            subcat = "alternative_5end"
        else:
            subcat = "alternative_3end5end"
        d = diff_tss + diff_tts
        if best_distance is None or d < best_distance:
            best_distance = d
            best_tx = r_id
            best_subcat = subcat
    return best_tx or "", best_subcat


def _find_ism_match(
    *,
    query_chain: tuple,
    chrom: str,
    strand: str,
    query_info: dict,
    ref_chains: dict,
    ref_tx_info: dict,
) -> tuple[str, str] | None:
    """Multi-exon ISM detection.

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
    L = len(query_chain)
    for (rchrom, rstrand, rchain), tx_ids in ref_chains.items():
        if rchrom != chrom or rstrand != strand:
            continue
        if len(rchain) <= L:
            continue
        for offset in range(len(rchain) - L + 1):
            if rchain[offset : offset + L] != query_chain:
                continue
            ref_tx_id = tx_ids[0]
            r = ref_tx_info[ref_tx_id]
            if q_start < r["tx_start"] or q_end > r["tx_end"]:
                continue
            # Intron retention: query exon covers ≥ 2 ref-exon segments.
            # Ref exon segments are reconstructible from the ref intron
            # chain + (ref_tx_start, ref_tx_end).
            if _query_has_intron_retention(
                query_exons=query_info["exon_intervals"],
                ref_chain=rchain,
                ref_span=(r["tx_start"], r["tx_end"]),
            ):
                return ref_tx_id, "intron_retention"

            agree_front = (offset == 0)
            agree_end = (offset + L == len(rchain))
            if strand == "+":
                if agree_front and not agree_end:
                    return ref_tx_id, "5prime_fragment"
                if not agree_front and agree_end:
                    return ref_tx_id, "3prime_fragment"
                if agree_front and agree_end:
                    # All junctions agree; would normally be FSM but the
                    # caller has already failed the FSM key match — so
                    # this is a fragment that happens to share both
                    # ends' junctions exactly. SQANTI3 labels this
                    # ``complete``; we surface it explicitly.
                    return ref_tx_id, "internal_fragment"
                return ref_tx_id, "internal_fragment"
            else:
                if agree_front and not agree_end:
                    return ref_tx_id, "3prime_fragment"
                if not agree_front and agree_end:
                    return ref_tx_id, "5prime_fragment"
                return ref_tx_id, "internal_fragment"
    return None


def _query_has_intron_retention(
    *,
    query_exons: list[tuple[int, int]],
    ref_chain: tuple[tuple[int, int], ...],
    ref_span: tuple[int, int],
) -> bool:
    """True iff any query exon spans ≥ 2 ref-exon segments."""
    ref_exons = _ref_exons_from_chain(ref_chain, ref_span)
    for qs, qe in query_exons:
        covered = sum(1 for rs, re_ in ref_exons if not (qe < rs or qs > re_))
        if covered > 1:
            return True
    return False


def _ref_exons_from_chain(
    chain: tuple[tuple[int, int], ...],
    span: tuple[int, int],
) -> list[tuple[int, int]]:
    """Reconstruct ref exon intervals from intron chain + tx span."""
    s, e = span
    if not chain:
        return [(s, e)]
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
    chrom: str,
    strand: str,
    ref_chains: dict,
    ref_tx_info: dict,
    tss_tolerance: int,
    polya_tolerance: int,
) -> tuple[str, str] | None:
    """Mono-exon query vs single-exon ref. SQANTI3 always assigns
    ``mono-exon`` as the subcategory regardless of end distances."""
    q_start, q_end = query_span
    best = None
    best_dist = None
    for (rchrom, rstrand, rchain), tx_ids in ref_chains.items():
        if rchrom != chrom or rstrand != strand or rchain:
            continue
        for ref_tx_id in tx_ids:
            r = ref_tx_info[ref_tx_id]
            # Span overlap required.
            if r["tx_end"] < q_start or r["tx_start"] > q_end:
                continue
            if strand == "+":
                d = abs(q_start - r["tx_start"]) + abs(q_end - r["tx_end"])
            else:
                d = abs(q_end - r["tx_end"]) + abs(q_start - r["tx_start"])
            if best_dist is None or d < best_dist:
                best_dist = d
                best = ref_tx_id
    if best is None:
        return None
    return best, "mono-exon"


def _find_monoexonic_ism(
    *,
    query_span: tuple[int, int],
    chrom: str,
    strand: str,
    same_strand_genes: list[tuple],
    ref_idx: dict,
) -> str | None:
    """Mono-exon query contained inside a single exon of some
    multi-exon same-strand ref tx → ISM mono-exon."""
    q_start, q_end = query_span
    tx_info = ref_idx["tx_info"]
    for g in same_strand_genes:
        gid = g[4]
        for r_id, r in tx_info.items():
            if r["gene_id"] != gid or not r["chain"]:
                continue
            ref_exons = _ref_exons_from_chain(r["chain"], (r["tx_start"], r["tx_end"]))
            for rs, re_ in ref_exons:
                if rs <= q_start and q_end <= re_:
                    return r_id
    return None


def _find_monoexonic_nic_by_intron_retention(
    *,
    query_span: tuple[int, int],
    chrom: str,
    strand: str,
    same_strand_genes: list[tuple],
    ref_idx: dict,
) -> str | None:
    """Mono-exon query that contains a whole reference intron → NIC
    (SQANTI3's ``mono-exon_by_intron_retention``)."""
    q_start, q_end = query_span
    tx_info = ref_idx["tx_info"]
    for g in same_strand_genes:
        gid = g[4]
        for r_id, r in tx_info.items():
            if r["gene_id"] != gid or not r["chain"]:
                continue
            for d, a in r["chain"]:
                if q_start < d and a < q_end:
                    return r_id
    return None


# ---------------------------------------------------------------------------
# NIC / NNC / Fusion (multi-exon, no chain match)
# ---------------------------------------------------------------------------


def _categorize_novel_isoform(
    *,
    tx_id: str,
    tx_info: dict,
    same_strand_genes: list[tuple],
    ref_idx: dict,
) -> dict:
    """Multi-exon query with no FSM/ISM hit but overlapping same-strand gene(s).

    Decides NIC / NNC / Fusion per SQANTI3 ``novelIsoformsKnownGenes``.
    Then overlays ``intron_retention`` subcategory if applicable.
    """
    chrom = tx_info["chrom"]
    strand = tx_info["strand"]
    chain = tx_info["chain"]
    cs = (chrom, strand)

    chr_donors = ref_idx["chr_donors"].get(cs, set())
    chr_acceptors = ref_idx["chr_acceptors"].get(cs, set())
    all_known = all(d in chr_donors and a in chr_acceptors for d, a in chain)

    # Junction-to-gene-hit map (over the overlapping same-strand genes).
    hit_gene_for_junction: list[list[str]] = []
    for d, a in chain:
        hits = []
        for g in same_strand_genes:
            gid = g[4]
            if (d, a) in ref_idx["gene_junctions"].get(gid, set()):
                hits.append(gid)
        hit_gene_for_junction.append(hits)

    distinct_gene_hits = {
        gid for genes in hit_gene_for_junction for gid in genes
    }
    if (
        len(distinct_gene_hits) >= 2
        and all(len(hits) == 1 for hits in hit_gene_for_junction)
    ):
        ref_genes_str = ",".join(sorted(distinct_gene_hits))
        subcat = "mono-exon" if len(chain) == 0 else "multi-exon"
        return _row(tx_id, "Fusion", subcat, ref_genes_str)

    # NIC vs NNC.
    if all_known:
        category = "NIC"
        # combination_of_known_junctions vs combination_of_known_splicesites:
        # ckj = every (d,a) pair exists in some single same-strand hit gene.
        ckj = False
        for g in same_strand_genes:
            gid = g[4]
            jset = ref_idx["gene_junctions"].get(gid, set())
            if all((d, a) in jset for d, a in chain):
                ckj = True
                break
        subcat = (
            "combination_of_known_junctions"
            if ckj else "combination_of_known_splicesites"
        )
    else:
        category = "NNC"
        subcat = "at_least_one_novel_splicesite"

    # Intron-retention overlay (SQANTI3: applied AFTER NIC/NNC decision).
    if _has_intron_retention(
        query_exons=tx_info["exon_intervals"],
        chr_introns=ref_idx["chr_introns_sorted"].get(cs, []),
    ):
        subcat = "intron_retention"

    return _row(tx_id, category, subcat, "")


def _has_intron_retention(
    *,
    query_exons: list[tuple[int, int]],
    chr_introns: list[tuple[int, int]],
) -> bool:
    """True iff any query exon strictly contains a known intron.

    Matches SQANTI3's ``has_intron_retention`` in ``novelIsoformsKnownGenes``:
    ``e.start <= d < a < e.end``.
    """
    if not chr_introns:
        return False
    donors = [d for d, _ in chr_introns]
    for qs, qe in query_exons:
        i = bisect.bisect_left(donors, qs)
        while i < len(chr_introns):
            d, a = chr_introns[i]
            if d >= qe:
                break
            if qs <= d and a < qe:
                return True
            i += 1
    return False


# ---------------------------------------------------------------------------
# Genic / GenicIntron / Antisense / Intergenic (no chain match, no NIC/NNC)
# ---------------------------------------------------------------------------


def _categorize_no_chain_overlap(
    *,
    tx_id: str,
    tx_info: dict,
    same_strand_genes: list[tuple],
    opp_strand_genes: list[tuple],
    ref_idx: dict,
) -> dict:
    """The ``associationOverlapping`` dispatch in SQANTI3.

    Priority (preserving SQANTI3 semantics):
      1. same-strand exon overlap → Genic
      2. same-strand intron containment → GenicIntron
      3. opp-strand overlap → Antisense
      4. else → Intergenic
    """
    chain = tx_info["chain"]
    subcat = "mono-exon" if not chain else "multi-exon"

    if same_strand_genes:
        # Genic = exon overlap with ANY same-strand gene.
        for g in same_strand_genes:
            gid = g[4]
            if _overlaps_any_exon(
                tx_info["exon_intervals"], ref_idx["gene_exons"].get(gid, [])
            ):
                return _row(tx_id, "Genic", subcat, "")
        # GenicIntron = query contained inside a single ref intron of some gene.
        cs = (tx_info["chrom"], tx_info["strand"])
        chr_introns = ref_idx["chr_introns_sorted"].get(cs, [])
        for d, a in chr_introns:
            if d <= tx_info["tx_start"] and tx_info["tx_end"] <= a:
                return _row(tx_id, "GenicIntron", subcat, "")
        # Same-strand gene overlap but neither exon nor full-intron containment
        # → still Genic (overlap of some kind exists).
        return _row(tx_id, "Genic", subcat, "")

    if opp_strand_genes:
        return _row(tx_id, "Antisense", subcat, "")

    # No same-strand gene overlap — check intron containment on either strand
    # for GenicIntron (SQANTI3 ignores strand for GenicIntron).
    for s in ("+", "-"):
        chr_introns = ref_idx["chr_introns_sorted"].get((tx_info["chrom"], s), [])
        for d, a in chr_introns:
            if d <= tx_info["tx_start"] and tx_info["tx_end"] <= a:
                return _row(tx_id, "GenicIntron", subcat, "")

    return _row(tx_id, "Intergenic", subcat, "")


def _overlaps_any_exon(
    query_exons: list[tuple[int, int]],
    ref_exons: list[tuple[int, int]],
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
    *, chrom: str, start: int, end: int,
    gene_overlap: list[tuple],
) -> list[tuple]:
    """Linear scan filtered by chrom — O(n_genes_on_chrom)."""
    out = []
    for ch, strand, gs, ge, gid in gene_overlap:
        if ch != chrom:
            continue
        if ge < start or gs > end:
            continue
        out.append((ch, strand, gs, ge, gid))
    return out


def _row(
    tx_id: str, category: str, subcategory: str, reference_tx_id: str,
) -> dict:
    return {
        "tx_id": tx_id,
        "sqanti_category": category,
        "sqanti_subcategory": subcategory,
        "reference_tx_id": reference_tx_id,
    }


# ---------------------------------------------------------------------------
# Canonical-junction flag
# ---------------------------------------------------------------------------


def _all_canonical(info: dict, junctions_df: pd.DataFrame) -> bool:
    """True iff every junction has ``canonical=True``. Single-exon
    → vacuously True."""
    junc_ids = info.get("junction_ids") or []
    if not junc_ids:
        return True
    if "canonical" not in junctions_df.columns:
        return False
    canonical_map = junctions_df["canonical"].astype(bool)
    for jid in junc_ids:
        if jid in canonical_map.index:
            if not bool(canonical_map.loc[jid]):
                return False
        else:
            return False
    return True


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

            # extend forward from the seed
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

            # try extending forward (remaining bases after the seed)
            if (i + k + m <= n) and (j + k + m <= len(seq_intron)):
                if _seq_match(
                    seq_exon[i + k:i + k + m],
                    seq_intron[j + k:j + k + m],
                    allow_mismatch,
                ):
                    return True

            # try extending backward (bases before the seed)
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
    chain = info.get("chain") or ()
    if not chain:
        return ""
    chrom = info["chrom"]
    strand = info["strand"]
    cnt = 2 * wiggle + _PATSEQLEN

    for donor, acceptor in chain:
        # donor   = first intron base, 1-based (SQANTI3: sj.strpos)
        # acceptor = last  intron base, 1-based (SQANTI3: sj.endpos)
        # Chromosome presence is validated up front by the caller, and
        # start coordinates are clamped to 0, so fa.fetch does not raise
        # here — a genuine fetch failure is left to propagate (fail loud)
        # rather than silently blanking the RTS column.
        if strand == "+":
            # 3' end of 5' exon: cnt bp ending at donor - 1
            exon_start_0b = donor - cnt + wiggle - 1
            exon_end_0b = exon_start_0b + cnt
            seq_exon = fa.fetch(chrom, max(0, exon_start_0b), exon_end_0b)
            # 3' end of intron: cnt bp ending at acceptor
            intron_start_0b = acceptor - cnt + wiggle
            intron_end_0b = intron_start_0b + cnt
            seq_intron = fa.fetch(chrom, max(0, intron_start_0b), intron_end_0b)
        else:
            # - strand: 5' end of the transcript is at higher genomic
            # coords. SQANTI3 fetches the raw genomic sequence and
            # reverse-complements each window so both sequences are in
            # 5'→3' orientation.
            # Intron side (acceptor in transcription → near genomic start):
            intron_start_0b = donor - wiggle - 1
            seq_intron_raw = fa.fetch(
                chrom, max(0, intron_start_0b), intron_start_0b + cnt,
            )
            seq_intron = _reverse_complement(seq_intron_raw)
            # Exon side (donor in transcription → near genomic end):
            exon_start_0b = acceptor - wiggle
            seq_exon_raw = fa.fetch(
                chrom, max(0, exon_start_0b), exon_start_0b + cnt,
            )
            seq_exon = _reverse_complement(seq_exon_raw)

        seq_exon = seq_exon.upper()
        seq_intron = seq_intron.upper()

        if len(seq_exon) > 0 and len(seq_intron) > 0:
            if _check_repeat_pat(seq_exon, seq_intron, min_match, allow_mismatch):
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
    strand = info["strand"]
    chrom = info["chrom"]
    # Chromosome presence is validated up front by the caller; a genuine
    # fetch failure propagates rather than being silently read as "no A".
    if strand == "+":
        seq = fa.fetch(chrom, info["tx_end"], info["tx_end"] + window)
    else:
        seq = fa.fetch(
            chrom, max(0, info["tx_start"] - window - 1), info["tx_start"] - 1,
        )
        seq = seq.translate(_RC)[::-1]
    seq = seq.upper()
    return seq.count("A") >= a_run
