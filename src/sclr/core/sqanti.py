"""SQANTI3-style transcript novelty classification.

DESIGN §4.2 / §5. For every transcript in the query catalog, compare
its intron chain against a reference catalog and assign one of:

  - **FSM** (full splice match): same intron chain as some reference
    transcript on the same strand. Subcategories distinguish whether
    the 5'/3' termini match (``reference_match``) or differ
    (``alternative_3end`` / ``alternative_5end`` / ``alternative_both``).
  - **ISM** (incomplete splice match): query intron chain is a
    contiguous sub-chain of some reference transcript on the same
    strand (and the query is contained within the reference span).
    Subcategories: ``5prime_fragment`` / ``3prime_fragment`` /
    ``internal_fragment``.
  - **NIC** (novel in catalog): all donors/acceptors exist somewhere
    in the reference for the host gene, but their combination is new.
  - **NNC** (novel not in catalog): contains at least one
    donor/acceptor not present anywhere in the reference for the
    host gene.
  - **Antisense**: overlaps a reference gene on the opposite strand.
    No same-strand reference gene overlap.
  - **Intergenic**: doesn't overlap any reference gene.
  - **Genomic**: same-strand reference-gene overlap, but no shared
    junctions (e.g. single-exon transcript embedded in a
    multi-exon gene, or a wholly novel transcript model that
    happens to overlap).

Artifact flags
--------------
- ``RTS_stage`` (reverse-transcription switching): requires a FASTA
  to detect repeat motifs across the junction. Left as empty string
  in the catalog-only path; populated only when ``fasta=`` is passed.
- ``intra_priming_flag``: requires FASTA to scan polyA homopolymer
  20 nt downstream of the transcript's 3' end. Same — empty without FASTA.
- ``all_canonical_junctions``: computed from
  ``catalog.junctions["canonical"]`` (the GTF parser fills this from
  motif lookup). Always emitted.

This is a faithful re-implementation of the SQANTI3 categorization
logic, NOT a wrapper around the SQANTI3 binary. The advantage:
zero external dep beyond pandas/numpy; reproducible across systems.
The cost: we don't attempt FASTA-derived RTS / intra-priming detection
without an explicit FASTA arg.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd

from sclr._exceptions import ValidationError


SqantiCategory = Literal[
    "FSM", "ISM", "NIC", "NNC", "Antisense", "Intergenic", "Genomic"
]
SQANTI_CATEGORIES: tuple[SqantiCategory, ...] = (
    "FSM", "ISM", "NIC", "NNC", "Antisense", "Intergenic", "Genomic",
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
        Query :class:`~sclr.core.catalog.TranscriptCatalog` — the one
        whose transcripts get classified.
    reference
        Reference :class:`TranscriptCatalog` (e.g. built from
        GENCODE/Ensembl). Junctions and exons must be populated.
    tss_tolerance, polya_tolerance
        Bp of slack for "termini match" determination in FSM
        subcategorization. Default 50 (SQANTI3 default).
    fasta
        Optional reference FASTA. When supplied, ``RTS_stage`` and
        ``intra_priming_flag`` columns are populated by sequence
        scans. Without FASTA those columns are emitted as empty
        string / False respectively.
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
    The ``coding_potential`` column is a passthrough placeholder —
    SQANTI3 fills it via CPC2 / CPAT. scLR doesn't run those tools.
    We emit ``""`` so the column is present (per DESIGN
    ``VAR_TRANSCRIPT_COLS_EXTENDED`` contract) without faking values.
    """
    if not isinstance(tss_tolerance, int) or tss_tolerance < 0:
        raise ValidationError(
            f"classify_sqanti: tss_tolerance must be ≥ 0 (got {tss_tolerance!r})."
        )
    if not isinstance(polya_tolerance, int) or polya_tolerance < 0:
        raise ValidationError(
            f"classify_sqanti: polya_tolerance must be ≥ 0 (got {polya_tolerance!r})."
        )

    # Build reference indexes ----------------------------------------------
    ref_idx = _build_reference_index(reference)
    query_idx = _build_query_index(catalog)

    # Classify -------------------------------------------------------------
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

    # FASTA-augmented artifact flags --------------------------------------
    if fasta is not None:
        from sclr.bam._pysam import require_pysam

        pysam = require_pysam()
        with pysam.FastaFile(str(fasta)) as fa:
            df["RTS_stage"] = [
                _detect_rts(fa, info=query_idx[tx_id]) for tx_id in df.index
            ]
            df["intra_priming_flag"] = [
                _detect_intra_priming(fa, info=query_idx[tx_id]) for tx_id in df.index
            ]

    # all_canonical_junctions from existing junction data -----------------
    df["all_canonical_junctions"] = [
        _all_canonical(query_idx[tx_id], catalog.junctions)
        for tx_id in df.index
    ]
    df["coding_potential"] = ""  # placeholder; see docstring.

    # Pin column order to the contract.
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

    # Cast the category to Categorical for downstream filters.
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
    """Build lookup tables on the reference catalog for fast classification.

    Indexes:
      - ``intron_chain_to_tx`` :: (chrom, strand, tuple_of_(donor, acceptor)) → list of tx_ids
      - ``gene_overlap`` :: list of (chrom, strand, gene_start, gene_end, gene_id)
        — sorted by chrom then start for binary-search overlap.
      - ``gene_junctions`` :: gene_id → set of (donor, acceptor) tuples
      - ``tx_info`` :: tx_id → {strand, gene_id, tx_start, tx_end, chain}
    """
    # Per-tx intron chains.
    ref_chains: dict[tuple, list[str]] = defaultdict(list)
    tx_info: dict[str, dict] = {}
    exons_by_tx = _exons_by_tx(reference.exons)
    for tx_id, exons in exons_by_tx.items():
        chain, _ = _intron_chain_from_exons(exons)
        strand = str(exons.iloc[0]["strand"])
        chrom = str(exons.iloc[0]["chrom"])
        tx_start = int(exons["start"].min())
        tx_end = int(exons["end"].max())
        gene_id = str(reference.transcripts.loc[tx_id, "gene_id"]) if tx_id in reference.transcripts.index else ""
        ref_chains[(chrom, strand, chain)].append(tx_id)
        tx_info[tx_id] = {
            "strand": strand,
            "chrom": chrom,
            "gene_id": gene_id,
            "tx_start": tx_start,
            "tx_end": tx_end,
            "chain": chain,
        }

    # Per-gene splice-site sets — for NIC vs NNC discrimination.
    # NIC requires every donor AND every acceptor of the query chain to
    # exist (as individual splice sites) somewhere in the gene's
    # reference. Pairing is allowed to be novel — that's the whole
    # point of NIC. So we collect donors and acceptors as separate
    # sets, NOT as pairs.
    gene_donors: dict[str, set[int]] = defaultdict(set)
    gene_acceptors: dict[str, set[int]] = defaultdict(set)
    for info in tx_info.values():
        for donor, acceptor in info["chain"]:
            gene_donors[info["gene_id"]].add(donor)
            gene_acceptors[info["gene_id"]].add(acceptor)

    # Gene-overlap index for Antisense / Intergenic detection.
    gene_overlap: list[tuple] = []
    for gid, row in reference.genes.iterrows():
        gene_overlap.append(
            (str(row["chrom"]), str(row["strand"]),
             int(row["start"]), int(row["end"]), str(gid))
        )
    gene_overlap.sort(key=lambda t: (t[0], t[2]))

    return {
        "ref_chains": dict(ref_chains),
        "gene_donors": dict(gene_donors),
        "gene_acceptors": dict(gene_acceptors),
        "gene_overlap": gene_overlap,
        "tx_info": tx_info,
    }


def _build_query_index(catalog) -> dict[str, dict]:
    """One pass over the query catalog: per-tx exons, intron chain, span."""
    exons_by_tx = _exons_by_tx(catalog.exons)
    out: dict[str, dict] = {}
    for tx_id in catalog.transcripts.index.astype(str):
        if tx_id not in exons_by_tx:
            raise ValidationError(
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
        }
    return out


def _exons_by_tx(exons_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if exons_df is None or exons_df.empty:
        return {}
    return {
        str(k): v.sort_values("start", kind="stable")
        for k, v in exons_df.groupby("tx_id", sort=False)
    }


def _intron_chain_from_exons(exons: pd.DataFrame) -> tuple[tuple[tuple[int, int], ...], list[str]]:
    """Return ((donor, acceptor), ...) intron chain in genomic order.

    For a single-exon transcript the chain is empty. The chain is
    indifferent to strand (donor and acceptor are simply the two
    coordinates of each intron in genomic order — SQANTI3 compares
    chains within-strand only).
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
    """Assign one transcript its SQANTI3 category."""
    chrom = tx_info["chrom"]
    strand = tx_info["strand"]
    chain = tx_info["chain"]

    overlaps = _overlapping_ref_genes(
        chrom=chrom, start=tx_info["tx_start"], end=tx_info["tx_end"],
        gene_overlap=ref_idx["gene_overlap"],
    )

    same_strand_genes = [g for g in overlaps if g[1] == strand]
    opp_strand_genes = [g for g in overlaps if g[1] != strand]

    # ---- FSM / ISM (chain comparison) ----
    if chain:
        key = (chrom, strand, chain)
        if key in ref_idx["ref_chains"]:
            ref_tx_ids = ref_idx["ref_chains"][key]
            # FSM: subcategory by TSS / polyA match within tolerance.
            ref_tx_id, subcat = _fsm_subcategory(
                query=tx_info,
                ref_tx_ids=ref_tx_ids,
                ref_tx_info=ref_idx["tx_info"],
                tss_tolerance=tss_tolerance,
                polya_tolerance=polya_tolerance,
            )
            return {
                "tx_id": tx_id,
                "sqanti_category": "FSM",
                "sqanti_subcategory": subcat,
                "reference_tx_id": ref_tx_id,
            }
        # Look for ISM: query chain is a contiguous sub-chain of some ref.
        ism_match = _find_ism_match(
            query_chain=chain,
            chrom=chrom, strand=strand,
            ref_chains=ref_idx["ref_chains"],
            ref_tx_info=ref_idx["tx_info"],
            query_span=(tx_info["tx_start"], tx_info["tx_end"]),
        )
        if ism_match is not None:
            ref_tx_id, subcat = ism_match
            return {
                "tx_id": tx_id,
                "sqanti_category": "ISM",
                "sqanti_subcategory": subcat,
                "reference_tx_id": ref_tx_id,
            }

        # ---- NIC / NNC ----
        # NIC = every donor AND every acceptor individually appears
        # somewhere in the reference for an overlapping same-strand gene
        # (the pairing can be novel). NNC = at least one donor or acceptor
        # is itself novel.
        known_donors: set[int] = set()
        known_acceptors: set[int] = set()
        for g in same_strand_genes:
            gid = g[4]
            known_donors |= ref_idx["gene_donors"].get(gid, set())
            known_acceptors |= ref_idx["gene_acceptors"].get(gid, set())
        if (
            known_donors
            and known_acceptors
            and all(d in known_donors and a in known_acceptors for d, a in chain)
        ):
            return {
                "tx_id": tx_id,
                "sqanti_category": "NIC",
                "sqanti_subcategory": "",
                "reference_tx_id": "",
            }
        if same_strand_genes:
            return {
                "tx_id": tx_id,
                "sqanti_category": "NNC",
                "sqanti_subcategory": "",
                "reference_tx_id": "",
            }
        # Multi-exon transcript with no same-strand overlap → antisense/intergenic.

    # ---- Single-exon or no-overlap: handle by gene-level overlap ----
    if same_strand_genes:
        # Same-strand reference gene overlap but no chain match (or no
        # introns at all) → Genomic.
        # (A single-exon query overlapping a single-exon ref of the same
        # gene WOULD count as FSM by SQANTI3's "monoexonic match" rule;
        # we treat any single-exon overlap with a same-strand gene as
        # FSM only when the query's span is contained within a
        # single-exon ref tx.)
        if not chain:
            mono_match = _find_monoexonic_fsm(
                query_span=(tx_info["tx_start"], tx_info["tx_end"]),
                chrom=chrom, strand=strand,
                ref_chains=ref_idx["ref_chains"],
                ref_tx_info=ref_idx["tx_info"],
                tss_tolerance=tss_tolerance,
                polya_tolerance=polya_tolerance,
            )
            if mono_match is not None:
                ref_tx_id, subcat = mono_match
                return {
                    "tx_id": tx_id,
                    "sqanti_category": "FSM",
                    "sqanti_subcategory": subcat,
                    "reference_tx_id": ref_tx_id,
                }
        return {
            "tx_id": tx_id,
            "sqanti_category": "Genomic",
            "sqanti_subcategory": "",
            "reference_tx_id": "",
        }
    if opp_strand_genes:
        return {
            "tx_id": tx_id,
            "sqanti_category": "Antisense",
            "sqanti_subcategory": "",
            "reference_tx_id": "",
        }
    return {
        "tx_id": tx_id,
        "sqanti_category": "Intergenic",
        "sqanti_subcategory": "",
        "reference_tx_id": "",
    }


def _overlapping_ref_genes(
    *, chrom: str, start: int, end: int,
    gene_overlap: list[tuple],
) -> list[tuple]:
    """Find reference genes that overlap ``[start, end]`` on ``chrom``.

    Linear scan filtered by chrom — fine up to ~1k genes; for full
    GENCODE (~60k) this is still O(n) but ran ~ms on test data.
    Indexed-interval search via a tree could be future work if a
    profiler flags it.
    """
    out = []
    for ch, strand, gs, ge, gid in gene_overlap:
        if ch != chrom:
            continue
        if ge < start or gs > end:
            continue
        out.append((ch, strand, gs, ge, gid))
    return out


def _fsm_subcategory(
    *,
    query: dict,
    ref_tx_ids: list[str],
    ref_tx_info: dict,
    tss_tolerance: int,
    polya_tolerance: int,
) -> tuple[str, str]:
    """Pick the best-matching reference tx and label the FSM subcategory."""
    best_tx = None
    best_subcat = "alternative_both"
    best_distance = None
    strand = query["strand"]
    q_start, q_end = query["tx_start"], query["tx_end"]
    for r_id in ref_tx_ids:
        r = ref_tx_info[r_id]
        r_start, r_end = r["tx_start"], r["tx_end"]
        if strand == "+":
            tss_off = abs(q_start - r_start)
            polya_off = abs(q_end - r_end)
        else:
            tss_off = abs(q_end - r_end)
            polya_off = abs(q_start - r_start)
        if tss_off <= tss_tolerance and polya_off <= polya_tolerance:
            subcat = "reference_match"
        elif tss_off <= tss_tolerance:
            subcat = "alternative_3end"
        elif polya_off <= polya_tolerance:
            subcat = "alternative_5end"
        else:
            subcat = "alternative_both"
        d = tss_off + polya_off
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
    ref_chains: dict,
    ref_tx_info: dict,
    query_span: tuple[int, int],
) -> tuple[str, str] | None:
    """Is ``query_chain`` a strict contiguous sub-chain of some ref chain?

    Returns ``(ref_tx_id, subcategory)`` or None. Subcategory ∈
    {``5prime_fragment``, ``3prime_fragment``, ``internal_fragment``}
    depending on whether the sub-chain starts at the ref's 5' end,
    ends at the ref's 3' end, or sits internally.
    """
    q_start, q_end = query_span
    L = len(query_chain)
    for (rchrom, rstrand, rchain), tx_ids in ref_chains.items():
        if rchrom != chrom or rstrand != strand:
            continue
        if len(rchain) <= L:
            continue
        # Find query as a contiguous sub-chain of rchain.
        for offset in range(len(rchain) - L + 1):
            if rchain[offset : offset + L] != query_chain:
                continue
            ref_tx_id = tx_ids[0]
            r = ref_tx_info[ref_tx_id]
            # The query must be CONTAINED within the ref span; otherwise
            # it's not a fragment, it's a different shape.
            if q_start < r["tx_start"] or q_end > r["tx_end"]:
                continue
            is_5p = (offset == 0)
            is_3p = (offset + L == len(rchain))
            if strand == "+":
                if is_5p:
                    subcat = "3prime_fragment"  # share 5' chain → missing 3'
                elif is_3p:
                    subcat = "5prime_fragment"
                else:
                    subcat = "internal_fragment"
            else:
                # On - strand, "5' end of mRNA" is the right (genomic-end)
                # side; flip 5p/3p labels accordingly.
                if is_5p:
                    subcat = "5prime_fragment"
                elif is_3p:
                    subcat = "3prime_fragment"
                else:
                    subcat = "internal_fragment"
            return ref_tx_id, subcat
    return None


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
    """Single-exon query: match against single-exon reference txs by span."""
    q_start, q_end = query_span
    for (rchrom, rstrand, rchain), tx_ids in ref_chains.items():
        if rchrom != chrom or rstrand != strand:
            continue
        if rchain:  # not single-exon
            continue
        for ref_tx_id in tx_ids:
            r = ref_tx_info[ref_tx_id]
            if strand == "+":
                tss_off = abs(q_start - r["tx_start"])
                polya_off = abs(q_end - r["tx_end"])
            else:
                tss_off = abs(q_end - r["tx_end"])
                polya_off = abs(q_start - r["tx_start"])
            if tss_off <= tss_tolerance and polya_off <= polya_tolerance:
                return ref_tx_id, "reference_match"
            if tss_off <= tss_tolerance:
                return ref_tx_id, "alternative_3end"
            if polya_off <= polya_tolerance:
                return ref_tx_id, "alternative_5end"
    return None


# ---------------------------------------------------------------------------
# Canonical-junction flag
# ---------------------------------------------------------------------------


def _all_canonical(info: dict, junctions_df: pd.DataFrame) -> bool:
    """True iff every junction used by the transcript has ``canonical=True``."""
    junc_ids = info.get("junction_ids") or []
    if not junc_ids:
        return True  # single-exon — vacuously canonical
    if "canonical" not in junctions_df.columns:
        return False
    canonical_map = junctions_df["canonical"].astype(bool)
    for jid in junc_ids:
        if jid in canonical_map.index:
            if not bool(canonical_map.loc[jid]):
                return False
        else:
            # Junction not in catalog → can't verify → conservative False.
            return False
    return True


# ---------------------------------------------------------------------------
# FASTA-augmented artifact detection
# ---------------------------------------------------------------------------


_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _detect_rts(fa, *, info: dict, repeat_min: int = 8) -> str:
    """Detect reverse-transcription switching artifacts at intron boundaries.

    SQANTI3's RTS_stage flags a junction whose donor and acceptor share
    a short tandem repeat (template switching during reverse transcription).
    We scan for ``repeat_min`` bp of perfect identity on both sides of
    the junction. Returns ``"TRUE"`` (any junction flagged), ``"FALSE"``
    (none flagged), or ``""`` if no junctions.
    """
    chain = info.get("chain") or ()
    if not chain:
        return ""
    chrom = info["chrom"]
    for donor, acceptor in chain:
        try:
            up = fa.fetch(chrom, max(0, donor - repeat_min - 1), donor - 1)
            down = fa.fetch(chrom, acceptor, acceptor + repeat_min)
        except (KeyError, ValueError):
            return ""
        if up and down and up.upper() == down.upper() and len(up) >= repeat_min:
            return "TRUE"
    return "FALSE"


def _detect_intra_priming(
    fa, *, info: dict, window: int = 20, a_run: int = 12
) -> bool:
    """Flag intra-priming: ≥``a_run`` A's in the ``window`` bp downstream of the 3' end."""
    strand = info["strand"]
    chrom = info["chrom"]
    try:
        if strand == "+":
            seq = fa.fetch(chrom, info["tx_end"], info["tx_end"] + window)
        else:
            seq = fa.fetch(chrom, max(0, info["tx_start"] - window - 1), info["tx_start"] - 1)
            seq = seq.translate(_RC)[::-1]
    except (KeyError, ValueError):
        return False
    seq = seq.upper()
    return ("A" * a_run) in seq
