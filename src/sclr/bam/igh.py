"""Long-read IgH constant-region subclass, secreted/membrane 3'-end, and CDR3 profiling."""

from __future__ import annotations

import heapq
import re
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import write_uns_payload
from sclr.bam._blocks import aligned_blocks
from sclr.bam._io import (
    ReadStrand,
    check_read_strand,
    iter_reads,
    merge_intervals,
    open_bam,
    resolve_n_jobs,
    run_bam_pool,
)
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context

__all__ = ["profile_igh_from_bam"]

_IGH_CONST_RE = re.compile(r"^IGH(M|D|E|A[12]?|G[1-4][A-C]?)$", re.IGNORECASE)
_ALT_CONTIG_RE = re.compile(r"(_alt|_random|_fix|^chrUn|^GL|^KI)", re.IGNORECASE)
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_ACGT = frozenset("ACGT")
_KMER_K = 9
_MIN_NEEDLE_LEN = 12
_END_TOL = 30
_MIN_DONOR_SHIFT = 50


def _ig_class(name: str) -> str:
    u = name.upper()
    for prefix, cls in (("IGHM", "IgM"), ("IGHD", "IgD"), ("IGHE", "IgE"), ("IGHA", "IgA"), ("IGHG", "IgG")):
        if u.startswith(prefix):
            return cls
    return "Other"





def _overlap_bases(b0_0b: int, b1_0b: int, ivs_1b: tuple[tuple[int, int], ...]) -> int:
    """Overlap bases between 0-based half-open ``[b0, b1)`` and 1-based inclusive ``ivs_1b``."""
    tot = 0
    for s, e in ivs_1b:
        s0 = s - 1
        lo = b0_0b if b0_0b > s0 else s0
        hi = b1_0b if b1_0b < e else e
        if hi > lo:
            tot += hi - lo
    return tot


def _overlaps_any_0b(b0: int, b1: int, ivs_0b: tuple[tuple[int, int], ...]) -> bool:
    return any(b0 < e and b1 > s for s, e in ivs_0b)


def _require_rapidfuzz():
    try:
        from rapidfuzz import fuzz
    except ImportError as err:
        msg = "profile_igh_from_bam(..., vdj_clones=...) requires rapidfuzz; install with `pip install sclr-python[immune]`"
        raise ImportError(msg) from err
    return fuzz


def _cast_str_cols(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    for col in cols:
        df[col] = df[col].astype(pd.StringDtype())
    return df


def _dominant_key(cnt: Counter[str]) -> object:
    if not cnt:
        return pd.NA
    return min(cnt, key=lambda k: (-cnt[k], k))


@dataclass(frozen=True, slots=True)
class _IghModel:
    isotype: str
    gene_id: str
    ig_class: str
    chrom: str
    strand: str
    architecture: str  # "internal_donor" | "separate_exon" | "single"
    exons: tuple[tuple[int, int], ...]
    min_start0: int
    max_end1: int
    m_exons: tuple[tuple[int, int], ...]
    secretory_tail: tuple[tuple[int, int], ...]
    sec_3p_end: int
    donor_pos: int | None


def _derive_isotype_architecture(
    tx_exons: dict[str, list[tuple[int, int]]],
    ref_tids: list[str],
    all_tids: list[str],
    *,
    is_minus: bool,
) -> tuple[str, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], int, int | None]:
    """Infer secreted vs membrane architecture for one IGH constant gene (strand-agnostic)."""
    # Terminal (3'-most) exon per reference transcript.
    last_exons: dict[str, tuple[int, int]] = {}
    for tid in ref_tids:
        ex = tx_exons.get(tid)
        if not ex:
            continue
        term = min(ex, key=lambda iv: iv[0]) if is_minus else max(ex, key=lambda iv: iv[1])
        last_exons[tid] = term
    if not last_exons:
        return "single", (), (), 0, None

    # Order reference candidates from 5'-most to 3'-most terminal exon so a 3'-truncated
    # reference transcript cannot collapse an entire isotype to "single".
    cand_tids = sorted(
        last_exons,
        key=lambda t: (-last_exons[t][0], -last_exons[t][1]) if is_minus else (last_exons[t][1], last_exons[t][0]),
    )
    fallback_s, fallback_e = last_exons[cand_tids[0]]
    fallback_3p = fallback_s if is_minus else fallback_e

    for sec_tid in cand_tids:
        sec_start, sec_end = last_exons[sec_tid]
        sec_3p = sec_start if is_minus else sec_end
        mem_tids: list[str] = []
        donors: list[int] = []
        for tid in all_tids:
            et = tx_exons.get(tid)
            if not et:
                continue
            if is_minus:
                hits = [s for s, e in et if abs(e - sec_end) <= 5]
                if len(hits) == 1 and hits[0] >= sec_start + _MIN_DONOR_SHIFT and any(e < hits[0] for _s, e in et):
                    mem_tids.append(tid)
                    donors.append(hits[0])
            else:
                hits = [e for s, e in et if abs(s - sec_start) <= 5]
                if len(hits) == 1 and hits[0] <= sec_end - _MIN_DONOR_SHIFT and any(s > hits[0] for s, _e in et):
                    mem_tids.append(tid)
                    donors.append(hits[0])
        if mem_tids:
            donor = int(pd.Series(donors).mode().iloc[0])
            m_ivs = [
                (s, e)
                for tid in mem_tids
                for s, e in tx_exons[tid]
                if (e < donor if is_minus else s > donor)
            ]
            m_exons = tuple(merge_intervals(gap=1, intervals=m_ivs))
            if is_minus:
                sec_tail = ((sec_start, donor - 1),) if donor > sec_start else ()
            else:
                sec_tail = ((donor + 1, sec_end),) if sec_end > donor else ()
            return "internal_donor", m_exons, sec_tail, sec_3p, donor

        # Separate secretory exon (e.g., mouse Ighd): another isoform skips sec_exon entirely into downstream M exons.
        downstream_tids: list[str] = []
        for tid in all_tids:
            et = tx_exons.get(tid)
            if not et:
                continue
            overlaps_sec = any(s <= sec_end and e >= sec_start for s, e in et)
            if overlaps_sec:
                continue
            has_down = (
                min(s for s, _ in et) < sec_start - _MIN_DONOR_SHIFT
                if is_minus
                else max(e for _, e in et) > sec_end + _MIN_DONOR_SHIFT
            )
            if has_down:
                downstream_tids.append(tid)
        if downstream_tids:
            m_ivs = [
                (s, e)
                for tid in downstream_tids
                for s, e in tx_exons[tid]
                if (e < sec_start if is_minus else s > sec_end)
            ]
            return "separate_exon", tuple(merge_intervals(gap=1, intervals=m_ivs)), ((sec_start, sec_end),), sec_3p, None

    return "single", (), (), fallback_3p, None


def _build_igh_models(
    catalog, isotypes: Sequence[str] | None = None,
) -> tuple[dict[str, _IghModel], tuple[str, int, int, str]]:
    """Derive human/mouse IGH constant-region models directly from ``TranscriptCatalog``."""
    genes = catalog.genes
    tx = catalog.transcripts
    names = genes["name"].astype(str) if "name" in genes.columns else genes.index.astype(str)

    # Prefer primary contigs over alt haplotypes when selecting canonical IGH genes.
    candidates: list[tuple[int, str, str]] = []
    for gid, nm, ch in zip(genes.index, names, genes["chrom"].astype(str), strict=True):
        if _IGH_CONST_RE.match(nm):
            is_alt = 1 if _ALT_CONTIG_RE.search(ch) else 0
            candidates.append((is_alt, nm, str(gid)))
    candidates.sort(key=lambda t: t[0])

    matched_gids: dict[str, tuple[str, str]] = {}
    for _is_alt, nm, gid in candidates:
        matched_gids.setdefault(nm.upper(), (nm, gid))

    if isotypes is not None:
        wanted = [str(x) for x in isotypes]
        missing = [x for x in wanted if x.upper() not in matched_gids]
        if missing:
            msg = f"requested IGH isotype(s) {missing!r} not found in ldata.catalog.genes"
            raise ValueError(msg)
        selected = [matched_gids[x.upper()] for x in wanted]
    else:
        selected = list(matched_gids.values())

    if not selected:
        msg = "no IGH constant-region genes (IGHM/IGHD/IGHG*/IGHA*/IGHE) found in ldata.catalog.genes"
        raise ValueError(msg)

    selected_gids = {gid for _, gid in selected}
    tx_sub_all = tx[tx["gene_id"].astype(str).isin(selected_gids)]
    ex_sub_all = catalog.exons_of(tx_sub_all.index)
    exons_by_tx: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for tid, s, e in zip(ex_sub_all["tx_id"].astype(str), ex_sub_all["start"], ex_sub_all["end"], strict=True):
        exons_by_tx[tid].append((int(s), int(e)))

    tx_by_gene = {str(g): grp for g, grp in tx_sub_all.groupby(tx_sub_all["gene_id"].astype(str), sort=False)}

    models: dict[str, _IghModel] = {}
    chroms: set[str] = set()
    strands: set[str] = set()

    for orig_name, gid in selected:
        grow = genes.loc[gid]
        chrom = str(grow["chrom"])
        strand = str(grow["strand"])
        t_sub = tx_by_gene.get(gid)
        if t_sub is None or t_sub.empty:
            continue
        if "novel" in t_sub.columns:
            ref_mask = ~t_sub["novel"].astype(bool)
            ref_tids = [str(t) for t in (t_sub.index[ref_mask] if ref_mask.any() else t_sub.index)]
        else:
            ref_tids = [str(t) for t in t_sub.index]
        all_tids = [str(t) for t in t_sub.index]
        all_ex = [iv for tid in all_tids for iv in exons_by_tx.get(tid, ())]
        if not all_ex:
            continue

        chroms.add(chrom)
        strands.add(strand)
        all_merged = tuple(merge_intervals(gap=1, intervals=all_ex))
        arch, m_exons, sec_tail, sec_3p, donor = _derive_isotype_architecture(
            exons_by_tx, ref_tids, all_tids, is_minus=(strand == "-"),
        )
        models[orig_name] = _IghModel(
            isotype=orig_name,
            gene_id=gid,
            ig_class=_ig_class(orig_name),
            chrom=chrom,
            strand=strand,
            architecture=arch,
            exons=all_merged,
            min_start0=all_merged[0][0] - 1,
            max_end1=all_merged[-1][1],
            m_exons=m_exons,
            secretory_tail=sec_tail,
            sec_3p_end=sec_3p,
            donor_pos=donor,
        )

    if not models:
        msg = "matched IGH constant genes have no exons in ldata.catalog"
        raise ValueError(msg)
    if len(chroms) > 1 or len(strands) > 1:
        msg = f"IGH constant genes span multiple chromosomes/strands ({chroms}, {strands})"
        raise ValueError(msg)

    locus_chrom = next(iter(chroms))
    locus_strand = next(iter(strands))
    c_lo = min(m.min_start0 + 1 for m in models.values())
    c_hi = max(m.max_end1 for m in models.values())
    return models, (locus_chrom, c_lo, c_hi, locus_strand)


def _classify_blocks(
    blocks_0b: list[tuple[int, int]],
    b_min: int,
    b_max: int,
    models: dict[str, _IghModel],
    class_m_exons: dict[str, tuple[tuple[int, int], ...]],
    *,
    min_overlap: int,
) -> tuple[str | None, str]:
    best_iso: str | None = None
    best_bases = 0
    for iso, m in models.items():
        if b_max <= m.min_start0 or b_min >= m.max_end1:
            continue
        ov = 0
        for b0, b1 in blocks_0b:
            ov += _overlap_bases(b0, b1, m.exons)
        if ov > best_bases:
            best_bases = ov
            best_iso = iso
    if best_iso is None or best_bases < min_overlap:
        return None, "undetermined"

    m = models[best_iso]
    if m.architecture == "single":
        return best_iso, "undetermined"

    m_ivs = class_m_exons.get(m.ig_class)
    m_ov = sum(_overlap_bases(b0, b1, m_ivs) for b0, b1 in blocks_0b) if m_ivs else 0
    s_ov = sum(_overlap_bases(b0, b1, m.secretory_tail) for b0, b1 in blocks_0b) if m.secretory_tail else 0

    is_mem = m_ov >= min_overlap
    if m.architecture == "internal_donor":
        # Check the 3'-most aligned block against the annotated secreted 3' end.
        three_p = (blocks_0b[0][0] + 1) if m.strand == "-" else blocks_0b[-1][1]
        is_sec = (s_ov >= min_overlap) and (abs(three_p - m.sec_3p_end) <= _END_TOL)
    else:
        is_sec = s_ov >= min_overlap

    if is_mem and not is_sec:
        return best_iso, "membrane"
    if is_sec and not is_mem:
        return best_iso, "secreted"
    return best_iso, "undetermined"


def _const_rank(iso: str | None, form: str, alen: int) -> tuple[int, int, int]:
    """Prioritize constant-classified reads (and resolved S/M forms) over V-only/undetermined reads."""
    return (1 if iso is not None else 0, 1 if form != "undetermined" else 0, alen)


@dataclass(slots=True)
class _IghScanState:
    bc_by_path: dict[str, dict[str, str]]
    cell_to_donor: dict[str, str]
    models: dict[str, _IghModel]
    class_m_exons: dict[str, tuple[tuple[int, int], ...]]
    igh_gene_ivs0: tuple[tuple[int, int], ...]
    locus_chrom: str
    locus_strand: str
    want_reverse: bool | None
    c_lo: int
    c_hi: int
    min_overlap: int
    min_mapq: int
    cb_tag: str
    ub_tag: str
    cdr3_window: int
    max_cdr3_per_cell: int | None
    donor_needles: dict[str, dict[str, str]] | None
    donor_kidx: dict[str, tuple[int, dict[str, tuple[str, ...]]]] | None


_IGH_WORKER: _IghScanState | None = None


def _init_igh_worker(state: _IghScanState) -> None:
    global _IGH_WORKER  # noqa: PLW0603
    _IGH_WORKER = state


def _cleanup_igh_worker() -> None:
    global _IGH_WORKER  # noqa: PLW0603
    _IGH_WORKER = None


def _score_cdr3(
    win: str,
    needles: dict[str, str],
    kmer_k: int,
    kidx: dict[str, tuple[str, ...]],
    fuzz,
) -> tuple[str | None, float, float]:
    win_len = len(win)
    if not needles or win_len == 0:
        return None, float("nan"), float("nan")
    if len(needles) <= 15 or kmer_k < 4:
        candidates = list(needles)
    else:
        hits: dict[str, int] = {}
        kget = kidx.get
        n_end = win_len - kmer_k + 1
        for i in range(n_end):
            cs = kget(win[i : i + kmer_k])
            if cs is not None:
                for cid in cs:
                    hits[cid] = hits.get(cid, 0) + 1
        if not hits:
            return None, 0.0, float("nan")
        # Require >= 2 k-mer hits for longer needles, >= 1 for shorter (< 30 bp) needles.
        candidates = [cid for cid, h in hits.items() if h >= (1 if len(needles[cid]) < 30 else 2)]
        if not candidates:
            return None, 0.0, float("nan")

    scored: list[tuple[float, str]] = []
    for cid in candidates:
        nd = needles[cid]
        # Guard against rapidfuzz.partial_ratio symmetry when win is shorter than needle.
        if win_len < len(nd):
            continue
        scored.append((float(fuzz.partial_ratio(nd, win)), cid))
    if not scored:
        return None, 0.0, float("nan")
    scored.sort(key=lambda x: (-x[0], x[1]))
    best_sc, best_c = scored[0]
    second_sc = scored[1][0] if len(scored) > 1 else float("nan")
    return best_c, best_sc, second_sc


def _scan_igh_chunk(
    task: tuple[str, int, int],
) -> tuple[dict[tuple[str, str], tuple[int, str | None, str]], dict[tuple[str, str], tuple[int, str]], dict[str, int]]:
    """Scan one genomic chunk of one BAM for constant-region calls and optional 5' CDR3 windows."""
    state = _IGH_WORKER
    assert state is not None
    bam_path, chunk_lo0, chunk_hi0 = task
    bc_map = state.bc_by_path[bam_path]
    want_reverse = state.want_reverse
    revcomp_5p = state.locus_strand == "-"
    has_vdj = state.donor_needles is not None
    k_cap = state.max_cdr3_per_cell
    cdr3_win = state.cdr3_window
    c_lo0, c_hi1 = state.c_lo - 1, state.c_hi
    igh_ivs0 = state.igh_gene_ivs0
    best_const: dict[tuple[str, str], tuple[int, str | None, str]] = {}
    cdr3_wins: dict[tuple[str, str], tuple[int, str]] = {}
    cell_heaps: dict[str, list[tuple[int, str]]] = defaultdict(list)
    cell_in_sketch: dict[str, set[str]] = defaultdict(set)
    metrics: dict[str, int] = defaultdict(int)

    with open_bam(bam_path, cb_tag=state.cb_tag, ub_tag=state.ub_tag) as bh:
        bch = bh.chrom_map([state.locus_chrom])[state.locus_chrom]
        if bch is None:
            return best_const, cdr3_wins, dict(metrics)

        for read, cell, umi in iter_reads(
            bh,
            bam_bc_to_cell=bc_map,
            region=(bch, chunk_lo0, chunk_hi0),
            min_mapq=state.min_mapq,
            want_reverse=want_reverse,
            drop_no_umi=True,
            min_start=chunk_lo0,
            metrics=metrics,
        ):
            rstart = read.reference_start
            rend = read.reference_end

            alen = int(read.query_alignment_length)
            key = (cell, umi)

            iso: str | None = None
            form = "undetermined"
            blocks_0b: list[tuple[int, int]] | None = None
            if rend > c_lo0 and rstart < c_hi1:
                blocks_0b = aligned_blocks(read, min_intron_size=20)
                if blocks_0b:
                    iso, form = _classify_blocks(
                        blocks_0b,
                        blocks_0b[0][0],
                        blocks_0b[-1][1],
                        state.models,
                        state.class_m_exons,
                        min_overlap=state.min_overlap,
                    )

            if iso is None:
                if not has_vdj:
                    continue
                # Exclude non-IGH genes (e.g. FAM30A, ADAM6, Gm*) residing inside the 1-3 Mb IGH locus span.
                if igh_ivs0:
                    if blocks_0b is None:
                        blocks_0b = aligned_blocks(read, min_intron_size=20)
                    if not blocks_0b or not any(_overlaps_any_0b(b0, b1, igh_ivs0) for b0, b1 in blocks_0b):
                        metrics["reads_non_igh"] += 1
                        continue

            metrics["reads_used"] += 1
            prev_c = best_const.get(key)
            if prev_c is None or _const_rank(iso, form, alen) > _const_rank(prev_c[1], prev_c[2], prev_c[0]):
                best_const[key] = (alen, iso, form)

            if has_vdj:
                prev_w = cdr3_wins.get(key)
                if prev_w is not None and alen <= prev_w[0]:
                    continue
                keep_cdr3 = False
                if k_cap is None:
                    keep_cdr3 = True
                else:
                    in_set = cell_in_sketch[cell]
                    if umi in in_set:
                        keep_cdr3 = True
                    else:
                        h = zlib.crc32(umi.encode())
                        heap = cell_heaps[cell]
                        if len(heap) < k_cap:
                            heapq.heappush(heap, (-h, umi))
                            in_set.add(umi)
                            keep_cdr3 = True
                        elif -h > heap[0][0]:
                            _old_neg_h, old_umi = heapq.heapreplace(heap, (-h, umi))
                            in_set.discard(old_umi)
                            cdr3_wins.pop((cell, old_umi), None)
                            in_set.add(umi)
                            keep_cdr3 = True
                if keep_cdr3:
                    seq = read.query_sequence
                    if seq:
                        # Slice before reverse-complementing (~3x less work on full-length reads).
                        win = seq[-cdr3_win:][::-1].translate(_COMP) if revcomp_5p else seq[:cdr3_win]
                        cdr3_wins[key] = (alen, win)

    return best_const, cdr3_wins, dict(metrics)


def _score_cdr3_batch(items: list[tuple[str, str, str]]) -> list[tuple[str, str, str | None, float, float]]:
    """Score a batch of ``(cell, umi, 5p_window)`` in parallel worker processes."""
    state = _IGH_WORKER
    assert state is not None
    assert state.donor_needles is not None
    assert state.donor_kidx is not None
    fuzz = _require_rapidfuzz()
    out: list[tuple[str, str, str | None, float, float]] = []
    for cell, umi, win in items:
        donor = state.cell_to_donor[cell]
        needles = state.donor_needles.get(donor)
        if not needles:
            continue
        kmer_k, kidx = state.donor_kidx[donor]
        bc, bs, s2 = _score_cdr3(win, needles, kmer_k, kidx, fuzz)
        out.append((cell, umi, bc, bs, s2))
    return out


def _build_locus_chunks(fetch_lo0: int, fetch_hi0: int, c_lo0: int, c_hi0: int, n_const_chunks: int) -> list[tuple[int, int]]:
    edges = sorted({
        fetch_lo0,
        fetch_hi0,
        *(int(x) for x in np.linspace(max(fetch_lo0, c_lo0), min(fetch_hi0, c_hi0), max(n_const_chunks, 1) + 1)),
    })
    return [(a, b) for a, b in pairwise(edges) if b > a]


def profile_igh_from_bam(  # noqa: PLR0913
    ldata: LongData,
    *,
    vdj_clones: pd.DataFrame | None = None,
    cells: Iterable[str] | None = None,
    sample_col: str = "sample_name",
    donor_col: str | None = None,
    isotypes: Sequence[str] | None = None,
    min_overlap: int = 30,
    cdr3_window: int = 800,
    min_match_score: float = 90.0,
    max_cdr3_molecules_per_cell: int | None = 500,
    min_mapq: int = 20,
    strand: ReadStrand = "forward",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    n_jobs: int | None = 1,
    store_molecules: bool = False,
    key_added: str = "igh",
    write: bool = True,
) -> pd.DataFrame:
    """Profile long-read IgH constant subclasses, secreted/membrane 3' ends, and optional CDR3 clones.

    Derives human or mouse IGH constant-region exon models directly from
    ``ldata.catalog`` (preferring ``~catalog.transcripts["novel"]`` as
    reference models when an extended annotation attaches a boolean ``novel``
    column, else using all annotated transcripts), computes **100% exact
    un-subsampled** constant subclass
    and secreted/membrane counts per cell, and optionally scores 5' CDR3 clone
    needles via a deterministic CRC32 bottom-k sketch
    (``max_cdr3_molecules_per_cell``) using ``rapidfuzz`` (``sclr-python[immune]``).

    Parameters
    ----------
    ldata
        Container with ``ldata.catalog`` and BAM provenance (``ldata.bams``).
    vdj_clones
        Optional DataFrame with ``clone_id`` and ``needle_nt`` (5'->3' sense
        CDR3/VDJ nucleotide sequence, >= 12 bp ACGT; plus ``donor`` when
        ``donor_col`` is set, and optional ``cells_10x``/``n_cells``/``clone_size``
        to choose canonical alias representatives).
    cells
        Optional subset of ``obs_names`` to scan; ``None`` scans all cells.
    sample_col
        ``ldata.obs`` column naming each cell's sample (BAM).
    donor_col
        Optional ``ldata.obs`` column scoping VDJ clone matching and aliasing
        per donor (prevents cross-donor collisions on 10x ``clonotype1`` IDs).
    isotypes
        Optional subset of IGH constant-region gene symbols to profile.
    min_overlap
        Minimum aligned exonic overlap (bp) for isotype and S/M assignment.
    cdr3_window
        Number of 5' transcript bases extracted for CDR3 fuzzy matching.
    min_match_score
        Minimum ``rapidfuzz.fuzz.partial_ratio`` score (0–100) required for a
        clone match (exact ties between top two clones are left unmatched).
    max_cdr3_molecules_per_cell
        Per-cell deterministic CRC32 bottom-k cap on CDR3 scoring (``None``
        scores every molecule); constant-region counts are never subsampled.
    min_mapq
        Minimum mapping quality floor.
    strand
        Read orientation relative to the IGH locus strand: ``"forward"``,
        ``"reverse"``, or ``None``.
    cb_tag, ub_tag
        SAM tags carrying the cell barcode and UMI.
    n_jobs
        Worker processes (``1`` runs in-process; ``None`` uses available CPUs).
    store_molecules
        When ``True``, persist the per-molecule table under
        ``uns[key_added]["tables"]["molecules"]`` (needed to re-threshold
        ``min_match_score`` in :func:`sclr.tl.call_igh_clones`).
    key_added, write
        Persist payload to ``ldata.uns[key_added]``.

    Returns
    -------
    pandas.DataFrame
        Aggregated ``cell_counts`` table with columns ``cell``, ``isotype``,
        ``ig_class``, ``form``, ``matched_clone``, ``n_molecules``,
        ``n_cdr3_scored``, and ``mean_match_score``.
    """
    require_pysam()
    check_read_strand(strand)
    if ldata.catalog is None:
        msg = "ldata.catalog is required for sclr.bam.profile_igh_from_bam"
        raise ValueError(msg)
    if min_overlap < 1 or cdr3_window < 1 or min_mapq < 0:
        msg = f"invalid thresholds: min_overlap={min_overlap}, cdr3_window={cdr3_window}, min_mapq={min_mapq}"
        raise ValueError(msg)
    if max_cdr3_molecules_per_cell is not None and max_cdr3_molecules_per_cell < 1:
        msg = f"max_cdr3_molecules_per_cell must be >= 1 or None, got {max_cdr3_molecules_per_cell}"
        raise ValueError(msg)

    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=cells)
    for path in ctx.paths:
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True):
            pass

    models, (locus_chrom, c_lo, c_hi, locus_strand) = _build_igh_models(ldata.catalog, isotypes=isotypes)

    class_m_raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for m in models.values():
        class_m_raw[m.ig_class].extend(m.m_exons)
    class_m_exons = {cls: tuple(merge_intervals(gap=1, intervals=ivs)) for cls, ivs in class_m_raw.items() if ivs}

    donor_needles: dict[str, dict[str, str]] | None = None
    donor_kidx: dict[str, tuple[int, dict[str, tuple[str, ...]]]] | None = None
    cell_to_donor: dict[str, str] = {}
    clone_alias_map: dict[tuple[str, str], str] = {}
    alias_rows: list[tuple[str, str, str]] = []
    fetch_lo, fetch_hi = max(1, c_lo - 2000), c_hi + 2000
    igh_gene_ivs0: tuple[tuple[int, int], ...] = ()

    if vdj_clones is not None:
        _require_rapidfuzz()
        if vdj_clones.empty:
            msg = "`vdj_clones` is empty"
            raise ValueError(msg)
        req_cols = ["clone_id", "needle_nt"]
        if donor_col is not None:
            if donor_col not in ldata.obs.columns:
                msg = f"donor_col={donor_col!r} not found in ldata.obs"
                raise ValueError(msg)
            req_cols.append("donor")
        missing = [c for c in req_cols if c not in vdj_clones.columns]
        if missing:
            msg = f"`vdj_clones` is missing required column(s) {missing!r}"
            raise ValueError(msg)

        if donor_col is not None:
            cell_to_donor = ldata.obs.loc[ctx.cells, donor_col].astype(str).to_dict()
        else:
            cell_to_donor = dict.fromkeys(ctx.cells, "__all__")

        vdf = vdj_clones.copy()
        valid_nd = (
            vdf["needle_nt"].notna()
            & vdf["clone_id"].notna()
        )
        vdf = vdf.loc[valid_nd].copy()
        vdf["clone_id"] = vdf["clone_id"].astype(str)
        vdf["needle_nt"] = vdf["needle_nt"].astype(str).str.strip().str.upper()
        good_seq = vdf["needle_nt"].map(lambda s: len(s) >= _MIN_NEEDLE_LEN and all(ch in _ACGT for ch in s))
        vdf = vdf.loc[good_seq].copy()
        if vdf.empty:
            msg = f"`vdj_clones` has no valid ACGT needles of length >= {_MIN_NEEDLE_LEN}"
            raise ValueError(msg)

        vdf["_donor"] = vdf["donor"].astype(str) if donor_col is not None else "__all__"
        vdf["_cid_len"] = vdf["clone_id"].str.len()
        size_col = next((c for c in ("cells_10x", "n_cells", "clone_size") if c in vdf.columns), None)
        if size_col is not None:
            vdf["_neg_size"] = -pd.to_numeric(vdf[size_col], errors="coerce").fillna(0)
            vdf = vdf.sort_values(["_neg_size", "_cid_len", "clone_id"], kind="mergesort")
        else:
            vdf = vdf.sort_values(["_cid_len", "clone_id"], kind="mergesort")

        donor_needles = defaultdict(dict)
        donor_kidx = {}
        for donor, grp in vdf.groupby("_donor", sort=False):
            donor_s = str(donor)
            needle_to_rep: dict[str, str] = {}
            seen_cids: set[str] = set()
            for cid, nd in zip(grp["clone_id"], grp["needle_nt"], strict=True):
                if cid in seen_cids:
                    continue
                seen_cids.add(cid)
                rep = needle_to_rep.setdefault(nd, cid)
                clone_alias_map[(donor_s, cid)] = rep
                alias_rows.append((cid, rep, donor_s))
                donor_needles[donor_s].setdefault(rep, nd)
            needles = donor_needles[donor_s]
            if needles:
                k = _KMER_K
                raw_idx: dict[str, set[str]] = defaultdict(set)
                for cid, nd in needles.items():
                    for i in range(len(nd) - k + 1):
                        raw_idx[nd[i : i + k]].add(cid)
                donor_kidx[donor_s] = (k, {km: tuple(sorted(cs)) for km, cs in raw_idx.items() if len(cs) <= 20})
            else:
                donor_kidx[donor_s] = (_KMER_K, {})

        genes = ldata.catalog.genes
        gnames = genes["name"].astype(str) if "name" in genes.columns else genes.index.astype(str)
        igh_genes = genes[(genes["chrom"].astype(str) == locus_chrom) & gnames.str.upper().str.startswith("IGH")]
        if not igh_genes.empty:
            fetch_lo = min(fetch_lo, max(1, int(igh_genes["start"].min()) - 2000))
            fetch_hi = max(fetch_hi, int(igh_genes["end"].max()) + 2000)
            merged_igh = merge_intervals(gap=1, intervals=
                zip(igh_genes["start"].astype(int), igh_genes["end"].astype(int), strict=True)
            )
            igh_gene_ivs0 = tuple((s - 1, e) for s, e in merged_igh)

    want_reverse: bool | None
    if strand is None:
        want_reverse = None
    elif strand == "forward":
        want_reverse = locus_strand == "-"
    else:
        want_reverse = locus_strand == "+"

    n_workers = resolve_n_jobs(n_jobs)
    state = _IghScanState(
        bc_by_path=ctx.bc_by_path,
        cell_to_donor=cell_to_donor,
        models=models,
        class_m_exons=class_m_exons,
        igh_gene_ivs0=igh_gene_ivs0,
        locus_chrom=locus_chrom,
        locus_strand=locus_strand,
        want_reverse=want_reverse,
        c_lo=c_lo,
        c_hi=c_hi,
        min_overlap=min_overlap,
        min_mapq=min_mapq,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        cdr3_window=cdr3_window,
        max_cdr3_per_cell=max_cdr3_molecules_per_cell,
        donor_needles=dict(donor_needles) if donor_needles is not None else None,
        donor_kidx=donor_kidx,
    )

    n_const_chunks = max(1, (n_workers * 2) // max(len(ctx.paths), 1)) if n_workers > 1 else 1
    chunks = _build_locus_chunks(max(0, fetch_lo - 1), fetch_hi, max(0, c_lo - 1), c_hi, n_const_chunks)
    scan_tasks = [(path, lo, hi) for path in ctx.paths for lo, hi in chunks]

    chunk_outputs = run_bam_pool(
        scan_tasks,
        _scan_igh_chunk,
        init_fn=_init_igh_worker,
        init_args=(state,),
        n_jobs=n_workers,
        cleanup_fn=_cleanup_igh_worker,
        ordered=True,
    )

    # Merge chunk outputs by (cell, umi), prioritizing classified constant calls over V-only/undetermined reads.
    merged_const: dict[tuple[str, str], tuple[int, str | None, str]] = {}
    merged_wins: dict[tuple[str, str], tuple[int, str]] = {}
    scan_metrics: dict[str, int] = defaultdict(int)
    for ch_const, ch_wins, ch_metrics in chunk_outputs:
        for mk, mv in ch_metrics.items():
            scan_metrics[mk] += mv
        for k, v in ch_const.items():
            prev = merged_const.get(k)
            if prev is None or _const_rank(v[1], v[2], v[0]) > _const_rank(prev[1], prev[2], prev[0]):
                merged_const[k] = v
        for k, v in ch_wins.items():
            prev = merged_wins.get(k)
            if prev is None or v[0] > prev[0]:
                merged_wins[k] = v

    # Enforce global per-cell bottom-k sketch across merged chunks.
    cdr3_scores: dict[tuple[str, str], tuple[str | None, float, float]] = {}
    if donor_needles is not None and merged_wins:
        if max_cdr3_molecules_per_cell is not None:
            by_cell_umis: dict[str, list[tuple[int, str]]] = defaultdict(list)
            for cell, umi in merged_wins:
                by_cell_umis[cell].append((zlib.crc32(umi.encode()), umi))
            to_score: list[tuple[str, str, str]] = []
            for cell, items in by_cell_umis.items():
                kept = heapq.nsmallest(max_cdr3_molecules_per_cell, items) if len(items) > max_cdr3_molecules_per_cell else items
                for _h, umi in kept:
                    to_score.append((cell, umi, merged_wins[(cell, umi)][1]))
        else:
            to_score = [(cell, umi, win) for (cell, umi), (_al, win) in merged_wins.items()]

        if to_score:
            batch_n = max(1, (len(to_score) + n_workers * 4 - 1) // (n_workers * 4))
            batches = [to_score[i : i + batch_n] for i in range(0, len(to_score), batch_n)]
            scored_parts = run_bam_pool(
                batches,
                _score_cdr3_batch,
                init_fn=_init_igh_worker,
                init_args=(state,),
                n_jobs=n_workers,
                cleanup_fn=_cleanup_igh_worker,
            )
            for part in scored_parts:
                for cell, umi, bc, bs, s2 in part:
                    cdr3_scores[(cell, umi)] = (bc, bs, s2)

    # Aggregate directly into compact cell_counts & cells tables.
    cc_agg: dict[tuple[str, str | None, str | None, str, str | None], list] = {}
    cell_agg: dict[str, list] = {}
    mol_rows: list[tuple] | None = [] if store_molecules else None
    n_total_mols = 0
    n_total_matched = 0
    min_sc = float(min_match_score)

    for (cell, umi), (alen, iso, form) in merged_const.items():
        ig_cls = models[iso].ig_class if iso is not None else None
        sc_hit = cdr3_scores.get((cell, umi))
        if sc_hit is not None:
            scored_flag = True
            best_c, best_sc, second_sc = sc_hit
        else:
            scored_flag = False
            best_c, best_sc, second_sc = None, float("nan"), float("nan")
        # Require strict separation from runner-up on exact score ties.
        is_unique_best = (not np.isfinite(second_sc)) or (best_sc > second_sc)
        matched_c = best_c if (best_c is not None and best_sc >= min_sc and is_unique_best) else None
        if iso is None and matched_c is None:
            continue

        n_total_mols += 1
        if matched_c is not None:
            n_total_matched += 1

        cc_key = (cell, iso, ig_cls, form, matched_c)
        slot = cc_agg.get(cc_key)
        if slot is None:
            slot = cc_agg[cc_key] = [0, 0, 0.0, 0]
        slot[0] += 1
        if scored_flag:
            slot[1] += 1
            if np.isfinite(best_sc):
                slot[2] += best_sc
                slot[3] += 1

        cs = cell_agg.get(cell)
        if cs is None:
            cs = cell_agg[cell] = [0, 0, 0, 0, Counter(), Counter(), 0, 0]
        cs[0] += 1
        if form == "secreted":
            cs[1] += 1
        elif form == "membrane":
            cs[2] += 1
        else:
            cs[3] += 1
        if iso is not None:
            cs[4][iso] += 1
        if ig_cls is not None:
            cs[5][ig_cls] += 1
        if scored_flag:
            cs[6] += 1
        if matched_c is not None:
            cs[7] += 1

        if mol_rows is not None:
            mol_rows.append((cell, umi, iso, ig_cls, form, alen, scored_flag, best_c, best_sc, second_sc, matched_c))

    cell_counts = _cast_str_cols(
        pd.DataFrame(
            [
                {
                    "cell": cell,
                    "isotype": iso if iso is not None else pd.NA,
                    "ig_class": ig_cls if ig_cls is not None else pd.NA,
                    "form": form,
                    "matched_clone": mc if mc is not None else pd.NA,
                    "n_molecules": s[0],
                    "n_cdr3_scored": s[1],
                    "mean_match_score": (s[2] / s[3]) if s[3] > 0 else float("nan"),
                }
                for (cell, iso, ig_cls, form, mc), s in cc_agg.items()
            ],
            columns=["cell", "isotype", "ig_class", "form", "matched_clone", "n_molecules", "n_cdr3_scored", "mean_match_score"],
        ),
        ("cell", "isotype", "ig_class", "form", "matched_clone"),
    )
    cell_counts["n_molecules"] = cell_counts["n_molecules"].astype(np.int32)
    cell_counts["n_cdr3_scored"] = cell_counts["n_cdr3_scored"].astype(np.int32)
    cell_counts["mean_match_score"] = cell_counts["mean_match_score"].astype(np.float32)

    cells_df = _cast_str_cols(
        pd.DataFrame(
            [
                {
                    "cell": cell,
                    "n_molecules": cs[0],
                    "n_secreted": cs[1],
                    "n_membrane": cs[2],
                    "n_undetermined": cs[3],
                    "dominant_isotype": _dominant_key(cs[4]),
                    "dominant_class": _dominant_key(cs[5]),
                    "n_cdr3_scored": cs[6],
                    "n_cdr3_matched": cs[7],
                }
                for cell, cs in cell_agg.items()
            ],
            columns=[
                "cell", "n_molecules", "n_secreted", "n_membrane", "n_undetermined",
                "dominant_isotype", "dominant_class", "n_cdr3_scored", "n_cdr3_matched",
            ],
        ),
        ("cell", "dominant_isotype", "dominant_class"),
    )

    models_df = _cast_str_cols(
        pd.DataFrame(
            [
                {
                    "isotype": m.isotype,
                    "gene_id": m.gene_id,
                    "ig_class": m.ig_class,
                    "chrom": m.chrom,
                    "strand": m.strand,
                    "architecture": m.architecture,
                    "sec_3p_end": int(m.sec_3p_end),
                    "donor_pos": -1 if m.donor_pos is None else int(m.donor_pos),
                    "n_m_exons": len(m.m_exons),
                    "exons": ";".join(f"{a}-{b}" for a, b in m.exons),
                    "m_exons": ";".join(f"{a}-{b}" for a, b in m.m_exons),
                }
                for m in models.values()
            ]
        ),
        ("isotype", "gene_id", "ig_class", "chrom", "strand", "architecture", "exons", "m_exons"),
    )

    tables: dict[str, pd.DataFrame] = {
        "cell_counts": cell_counts,
        "cells": cells_df,
        "models": models_df,
    }
    if alias_rows:
        tables["clone_aliases"] = _cast_str_cols(
            pd.DataFrame(alias_rows, columns=["clone_id", "canonical_clone", "donor"]),
            ("clone_id", "canonical_clone", "donor"),
        )
    if mol_rows is not None:
        mol_cols = [
            "cell", "umi", "isotype", "ig_class", "form", "alen",
            "cdr3_scored", "best_clone", "best_score", "second_best_score", "matched_clone",
        ]
        tables["molecules"] = _cast_str_cols(
            pd.DataFrame(mol_rows, columns=mol_cols),
            ("cell", "umi", "isotype", "ig_class", "form", "best_clone", "matched_clone"),
        )

    if write:
        write_uns_payload(
            ldata,
            key_added,
            params={
                "sample_col": sample_col,
                "donor_col": donor_col,
                "isotypes": list(models.keys()),
                "min_overlap": int(min_overlap),
                "cdr3_window": int(cdr3_window),
                "min_match_score": float(min_match_score),
                "max_cdr3_molecules_per_cell": None if max_cdr3_molecules_per_cell is None else int(max_cdr3_molecules_per_cell),
                "min_mapq": int(min_mapq),
                "strand": strand,
                "store_molecules": bool(store_molecules),
                "has_vdj_clones": vdj_clones is not None,
            },
            tables=tables,
            summary={
                "n_isotypes": len(models),
                "n_cells": len(cells_df),
                "n_molecules": int(n_total_mols),
                "n_cdr3_matched": int(n_total_matched),
                "n_clone_aliases": len(clone_alias_map),
                "metrics": dict(scan_metrics),
            },
        )
    return cell_counts
