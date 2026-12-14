"""Long-read IgH constant-region subclass, secreted/membrane 3'-end, and CDR3 profiling."""

from __future__ import annotations

import heapq
import multiprocessing as mp
import os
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
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context

__all__ = ["profile_igh_from_bam"]

_IGH_CONST_RE = re.compile(r"^IGH(M|D|E|A[12]?|G[1-4][A-C]?)$", re.IGNORECASE)
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_KMER_K = 12
_END_TOL = 30
_MIN_DONOR_SHIFT = 50


def _ig_class(name: str) -> str:
    u = name.upper()
    if u.startswith("IGHM"):
        return "IgM"
    if u.startswith("IGHD"):
        return "IgD"
    if u.startswith("IGHE"):
        return "IgE"
    if u.startswith("IGHA"):
        return "IgA"
    if u.startswith("IGHG"):
        return "IgG"
    return "Other"


def _merge_intervals(ivs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted((int(a), int(b)) for a, b in ivs):
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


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


def _require_rapidfuzz():
    try:
        from rapidfuzz import fuzz
    except ImportError as err:
        msg = "profile_igh_from_bam(..., vdj_clones=...) requires rapidfuzz; install with `pip install sclr[immune]`"
        raise ImportError(msg) from err
    return fuzz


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


def _build_igh_models(
    catalog, isotypes: Sequence[str] | None = None,
) -> tuple[dict[str, _IghModel], tuple[str, int, int, str]]:
    """Derive human/mouse IGH constant-region models directly from ``TranscriptCatalog``."""
    genes = catalog.genes
    tx = catalog.transcripts
    exons = catalog.exons
    names = genes["name"].astype(str) if "name" in genes.columns else genes.index.astype(str)

    matched_gids: dict[str, tuple[str, str]] = {}
    for gid, nm in zip(genes.index, names, strict=False):
        if _IGH_CONST_RE.match(nm):
            matched_gids.setdefault(nm.upper(), (nm, str(gid)))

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

    models: dict[str, _IghModel] = {}
    chroms: set[str] = set()
    strands: set[str] = set()

    for orig_name, gid in selected:
        grow = genes.loc[gid]
        chrom = str(grow["chrom"])
        strand = str(grow["strand"])
        chroms.add(chrom)
        strands.add(strand)

        t_sub = tx[tx["gene_id"].astype(str) == gid]
        if t_sub.empty:
            continue
        if "novel" in t_sub.columns:
            ref_mask = ~t_sub["novel"].astype(bool)
            ref_tids = list(t_sub.index[ref_mask]) if ref_mask.any() else list(t_sub.index)
        else:
            ref_tids = list(t_sub.index)
        all_tids = list(t_sub.index)

        e_all = exons[exons["tx_id"].isin(all_tids)]
        if e_all.empty:
            continue

        all_merged = tuple(_merge_intervals(e_all[["start", "end"]].itertuples(index=False, name=None)))

        last_exons: dict[str, tuple[int, int]] = {}
        for tid in ref_tids:
            et = e_all[e_all["tx_id"] == tid]
            if et.empty:
                continue
            row = et.sort_values("start", ascending=True).iloc[0] if strand == "-" else et.sort_values("end", ascending=False).iloc[0]
            last_exons[str(tid)] = (int(row["start"]), int(row["end"]))

        if not last_exons:
            continue

        if strand == "-":
            sec_tid = max(last_exons, key=lambda t: last_exons[t][0])
            sec_start, sec_end = last_exons[sec_tid]
            sec_3p = sec_start
            mem_tids: list[str] = []
            donors: list[int] = []
            for tid in all_tids:
                et = e_all[e_all["tx_id"] == tid]
                hit = et[(et["end"] - sec_end).abs() <= 5]
                if len(hit) == 1:
                    h_start = int(hit["start"].iloc[0])
                    if h_start >= sec_start + _MIN_DONOR_SHIFT and (et["end"] < h_start).any():
                        mem_tids.append(str(tid))
                        donors.append(h_start)
            if mem_tids:
                donor = int(pd.Series(donors).mode().iloc[0])
                mem_ex = e_all[e_all["tx_id"].isin(mem_tids)]
                m_exons = tuple(_merge_intervals(mem_ex.loc[mem_ex["end"] < donor, ["start", "end"]].itertuples(index=False, name=None)))
                sec_tail = ((sec_start, donor - 1),) if donor > sec_start else ()
                arch = "internal_donor"
            else:
                downstream_tids = [
                    str(tid) for tid in all_tids
                    if (e_all.loc[e_all["tx_id"] == tid, "start"].min() < sec_start - _MIN_DONOR_SHIFT)
                    and not ((e_all.loc[e_all["tx_id"] == tid, "start"] <= sec_end) & (e_all.loc[e_all["tx_id"] == tid, "end"] >= sec_start)).any()
                ]
                if downstream_tids:
                    mem_ex = e_all[e_all["tx_id"].isin(downstream_tids)]
                    m_exons = tuple(_merge_intervals(mem_ex.loc[mem_ex["end"] < sec_start, ["start", "end"]].itertuples(index=False, name=None)))
                    sec_tail = ((sec_start, sec_end),)
                    donor = None
                    arch = "separate_exon"
                else:
                    m_exons, sec_tail, donor, arch = (), (), None, "single"
        else:
            sec_tid = min(last_exons, key=lambda t: last_exons[t][1])
            sec_start, sec_end = last_exons[sec_tid]
            sec_3p = sec_end
            mem_tids = []
            donors = []
            for tid in all_tids:
                et = e_all[e_all["tx_id"] == tid]
                hit = et[(et["start"] - sec_start).abs() <= 5]
                if len(hit) == 1:
                    h_end = int(hit["end"].iloc[0])
                    if h_end <= sec_end - _MIN_DONOR_SHIFT and (et["start"] > h_end).any():
                        mem_tids.append(str(tid))
                        donors.append(h_end)
            if mem_tids:
                donor = int(pd.Series(donors).mode().iloc[0])
                mem_ex = e_all[e_all["tx_id"].isin(mem_tids)]
                m_exons = tuple(_merge_intervals(mem_ex.loc[mem_ex["start"] > donor, ["start", "end"]].itertuples(index=False, name=None)))
                sec_tail = ((donor + 1, sec_end),) if sec_end > donor else ()
                arch = "internal_donor"
            else:
                downstream_tids = [
                    str(tid) for tid in all_tids
                    if (e_all.loc[e_all["tx_id"] == tid, "end"].max() > sec_end + _MIN_DONOR_SHIFT)
                    and not ((e_all.loc[e_all["tx_id"] == tid, "start"] <= sec_end) & (e_all.loc[e_all["tx_id"] == tid, "end"] >= sec_start)).any()
                ]
                if downstream_tids:
                    mem_ex = e_all[e_all["tx_id"].isin(downstream_tids)]
                    m_exons = tuple(_merge_intervals(mem_ex.loc[mem_ex["start"] > sec_end, ["start", "end"]].itertuples(index=False, name=None)))
                    sec_tail = ((sec_start, sec_end),)
                    donor = None
                    arch = "separate_exon"
                else:
                    m_exons, sec_tail, donor, arch = (), (), None, "single"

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
        if m.strand == "-":
            end_near = any(abs((b0 + 1) - m.sec_3p_end) <= _END_TOL for b0, _b1 in blocks_0b)
        else:
            end_near = any(abs(b1 - m.sec_3p_end) <= _END_TOL for _b0, b1 in blocks_0b)
        is_sec = (s_ov >= min_overlap) and end_near
    else:
        is_sec = s_ov >= min_overlap

    if is_mem and not is_sec:
        return best_iso, "membrane"
    if is_sec and not is_mem:
        return best_iso, "secreted"
    return best_iso, "undetermined"


@dataclass(slots=True)
class _IghScanState:
    bc_by_path: dict[str, dict[str, str]]
    cell_to_donor: dict[str, str]
    models: dict[str, _IghModel]
    class_m_exons: dict[str, tuple[tuple[int, int], ...]]
    locus_chrom: str
    locus_strand: str
    c_lo: int
    c_hi: int
    min_overlap: int
    min_mapq: int
    cb_tag: str
    ub_tag: str
    cdr3_window: int
    max_cdr3_per_cell: int | None
    min_match_score: float
    donor_needles: dict[str, dict[str, str]] | None
    donor_kidx: dict[str, tuple[int, dict[str, tuple[str, ...]]]] | None


_IGH_WORKER: _IghScanState | None = None


def _init_igh_worker(state: _IghScanState) -> None:
    global _IGH_WORKER  # noqa: PLW0603
    _IGH_WORKER = state


def _score_cdr3(
    win: str,
    needles: dict[str, str],
    kmer_k: int,
    kidx: dict[str, tuple[str, ...]],
    fuzz,
) -> tuple[str | None, float, float]:
    if not needles or not win:
        return None, float("nan"), float("nan")
    if len(needles) <= 15 or kmer_k < 4:
        candidates = list(needles)
    else:
        hits: dict[str, int] = {}
        kget = kidx.get
        n_end = len(win) - kmer_k + 1
        for i in range(n_end):
            cids = kget(win[i : i + kmer_k])
            if cids is not None:
                for cid in cids:
                    hits[cid] = hits.get(cid, 0) + 1
        candidates = sorted((c for c, h in hits.items() if h >= 2), key=hits.__getitem__, reverse=True)[:5]
        if not candidates:
            return None, float("nan"), float("nan")
    scored = sorted(((float(fuzz.partial_ratio(needles[c], win)), c) for c in candidates), reverse=True)
    best_sc, best_c = scored[0]
    second_sc = scored[1][0] if len(scored) > 1 else float("nan")
    return best_c, best_sc, second_sc


def _scan_igh_chunk(task: tuple[str, int, int]) -> tuple[dict[tuple[str, str], tuple[int, str | None, str]], dict[tuple[str, str], tuple[int, str]]]:
    """Scan reads starting inside ``[chunk_lo, chunk_hi)`` (0-based) for one BAM."""
    state = _IGH_WORKER
    assert state is not None
    bam_path, chunk_lo0, chunk_hi0 = task
    bc_map = state.bc_by_path[bam_path]
    want_reverse = state.locus_strand == "-"
    has_vdj = state.donor_needles is not None
    k_cap = state.max_cdr3_per_cell
    c_lo0 = state.c_lo - 1
    c_hi1 = state.c_hi
    cb_tag, ub_tag = state.cb_tag, state.ub_tag
    min_mapq = state.min_mapq
    min_ov = state.min_overlap
    models = state.models
    class_m = state.class_m_exons
    cdr3_win = state.cdr3_window

    best_const: dict[tuple[str, str], tuple[int, str | None, str]] = {}
    cell_heaps: dict[str, list[tuple[int, str]]] = defaultdict(list)
    cell_in_sketch: dict[str, set[str]] = defaultdict(set)
    cdr3_wins: dict[tuple[str, str], tuple[int, str]] = {}

    with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
        bam_chrom = bh.chrom_map([state.locus_chrom])[state.locus_chrom]
        if bam_chrom is None:
            return best_const, cdr3_wins
        for read in bh.af.fetch(bam_chrom, chunk_lo0, chunk_hi0):
            rstart = read.reference_start
            if rstart < chunk_lo0 or rstart >= chunk_hi0:
                continue
            if read.flag & 0x904 or read.mapping_quality < min_mapq:
                continue
            if read.is_reverse != want_reverse:
                continue
            try:
                cb = read.get_tag(cb_tag)
                umi = read.get_tag(ub_tag)
            except KeyError:
                continue
            if not umi:
                continue
            cell = bc_map.get(cb)
            if cell is None:
                continue

            alen = int(read.query_alignment_length)
            key = (cell, umi)
            prev = best_const.get(key)
            if prev is not None and prev[0] >= alen:
                continue

            rend = read.reference_end
            if rstart < c_hi1 and rend > c_lo0:
                blocks = aligned_blocks(read, min_intron_size=20)
                c_blocks = [(b0, b1) for b0, b1 in blocks if b1 > c_lo0 and b0 < c_hi1]
                if c_blocks:
                    iso, form = _classify_blocks(
                        c_blocks, c_blocks[0][0], c_blocks[-1][1], models, class_m, min_overlap=min_ov,
                    )
                else:
                    iso, form = None, "undetermined"
            else:
                iso, form = None, "undetermined"

            if iso is None and not has_vdj:
                continue
            best_const[key] = (alen, iso, form)

            if has_vdj:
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
                        win = seq[::-1].translate(_COMP)[:cdr3_win] if want_reverse else seq[:cdr3_win]
                        cdr3_wins[key] = (alen, win)

    return best_const, cdr3_wins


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
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    n_jobs: int | None = 1,
    store_molecules: bool = False,
    key_added: str = "igh",
    write: bool = True,
) -> pd.DataFrame:
    """Profile long-read IgH constant subclasses, secreted/membrane 3' ends, and optional CDR3 clones.

    Derives human or mouse IGH constant-region exon models directly from
    ``ldata.catalog``, computes **100% exact un-subsampled** constant subclass
    and secreted/membrane counts per cell, and optionally scores 5' CDR3 clone
    needles via a deterministic CRC32 bottom-k sketch
    (``max_cdr3_molecules_per_cell``) using ``rapidfuzz`` (``sclr[immune]``).

    Returns ``tables["cell_counts"]`` and persists ``{"cell_counts", "cells",
    "models"}`` (plus ``"molecules"`` when ``store_molecules=True``) to
    ``ldata.uns[key_added]``.
    """
    require_pysam()
    if ldata.catalog is None:
        msg = "ldata.catalog is required for sclr.bam.profile_igh_from_bam"
        raise ValueError(msg)
    if max_cdr3_molecules_per_cell is not None and max_cdr3_molecules_per_cell < 1:
        msg = f"max_cdr3_molecules_per_cell must be >= 1 or None, got {max_cdr3_molecules_per_cell}"
        raise ValueError(msg)

    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=cells)
    models, (locus_chrom, c_lo, c_hi, locus_strand) = _build_igh_models(ldata.catalog, isotypes=isotypes)

    class_m_raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for m in models.values():
        class_m_raw[m.ig_class].extend(m.m_exons)
    class_m_exons = {cls: tuple(_merge_intervals(ivs)) for cls, ivs in class_m_raw.items() if ivs}

    donor_needles: dict[str, dict[str, str]] | None = None
    donor_kidx: dict[str, tuple[int, dict[str, tuple[str, ...]]]] | None = None
    cell_to_donor: dict[str, str] = {}
    clone_alias_map: dict[str, str] = {}
    alias_rows: list[tuple[str, str, str]] = []
    fetch_lo, fetch_hi = max(1, c_lo - 2000), c_hi + 2000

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
        vdf["clone_id"] = vdf["clone_id"].astype(str)
        vdf["needle_nt"] = vdf["needle_nt"].astype(str).str.upper()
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
        alias_rows: list[tuple[str, str, str]] = []
        for donor, grp in vdf.groupby("_donor", sort=False):
            needle_to_rep: dict[str, str] = {}
            for cid, nd in zip(grp["clone_id"], grp["needle_nt"], strict=False):
                if not nd:
                    continue
                rep = needle_to_rep.setdefault(nd, cid)
                clone_alias_map[cid] = rep
                alias_rows.append((cid, rep, str(donor)))
                donor_needles[donor][rep] = nd
            needles = donor_needles[donor]
            if needles:
                min_len = min(len(nd) for nd in needles.values())
                k = min(_KMER_K, min_len)
                raw_idx: dict[str, set[str]] = defaultdict(set)
                for cid, nd in needles.items():
                    for i in range(len(nd) - k + 1):
                        raw_idx[nd[i : i + k]].add(cid)
                donor_kidx[donor] = (k, {km: tuple(sorted(cs)) for km, cs in raw_idx.items() if len(cs) <= 20})
            else:
                donor_kidx[donor] = (_KMER_K, {})

        genes = ldata.catalog.genes
        gnames = genes["name"].astype(str) if "name" in genes.columns else genes.index.astype(str)
        igh_genes = genes[(genes["chrom"].astype(str) == locus_chrom) & gnames.str.upper().str.startswith("IGH")]
        if not igh_genes.empty:
            fetch_lo = min(fetch_lo, max(1, int(igh_genes["start"].min()) - 2000))
            fetch_hi = max(fetch_hi, int(igh_genes["end"].max()) + 2000)

    if n_jobs is None:
        n_jobs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if n_jobs < 1:
        msg = f"n_jobs must be >= 1, got {n_jobs}"
        raise ValueError(msg)

    state = _IghScanState(
        bc_by_path=ctx.bc_by_path,
        cell_to_donor=cell_to_donor,
        models=models,
        class_m_exons=class_m_exons,
        locus_chrom=locus_chrom,
        locus_strand=locus_strand,
        c_lo=c_lo,
        c_hi=c_hi,
        min_overlap=min_overlap,
        min_mapq=min_mapq,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        cdr3_window=cdr3_window,
        max_cdr3_per_cell=max_cdr3_molecules_per_cell,
        min_match_score=float(min_match_score),
        donor_needles=dict(donor_needles) if donor_needles is not None else None,
        donor_kidx=donor_kidx,
    )

    n_const_chunks = max(1, (n_jobs * 2) // max(len(ctx.paths), 1)) if n_jobs > 1 else 1
    chunks = _build_locus_chunks(max(0, fetch_lo - 1), fetch_hi, max(0, c_lo - 1), c_hi, n_const_chunks)
    scan_tasks = [(path, lo, hi) for path in ctx.paths for lo, hi in chunks]

    workers = min(n_jobs, max(len(scan_tasks), 1))
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"

    if workers <= 1:
        _init_igh_worker(state)
        chunk_outputs = [_scan_igh_chunk(t) for t in scan_tasks]
    else:
        with mp.get_context(method).Pool(workers, initializer=_init_igh_worker, initargs=(state,)) as pool:
            chunk_outputs = list(pool.map(_scan_igh_chunk, scan_tasks))

    # Merge chunk outputs by (cell, umi), keeping longest alignment across chunks.
    merged_const: dict[tuple[str, str], tuple[int, str | None, str]] = {}
    merged_wins: dict[tuple[str, str], tuple[int, str]] = {}
    for ch_const, ch_wins in chunk_outputs:
        for k, v in ch_const.items():
            prev = merged_const.get(k)
            if prev is None or v[0] > prev[0]:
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
            if workers <= 1:
                _init_igh_worker(state)
                scored_all = _score_cdr3_batch(to_score)
            else:
                batch_n = max(1, (len(to_score) + workers * 4 - 1) // (workers * 4))
                batches = [to_score[i : i + batch_n] for i in range(0, len(to_score), batch_n)]
                with mp.get_context(method).Pool(workers, initializer=_init_igh_worker, initargs=(state,)) as pool:
                    scored_all = [row for part in pool.map(_score_cdr3_batch, batches) for row in part]
            for cell, umi, bc, bs, s2 in scored_all:
                cdr3_scores[(cell, umi)] = (bc, bs, s2)

    # Aggregate directly into compact cell_counts & cells tables (zero multi-million-row DataFrame bloat).
    cc_agg: dict[tuple[str, str | None, str | None, str, str | None], list] = {}
    # cell -> [n_mol, n_sec, n_mem, n_und, Counter(iso), Counter(cls), n_scored, n_matched]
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
        matched_c = best_c if (best_c is not None and best_sc >= min_sc) else None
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

    cell_counts = pd.DataFrame(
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
    )
    cell_counts["n_molecules"] = cell_counts["n_molecules"].astype(np.int32)
    cell_counts["n_cdr3_scored"] = cell_counts["n_cdr3_scored"].astype(np.int32)
    cell_counts["mean_match_score"] = cell_counts["mean_match_score"].astype(np.float32)
    for col in ("cell", "isotype", "ig_class", "form", "matched_clone"):
        cell_counts[col] = cell_counts[col].astype(pd.StringDtype())

    cells_df = pd.DataFrame(
        [
            {
                "cell": cell,
                "n_molecules": cs[0],
                "n_secreted": cs[1],
                "n_membrane": cs[2],
                "n_undetermined": cs[3],
                "dominant_isotype": cs[4].most_common(1)[0][0] if cs[4] else pd.NA,
                "dominant_class": cs[5].most_common(1)[0][0] if cs[5] else pd.NA,
                "n_cdr3_scored": cs[6],
                "n_cdr3_matched": cs[7],
            }
            for cell, cs in cell_agg.items()
        ],
        columns=[
            "cell", "n_molecules", "n_secreted", "n_membrane", "n_undetermined",
            "dominant_isotype", "dominant_class", "n_cdr3_scored", "n_cdr3_matched",
        ],
    )
    for col in ("cell", "dominant_isotype", "dominant_class"):
        cells_df[col] = cells_df[col].astype(pd.StringDtype())

    models_df = pd.DataFrame(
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
    )
    for col in ("isotype", "gene_id", "ig_class", "chrom", "strand", "architecture", "exons", "m_exons"):
        models_df[col] = models_df[col].astype(pd.StringDtype())

    tables: dict[str, pd.DataFrame] = {
        "cell_counts": cell_counts,
        "cells": cells_df,
        "models": models_df,
    }
    if alias_rows:
        alias_df = pd.DataFrame(alias_rows, columns=["clone_id", "canonical_clone", "donor"])
        for col in ("clone_id", "canonical_clone", "donor"):
            alias_df[col] = alias_df[col].astype(pd.StringDtype())
        tables["clone_aliases"] = alias_df
    if mol_rows is not None:
        mol_cols = [
            "cell", "umi", "isotype", "ig_class", "form", "alen",
            "cdr3_scored", "best_clone", "best_score", "second_best_score", "matched_clone",
        ]
        mol_df = pd.DataFrame(mol_rows, columns=mol_cols)
        for col in ("cell", "umi", "isotype", "ig_class", "form", "best_clone", "matched_clone"):
            mol_df[col] = mol_df[col].astype(pd.StringDtype())
        tables["molecules"] = mol_df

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
            },
        )
    return cell_counts
