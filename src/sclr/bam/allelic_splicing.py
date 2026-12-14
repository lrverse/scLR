"""Single-molecule allele-linked splicing tests and targeted phased junction counting."""

from __future__ import annotations

import multiprocessing as mp
import os
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import chi2, fisher_exact

from sclr._resolvers import read_uns_payload, write_uns_payload
from sclr._stats._testing import bh_fdr
from sclr.bam._blocks import aligned_blocks
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._variants import NormalizedVariant, call_variants_on_read, load_variants, normalize_allele

__all__ = ["allelic_splicing", "count_allelic_junctions"]

_RESULT_COLS = [
    "pair_id", "variant_id", "gene_id", "chrom", "pos", "ref", "alt", "strand",
    "junction_start", "junction_end", "junction",
    "ref_inc", "ref_exc", "alt_inc", "alt_exc", "ref_mol", "alt_mol",
    "share_ref", "share_alt", "delta_share", "odds_ratio", "p_value", "p_adj", "near_snp",
]
_COUNT_COLS = ["pair_id", "cell", "ref_inc", "ref_exc", "alt_inc", "alt_exc"]
_CLUSTER_GAP_BP = 10_000
_CLUSTER_MAX_VARS = 15


@dataclass(frozen=True, slots=True)
class _LocusSpec:
    variant_id: str
    gene_id: str
    chrom: str
    pos: int
    ref: str
    alt: str
    strand: str
    norm: NormalizedVariant
    # Optional target junctions for count_allelic_junctions: [(pair_id, j_start, j_end)]
    target_junctions: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class _UniqueVariantSpec:
    chrom: str
    pos: int
    ref: str
    alt: str
    strand: str
    norm: NormalizedVariant
    # All (variant_id, gene_id) entries sharing this exact (chrom, pos, ref, alt, strand).
    gene_entries: tuple[tuple[str, str], ...]
    target_junctions: tuple[tuple[str, int, int], ...] = ()


@dataclass(slots=True)
class _SpanIndex:
    """Sorted molecule-span index supporting exact O(log N) count of ``lo < js and hi > je``."""

    lo_s: np.ndarray
    hi_s: np.ndarray
    w_s: np.ndarray | None
    total: int

    def count_spanning(self, js: int, je: int) -> int:
        if self.total == 0:
            return 0
        k = int(np.searchsorted(self.lo_s, js, side="left"))
        if k == 0:
            return 0
        mask = self.hi_s[:k] > je
        if self.w_s is None:
            return int(np.count_nonzero(mask))
        return int(self.w_s[:k][mask].sum())


def _build_span_index(spans: list[tuple[int, int]]) -> _SpanIndex:
    n = len(spans)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return _SpanIndex(empty, empty, None, 0)
    if n > 256:
        counts = Counter(spans)
        los = np.fromiter((k[0] for k in counts), dtype=np.int64, count=len(counts))
        his = np.fromiter((k[1] for k in counts), dtype=np.int64, count=len(counts))
        ws = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
        order = np.argsort(los, kind="mergesort")
        return _SpanIndex(los[order], his[order], ws[order], n)
    los = np.fromiter((s[0] for s in spans), dtype=np.int64, count=n)
    his = np.fromiter((s[1] for s in spans), dtype=np.int64, count=n)
    order = np.argsort(los, kind="mergesort")
    return _SpanIndex(los[order], his[order], None, n)


@dataclass(slots=True)
class _SplicingScan:
    bc_by_path: dict[str, dict[str, str]]
    cb_tag: str
    ub_tag: str
    min_mapq: int
    min_intron_size: int
    indel_pos_tol: int
    indel_len_tol: int
    cell_to_stratum: dict[str, int] | None


_WORKER_STATE: _SplicingScan | None = None


def _init_worker(state: _SplicingScan) -> None:
    global _WORKER_STATE  # noqa: PLW0603
    _WORKER_STATE = state


def _cmh_test(strata_tables: dict[int, list[int]]) -> tuple[float, float]:
    """Stratified Cochran-Mantel-Haenszel test with clamped continuity correction."""
    num = den = a_sum = e_sum = v_sum = 0.0
    for a, b, c, d in strata_tables.values():
        n = a + b + c + d
        if n <= 1:
            continue
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        if r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
            continue
        num += (a * d) / n
        den += (b * c) / n
        a_sum += a
        e_sum += (r1 * c1) / n
        v_sum += (r1 * r2 * c1 * c2) / (n * n * (n - 1))
    if v_sum <= 0.0:
        return np.nan, 1.0
    diff = max(abs(a_sum - e_sum) - 0.5, 0.0)
    stat = (diff * diff) / v_sum
    odds = (num / den) if den > 0.0 else (np.inf if num > 0.0 else np.nan)
    return float(odds), float(chi2.sf(stat, df=1))


def _dedupe_and_cluster_specs(specs: list[_LocusSpec]) -> list[list[_UniqueVariantSpec]]:
    """Collapse overlapping same-strand gene specs and cluster nearby variants for single-pass BAM fetch."""
    grouped: dict[tuple[str, int, str, str, str], list[_LocusSpec]] = defaultdict(list)
    for sp_ in specs:
        grouped[(sp_.chrom, sp_.pos, sp_.ref, sp_.alt, sp_.strand)].append(sp_)

    by_cs: dict[tuple[str, str], list[_UniqueVariantSpec]] = defaultdict(list)
    for (ch, pos, ref, alt, strand), items in grouped.items():
        first = items[0]
        gene_entries = tuple((it.variant_id, it.gene_id) for it in items)
        targets = tuple(t for it in items for t in it.target_junctions)
        by_cs[(ch, strand)].append(
            _UniqueVariantSpec(
                chrom=ch,
                pos=pos,
                ref=ref,
                alt=alt,
                strand=strand,
                norm=first.norm,
                gene_entries=gene_entries,
                target_junctions=targets,
            )
        )

    clusters: list[list[_UniqueVariantSpec]] = []
    for ulist in by_cs.values():
        ulist.sort(key=lambda u: (u.norm.start0, u.norm.end0, u.ref, u.alt))
        cur: list[_UniqueVariantSpec] = []
        cur_end = -1
        for u in ulist:
            u_end = max(u.norm.end0, u.norm.start0 + 1)
            if cur and (u.norm.start0 - cur_end > _CLUSTER_GAP_BP or len(cur) >= _CLUSTER_MAX_VARS):
                clusters.append(cur)
                cur = []
            cur.append(u)
            cur_end = max(cur_end, u_end)
        if cur:
            clusters.append(cur)
    return clusters


def _pack_cluster_tasks(
    paths: list[str],
    clusters: list[list[_UniqueVariantSpec]],
    extra: tuple = (),
    *,
    max_vars_per_task: int = 20,
) -> list[tuple]:
    """Pack clusters into balanced worker tasks (largest-first for zero straggler tail)."""
    # Group by chrom so each task opens BAMs once for 1 chrom; keep tasks small for load balance.
    by_ch: dict[str, list[list[_UniqueVariantSpec]]] = defaultdict(list)
    for cl in clusters:
        by_ch[cl[0].chrom].append(cl)

    packed: list[tuple[int, list[list[_UniqueVariantSpec]]]] = []
    for ch_clusters in by_ch.values():
        cur_batch: list[list[_UniqueVariantSpec]] = []
        cur_n = 0
        for cl in ch_clusters:
            if cur_batch and cur_n + len(cl) > max_vars_per_task:
                packed.append((cur_n, cur_batch))
                cur_batch = []
                cur_n = 0
            cur_batch.append(cl)
            cur_n += len(cl)
        if cur_batch:
            packed.append((cur_n, cur_batch))

    packed.sort(key=lambda item: -item[0])
    return [(paths, batch, *extra) for _n, batch in packed]


def _collect_cluster_molecules(
    state: _SplicingScan,
    open_bams: list[tuple[object, dict[str, str], dict[str, str | None]]],
    cluster: list[_UniqueVariantSpec],
) -> list[list[tuple[str, int, int, int, frozenset[tuple[int, int]]]]]:
    """Single-pass BAM fetch for all variants in one ``(chrom, strand)`` cluster."""
    n_vars = len(cluster)
    chrom = cluster[0].chrom
    want_reverse = cluster[0].strand == "-"
    pad = max(state.indel_pos_tol, 1) + 1

    # Re-index cluster variants to local 0..n_vars-1 for call_variants_on_read.
    local_vars = [
        NormalizedVariant(
            i, u.norm.chrom, u.norm.start0, u.norm.end0,
            u.norm.ref, u.norm.alt, u.norm.kind, u.norm.is_del, u.norm.indel_len,
        )
        for i, u in enumerate(cluster)
    ]
    v_starts = [v.start0 for v in local_vars]
    v_ends = [max(v.end0, v.start0 + 1) for v in local_vars]
    prefix_max_end: list[int] = []
    m_end = -1
    for e in v_ends:
        m_end = max(m_end, e)
        prefix_max_end.append(m_end)

    fetch_lo = max(0, v_starts[0] - pad)
    fetch_hi = m_end + pad

    best_by_var: list[dict[tuple[str, str], tuple[int, int, int, int, frozenset[tuple[int, int]]]]] = [
        {} for _ in range(n_vars)
    ]

    for bh, bc_map, cmap in open_bams:
        bam_chrom = cmap.get(chrom)
        if bam_chrom is None:
            continue
        for read in bh.af.fetch(bam_chrom, fetch_lo, fetch_hi):
            if read.flag & 0x904 or read.mapping_quality < state.min_mapq:
                continue
            if read.is_reverse != want_reverse:
                continue
            try:
                cb = read.get_tag(state.cb_tag)
                umi = read.get_tag(state.ub_tag)
            except KeyError:
                continue
            if not umi:
                continue
            cell = bc_map.get(cb)
            if cell is None:
                continue

            r_start = read.reference_start
            r_end = read.reference_end
            if r_end is None:
                continue

            if n_vars == 1:
                if r_end <= v_starts[0] - pad or r_start >= v_ends[0] + pad:
                    continue
                sub_vs = local_vars
            else:
                hi = bisect_right(v_starts, r_end + pad)
                if hi == 0:
                    continue
                lo = bisect_left(prefix_max_end, r_start - pad, 0, hi)
                if lo >= hi:
                    continue
                sub_vs = [local_vars[j] for j in range(lo, hi) if v_ends[j] >= r_start - pad]
                if not sub_vs:
                    continue

            calls = call_variants_on_read(
                read, sub_vs, indel_pos_tol=state.indel_pos_tol, indel_len_tol=state.indel_len_tol,
            )
            if not calls:
                continue

            span = r_end - r_start
            key = (cell, umi)
            updates: list[tuple[int, int]] = []
            for j, allele in calls:
                if allele > 1:
                    continue
                prev = best_by_var[j].get(key)
                if prev is None or span > prev[0]:
                    updates.append((j, allele))
            if not updates:
                continue

            raw_blocks = aligned_blocks(read, min_intron_size=state.min_intron_size)
            if not raw_blocks:
                continue
            lo1 = raw_blocks[0][0] + 1
            hi1 = raw_blocks[-1][1]
            introns = frozenset((a[1] + 1, b[0]) for a, b in pairwise(raw_blocks))
            for j, allele in updates:
                best_by_var[j][key] = (span, allele, lo1, hi1, introns)

    return [
        [(cell, allele, lo, hi, introns) for (cell, _umi), (_sp, allele, lo, hi, introns) in best.items()]
        for best in best_by_var
    ]


def _open_chunk_bams(stack: ExitStack, state: _SplicingScan, paths: list[str], chroms: set[str]):
    opened = []
    for path in paths:
        bh = stack.enter_context(open_bam(path, cb_tag=state.cb_tag, ub_tag=state.ub_tag))
        opened.append((bh, state.bc_by_path[path], bh.chrom_map(chroms)))
    return opened


def _test_variant_molecules(
    state: _SplicingScan,
    spec: _UniqueVariantSpec,
    mols: list[tuple[str, int, int, int, frozenset[tuple[int, int]]]],
    min_mol: int,
    min_minor: int,
    near_snp_bp: int,
) -> list[dict]:
    """Exact O(N + J log N) single-molecule allelic splicing tests for one variant."""
    if not mols:
        return []

    v = spec.norm
    v_lo1 = v.start0 + 1
    v_hi1 = max(v.end0, v.start0 + 1)
    rows: list[dict] = []

    if state.cell_to_stratum is None:
        ref_spans: list[tuple[int, int]] = []
        alt_spans: list[tuple[int, int]] = []
        inc_counts: dict[tuple[int, int], list[int]] = {}
        for _cell, allele, lo, hi, introns in mols:
            if allele == 1:
                alt_spans.append((lo, hi))
                for junc in introns:
                    slot = inc_counts.get(junc)
                    if slot is None:
                        inc_counts[junc] = [0, 1]
                    else:
                        slot[1] += 1
            else:
                ref_spans.append((lo, hi))
                for junc in introns:
                    slot = inc_counts.get(junc)
                    if slot is None:
                        inc_counts[junc] = [1, 0]
                    else:
                        slot[0] += 1

        if len(ref_spans) < min_mol or len(alt_spans) < min_mol or not inc_counts:
            return []

        ref_idx = _build_span_index(ref_spans)
        alt_idx = _build_span_index(alt_spans)

        for j_start, j_end in sorted(inc_counts):
            ref_inc, alt_inc = inc_counts[(j_start, j_end)]
            if ref_inc + alt_inc < min_minor:
                continue
            ref_mol = ref_idx.count_spanning(j_start, j_end)
            if ref_mol < min_mol:
                continue
            alt_mol = alt_idx.count_spanning(j_start, j_end)
            if alt_mol < min_mol:
                continue
            ref_exc = ref_mol - ref_inc
            alt_exc = alt_mol - alt_inc
            if ref_exc + alt_exc < min_minor:
                continue
            odds, pval = fisher_exact([[alt_inc, alt_exc], [ref_inc, ref_exc]], alternative="two-sided")
            odds_f, pval_f = float(odds), float(pval)
            share_ref = ref_inc / ref_mol
            share_alt = alt_inc / alt_mol
            dist = min(
                abs(v_lo1 - j_start), abs(v_hi1 - j_start),
                abs(v_lo1 - j_end), abs(v_hi1 - j_end),
            )
            j_str = f"{j_start}-{j_end}"
            near = bool(dist <= near_snp_bp)
            for vid, gid in spec.gene_entries:
                rows.append(
                    {
                        "pair_id": f"{vid}|{gid}|{spec.chrom}:{j_str}:{spec.strand}",
                        "variant_id": vid,
                        "gene_id": gid,
                        "chrom": spec.chrom,
                        "pos": spec.pos,
                        "ref": spec.ref,
                        "alt": spec.alt,
                        "strand": spec.strand,
                        "junction_start": j_start,
                        "junction_end": j_end,
                        "junction": j_str,
                        "ref_inc": ref_inc,
                        "ref_exc": ref_exc,
                        "alt_inc": alt_inc,
                        "alt_exc": alt_exc,
                        "ref_mol": ref_mol,
                        "alt_mol": alt_mol,
                        "share_ref": share_ref,
                        "share_alt": share_alt,
                        "delta_share": share_alt - share_ref,
                        "odds_ratio": odds_f,
                        "p_value": pval_f,
                        "near_snp": near,
                    }
                )
        return rows

    # Stratified CMH path.
    c2s = state.cell_to_stratum
    ref_spans_st: dict[int, list[tuple[int, int]]] = defaultdict(list)
    alt_spans_st: dict[int, list[tuple[int, int]]] = defaultdict(list)
    inc_strata: dict[tuple[int, int], dict[int, list[int]]] = {}
    n_ref_tot = n_alt_tot = 0

    for cell, allele, lo, hi, introns in mols:
        st = c2s[cell]
        if allele == 1:
            n_alt_tot += 1
            alt_spans_st[st].append((lo, hi))
            for junc in introns:
                jmap = inc_strata.get(junc)
                if jmap is None:
                    inc_strata[junc] = {st: [1, 0]}
                else:
                    slot = jmap.get(st)
                    if slot is None:
                        jmap[st] = [1, 0]
                    else:
                        slot[0] += 1
        else:
            n_ref_tot += 1
            ref_spans_st[st].append((lo, hi))
            for junc in introns:
                jmap = inc_strata.get(junc)
                if jmap is None:
                    inc_strata[junc] = {st: [0, 1]}
                else:
                    slot = jmap.get(st)
                    if slot is None:
                        jmap[st] = [0, 1]
                    else:
                        slot[1] += 1

    if n_ref_tot < min_mol or n_alt_tot < min_mol or not inc_strata:
        return []

    all_strata = sorted(set(ref_spans_st) | set(alt_spans_st))
    ref_idx_st = {st: _build_span_index(ref_spans_st.get(st, [])) for st in all_strata}
    alt_idx_st = {st: _build_span_index(alt_spans_st.get(st, [])) for st in all_strata}

    for j_start, j_end in sorted(inc_strata):
        jmap = inc_strata[(j_start, j_end)]
        if min_minor > 0 and sum(s[0] + s[1] for s in jmap.values()) < min_minor:
            continue
        strata_tables: dict[int, list[int]] = {}
        ref_inc = ref_exc = alt_inc = alt_exc = 0
        for st in all_strata:
            r_span = ref_idx_st[st].count_spanning(j_start, j_end)
            a_span = alt_idx_st[st].count_spanning(j_start, j_end)
            if r_span == 0 and a_span == 0:
                continue
            slot = jmap.get(st)
            ai = slot[0] if slot is not None else 0
            ri = slot[1] if slot is not None else 0
            ae = a_span - ai
            re_ = r_span - ri
            strata_tables[st] = [ai, ae, ri, re_]
            alt_inc += ai
            alt_exc += ae
            ref_inc += ri
            ref_exc += re_

        ref_mol = ref_inc + ref_exc
        alt_mol = alt_inc + alt_exc
        if ref_mol < min_mol or alt_mol < min_mol or (ref_exc + alt_exc) < min_minor:
            continue

        odds_f, pval_f = _cmh_test(strata_tables)
        share_ref = ref_inc / ref_mol
        share_alt = alt_inc / alt_mol
        dist = min(
            abs(v_lo1 - j_start), abs(v_hi1 - j_start),
            abs(v_lo1 - j_end), abs(v_hi1 - j_end),
        )
        j_str = f"{j_start}-{j_end}"
        near = bool(dist <= near_snp_bp)
        for vid, gid in spec.gene_entries:
            rows.append(
                {
                    "pair_id": f"{vid}|{gid}|{spec.chrom}:{j_str}:{spec.strand}",
                    "variant_id": vid,
                    "gene_id": gid,
                    "chrom": spec.chrom,
                    "pos": spec.pos,
                    "ref": spec.ref,
                    "alt": spec.alt,
                    "strand": spec.strand,
                    "junction_start": j_start,
                    "junction_end": j_end,
                    "junction": j_str,
                    "ref_inc": ref_inc,
                    "ref_exc": ref_exc,
                    "alt_inc": alt_inc,
                    "alt_exc": alt_exc,
                    "ref_mol": ref_mol,
                    "alt_mol": alt_mol,
                    "share_ref": share_ref,
                    "share_alt": share_alt,
                    "delta_share": share_alt - share_ref,
                    "odds_ratio": odds_f,
                    "p_value": pval_f,
                    "near_snp": near,
                }
            )
    return rows


def _test_batch(task: tuple[list[str], list[list[_UniqueVariantSpec]], int, int, int]) -> list[dict]:
    state = _WORKER_STATE
    assert state is not None
    paths, clusters, min_mol, min_minor, near_snp_bp = task
    rows: list[dict] = []
    chroms = {cl[0].chrom for cl in clusters}
    with ExitStack() as stack:
        opened = _open_chunk_bams(stack, state, paths, chroms)
        for cluster in clusters:
            mols_by_var = _collect_cluster_molecules(state, opened, cluster)
            for spec, mols in zip(cluster, mols_by_var, strict=False):
                if mols:
                    rows.extend(_test_variant_molecules(state, spec, mols, min_mol, min_minor, near_snp_bp))
    return rows


def _count_batch(task: tuple[list[str], list[list[_UniqueVariantSpec]]]) -> list[tuple[str, str, int, int, int, int]]:
    state = _WORKER_STATE
    assert state is not None
    paths, clusters = task
    out: list[tuple[str, str, int, int, int, int]] = []
    chroms = {cl[0].chrom for cl in clusters}
    with ExitStack() as stack:
        opened = _open_chunk_bams(stack, state, paths, chroms)
        for cluster in clusters:
            mols_by_var = _collect_cluster_molecules(state, opened, cluster)
            for spec, mols in zip(cluster, mols_by_var, strict=False):
                if not mols:
                    continue
                for pair_id, j_start, j_end in spec.target_junctions:
                    per_cell: dict[str, list[int]] = {}
                    for cell, allele, lo, hi, introns in mols:
                        if not (lo < j_start and hi > j_end):
                            continue
                        inc = (j_start, j_end) in introns
                        slot = per_cell.get(cell)
                        if slot is None:
                            slot = per_cell[cell] = [0, 0, 0, 0]
                        idx = (2 if inc else 3) if allele == 1 else (0 if inc else 1)
                        slot[idx] += 1
                    for cell, (ri, re_, ai, ae) in per_cell.items():
                        out.append((pair_id, cell, ri, re_, ai, ae))
    return out


def _map_variants_to_genes(
    ldata: LongData,
    var_df: pd.DataFrame,
    norm_vars: list[NormalizedVariant],
) -> list[_LocusSpec]:
    has_gene = "gene_id" in var_df.columns
    has_strand = "strand" in var_df.columns
    if has_gene and has_strand:
        bad = ~var_df["strand"].astype(str).isin(["+", "-"])
        if bad.any():
            msg = f"{int(bad.sum())} variant row(s) have invalid strand (expected '+' or '-')"
            raise ValueError(msg)
        return [
            _LocusSpec(
                variant_id=str(vid),
                gene_id=str(gid),
                chrom=str(ch),
                pos=int(pos),
                ref=str(ref),
                alt=str(alt),
                strand=str(st),
                norm=nv,
            )
            for vid, gid, ch, pos, ref, alt, st, nv in zip(
                var_df.index, var_df["gene_id"], var_df["chrom"], var_df["pos"],
                var_df["ref"], var_df["alt"], var_df["strand"], norm_vars, strict=False,
            )
        ]

    if ldata.catalog is None:
        msg = "ldata.catalog is required to map variants to genes/strands; attach a catalog or supply `gene_id` and `strand` columns"
        raise ValueError(msg)
    cat = ldata.catalog

    if has_gene:
        gids = var_df["gene_id"].astype(str)
        missing = sorted(set(gids) - set(cat.genes.index))
        if missing:
            msg = f"{len(missing)} gene_id(s) in `variants` not found in catalog.genes (e.g. {missing[:3]!r})"
            raise ValueError(msg)
        strands = cat.genes.loc[gids, "strand"].astype(str).to_numpy()
        return [
            _LocusSpec(
                variant_id=str(vid),
                gene_id=str(gid),
                chrom=str(ch),
                pos=int(pos),
                ref=str(ref),
                alt=str(alt),
                strand=str(st),
                norm=nv,
            )
            for vid, gid, ch, pos, ref, alt, st, nv in zip(
                var_df.index, gids, var_df["chrom"], var_df["pos"],
                var_df["ref"], var_df["alt"], strands, norm_vars, strict=False,
            )
        ]

    # Map variants onto overlapping catalog exons (preserving multi-gene strand overlaps).
    exons = cat.exons.join(cat.transcripts[["gene_id"]], on="tx_id")
    exons = exons.join(cat.genes[["strand"]], on="gene_id", rsuffix="_gene")
    strand_col = "strand_gene" if "strand_gene" in exons.columns else "strand"
    by_chrom: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ch, grp in exons.groupby("chrom", sort=False):
        g = grp.sort_values("start")
        by_chrom[str(ch)] = (
            g["start"].to_numpy(dtype=np.int64),
            g["end"].to_numpy(dtype=np.int64),
            g["gene_id"].astype(str).to_numpy(),
            g[strand_col].astype(str).to_numpy(),
        )

    specs: list[_LocusSpec] = []
    for vid, ch, pos, ref, alt, nv in zip(
        var_df.index, var_df["chrom"], var_df["pos"], var_df["ref"], var_df["alt"], norm_vars, strict=False,
    ):
        arrs = by_chrom.get(str(ch))
        if arrs is None:
            continue
        starts, ends, gids_arr, strands_arr = arrs
        pos_i = int(pos)
        hi = bisect_right(starts, pos_i)
        if hi == 0:
            continue
        hit_idx = np.flatnonzero(ends[:hi] >= pos_i)
        seen_genes: set[str] = set()
        for idx in hit_idx:
            gid = str(gids_arr[idx])
            if gid in seen_genes:
                continue
            seen_genes.add(gid)
            st = str(strands_arr[idx])
            if st not in ("+", "-"):
                continue
            specs.append(
                _LocusSpec(
                    variant_id=str(vid),
                    gene_id=gid,
                    chrom=str(ch),
                    pos=pos_i,
                    ref=str(ref),
                    alt=str(alt),
                    strand=st,
                    norm=nv,
                )
            )
    return specs


def _run_pool(state: _SplicingScan, fn, tasks: list, n_jobs: int | None) -> list:
    if not tasks:
        return []
    if n_jobs is None:
        n_jobs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if n_jobs < 1:
        msg = f"n_jobs must be >= 1, got {n_jobs}"
        raise ValueError(msg)
    workers = min(n_jobs, len(tasks))
    if workers <= 1:
        _init_worker(state)
        return [fn(t) for t in tasks]
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(workers, initializer=_init_worker, initargs=(state,)) as pool:
        return list(pool.imap_unordered(fn, tasks, chunksize=1))


def allelic_splicing(  # noqa: PLR0913
    ldata: LongData,
    variants: pd.DataFrame | str | Path,
    *,
    cells: Iterable[str] | None = None,
    strata_cols: Sequence[str] | None = None,
    sample_col: str = "sample_name",
    min_molecules_per_allele: int = 5,
    min_minor_molecules: int = 5,
    near_snp_bp: int = 10,
    min_intron_size: int = 20,
    min_mapq: int = 20,
    indel_pos_tol: int = 4,
    indel_len_tol: int = 1,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    n_jobs: int | None = 1,
    key_added: str = "allelic_splicing",
    write: bool = True,
) -> pd.DataFrame:
    """Test single-molecule linkage between variant alleles and splice junctions.

    For each variant–gene locus, keeps the longest gene-strand read per
    ``(cell, UMI)`` carrying ref or alt (SNV, MNV, or short indel) and tests
    every observed junction strictly on span-matched molecules
    (``lo < junc_start`` and ``hi > junc_end``) via Fisher's exact test or
    stratified Cochran–Mantel–Haenszel (CMH) when ``strata_cols`` is given.

    Parameters
    ----------
    ldata
        Container with BAM provenance (``ldata.bams``) and ``ldata.catalog``
        (required unless ``variants`` supplies both ``gene_id`` and ``strand``).
    variants
        DataFrame with ``chrom``, ``pos``, ``ref``, ``alt`` (optional
        ``gene_id``, ``strand``) or path to a VCF file.
    cells
        Optional subset of ``obs_names`` (e.g. diploid control cells) to test.
    strata_cols
        ``ldata.obs`` columns defining CMH strata (e.g. ``["sample_name", "cell_type"]``);
        ``None`` runs two-sided Fisher's exact test.
    sample_col
        ``ldata.obs`` column naming each cell's BAM.
    min_molecules_per_allele
        Minimum span-matched molecules required on both ref and alt alleles.
    min_minor_molecules
        Minimum pooled span-matched molecules in both inclusion
        (``ref_inc + alt_inc``) and exclusion (``ref_exc + alt_exc``) states.
        Depends only on column marginals (Bourgon et al. independent filtering),
        removing 1–4 read alignment-noise introns and constitutive junctions
        before BH-FDR without biasing Type I error. Set ``0`` to disable.
    near_snp_bp
        Flag junctions within this distance (bp) of the variant as ``near_snp``.
    min_intron_size, min_mapq, indel_pos_tol, indel_len_tol, cb_tag, ub_tag
        Alignment, indel, and tag controls.
    n_jobs
        Worker processes.
    key_added, write
        Persist payload to ``ldata.uns[key_added]``.

    Returns
    -------
    pandas.DataFrame
        Flat-indexed result table with ``p_value``, ``p_adj``, ``share_ref``,
        ``share_alt``, ``delta_share``, ``near_snp``, and molecule counts.
    """
    require_pysam()
    if min_molecules_per_allele < 1:
        msg = f"min_molecules_per_allele must be >= 1, got {min_molecules_per_allele}"
        raise ValueError(msg)
    if min_minor_molecules < 0:
        msg = f"min_minor_molecules must be >= 0, got {min_minor_molecules}"
        raise ValueError(msg)
    var_df, norm_vars, _ = load_variants(variants)
    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=cells)

    cell_to_stratum: dict[str, int] | None = None
    strata_list: list[str] | None = None
    if strata_cols is not None:
        strata_list = [str(c) for c in strata_cols]
        missing_cols = [c for c in strata_list if c not in ldata.obs.columns]
        if missing_cols:
            msg = f"strata_cols column(s) {missing_cols!r} not in ldata.obs"
            raise ValueError(msg)
        sub_obs = ldata.obs.loc[ctx.cells, strata_list]
        codes, _ = pd.factorize(pd.MultiIndex.from_frame(sub_obs.astype(str)))
        cell_to_stratum = dict(zip(ctx.cells, map(int, codes), strict=False))

    specs = _map_variants_to_genes(ldata, var_df, norm_vars)
    clusters = _dedupe_and_cluster_specs(specs)
    tasks = _pack_cluster_tasks(ctx.paths, clusters, (min_molecules_per_allele, min_minor_molecules, near_snp_bp))

    state = _SplicingScan(
        bc_by_path=ctx.bc_by_path,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        min_mapq=min_mapq,
        min_intron_size=min_intron_size,
        indel_pos_tol=indel_pos_tol,
        indel_len_tol=indel_len_tol,
        cell_to_stratum=cell_to_stratum,
    )
    all_rows = [row for part in _run_pool(state, _test_batch, tasks, n_jobs) for row in part]

    if all_rows:
        df = pd.DataFrame(all_rows)
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy(dtype=np.float64))
        df = df[_RESULT_COLS].sort_values(["p_value", "pair_id"], kind="mergesort").reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=_RESULT_COLS)

    for col in ("pair_id", "variant_id", "gene_id", "chrom", "ref", "alt", "strand", "junction"):
        df[col] = df[col].astype(pd.StringDtype())

    if write:
        write_uns_payload(
            ldata,
            key_added,
            params={
                "sample_col": sample_col,
                "strata_cols": strata_list,
                "min_molecules_per_allele": int(min_molecules_per_allele),
                "min_minor_molecules": int(min_minor_molecules),
                "near_snp_bp": int(near_snp_bp),
                "min_intron_size": int(min_intron_size),
                "min_mapq": int(min_mapq),
                "n_cells": int(ctx.n_cells),
            },
            tables={"results": df},
            summary={
                "n_variant_genes": len(specs),
                "n_pairs_tested": len(df),
                "n_sig_fdr_0_05": int((df["p_adj"] < 0.05).sum()) if len(df) else 0,
            },
        )
    return df


def count_allelic_junctions(  # noqa: PLR0913
    ldata: LongData,
    pairs: pd.DataFrame | None = None,
    *,
    cells: Iterable[str] | None = None,
    allelic_key: str = "allelic_splicing",
    fdr_threshold: float = 0.05,
    sample_col: str = "sample_name",
    min_intron_size: int = 20,
    min_mapq: int = 20,
    indel_pos_tol: int = 4,
    indel_len_tol: int = 1,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    n_jobs: int | None = 1,
    key_added: str = "allelic_junction_counts",
    write: bool = True,
) -> pd.DataFrame:
    """Count span-matched allele-phased junction molecules per cell at target pairs.

    Reads target ``(variant, junction)`` pairs from ``pairs`` or from
    ``ldata.uns[allelic_key]["tables"]["results"]`` (filtered to
    ``p_adj < fdr_threshold``) and writes compact per-cell counts to its own
    container-level payload ``ldata.uns[key_added]``.

    Parameters
    ----------
    ldata
        Container with BAM provenance (``ldata.bams``).
    pairs
        Target pair table with ``chrom``, ``pos``, ``ref``, ``alt``, ``strand``,
        ``junction_start``, ``junction_end`` (plus optional ``pair_id``,
        ``variant_id``, ``gene_id``). ``None`` reads ``ldata.uns[allelic_key]``.
    cells
        Optional subset of ``obs_names`` to quantify; ``None`` quantifies all cells.
    allelic_key, fdr_threshold
        Source payload and FDR cutoff used when ``pairs is None``.
    sample_col, min_intron_size, min_mapq, indel_pos_tol, indel_len_tol, cb_tag, ub_tag, n_jobs
        BAM scanning and parallelization controls.
    key_added, write
        Persist payload to ``ldata.uns[key_added]``.

    Returns
    -------
    pandas.DataFrame
        Per-cell counts with ``pair_id``, ``cell``, ``ref_inc``, ``ref_exc``,
        ``alt_inc``, ``alt_exc``.
    """
    require_pysam()
    if pairs is None:
        _, src = read_uns_payload(
            ldata,
            allelic_key,
            modality=None,
            table="results",
            require=True,
            producer="sclr.bam.allelic_splicing",
        )
        pairs_df = src[src["p_adj"] < float(fdr_threshold)].copy()
    else:
        pairs_df = pairs.copy()
        req = ["chrom", "pos", "ref", "alt", "strand", "junction_start", "junction_end"]
        missing = [c for c in req if c not in pairs_df.columns]
        if missing:
            msg = f"`pairs` is missing required column(s): {missing!r}"
            raise ValueError(msg)

    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=cells)

    if pairs_df.empty:
        empty_counts = pd.DataFrame(columns=_COUNT_COLS)
        for col in ("pair_id", "cell"):
            empty_counts[col] = empty_counts[col].astype(pd.StringDtype())
        if write:
            write_uns_payload(
                ldata,
                key_added,
                params={"allelic_key": allelic_key, "fdr_threshold": float(fdr_threshold), "sample_col": sample_col},
                tables={"cell_counts": empty_counts, "pairs": pairs_df.reset_index(drop=True)},
                summary={"n_pairs": 0, "n_cell_rows": 0},
            )
        return empty_counts

    pairs_df = pairs_df.reset_index(drop=True)
    pairs_df["chrom"] = pairs_df["chrom"].astype(str)
    pairs_df["pos"] = pairs_df["pos"].astype(int)
    pairs_df["ref"] = pairs_df["ref"].astype(str).str.upper()
    pairs_df["alt"] = pairs_df["alt"].astype(str).str.upper()
    pairs_df["strand"] = pairs_df["strand"].astype(str)
    pairs_df["junction_start"] = pairs_df["junction_start"].astype(int)
    pairs_df["junction_end"] = pairs_df["junction_end"].astype(int)
    if "variant_id" not in pairs_df.columns:
        pairs_df["variant_id"] = [
            f"{c}:{p}:{r}>{a}"
            for c, p, r, a in zip(pairs_df["chrom"], pairs_df["pos"], pairs_df["ref"], pairs_df["alt"], strict=False)
        ]
    if "gene_id" not in pairs_df.columns:
        pairs_df["gene_id"] = ""
    if "junction" not in pairs_df.columns:
        pairs_df["junction"] = [
            f"{s}-{e}" for s, e in zip(pairs_df["junction_start"], pairs_df["junction_end"], strict=False)
        ]
    if "pair_id" not in pairs_df.columns:
        pairs_df["pair_id"] = [
            f"{vid}|{gid}|{ch}:{js}-{je}:{st}"
            for vid, gid, ch, js, je, st in zip(
                pairs_df["variant_id"], pairs_df["gene_id"], pairs_df["chrom"],
                pairs_df["junction_start"], pairs_df["junction_end"], pairs_df["strand"], strict=False,
            )
        ]

    # Group pairs sharing the same (chrom, pos, ref, alt, strand) and cluster nearby loci.
    grouped: dict[tuple[str, int, str, str, str], list[tuple[str, str, str, int, int]]] = defaultdict(list)
    for row in pairs_df.itertuples(index=False):
        grouped[(row.chrom, int(row.pos), row.ref, row.alt, row.strand)].append(
            (str(row.pair_id), str(row.variant_id), str(row.gene_id), int(row.junction_start), int(row.junction_end))
        )

    specs: list[_LocusSpec] = []
    for (ch, pos, ref, alt, strand), items in grouped.items():
        start0, end0, r_t, a_t, kind, is_del, indel_len = normalize_allele(pos, ref, alt)
        nv = NormalizedVariant(0, ch, start0, end0, r_t, a_t, kind, is_del, indel_len)
        specs.append(
            _LocusSpec(
                variant_id=items[0][1],
                gene_id=items[0][2],
                chrom=ch,
                pos=pos,
                ref=ref,
                alt=alt,
                strand=strand,
                norm=nv,
                target_junctions=tuple((pid, js, je) for pid, _vid, _gid, js, je in items),
            )
        )

    clusters = _dedupe_and_cluster_specs(specs)
    tasks = _pack_cluster_tasks(ctx.paths, clusters)
    state = _SplicingScan(
        bc_by_path=ctx.bc_by_path,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        min_mapq=min_mapq,
        min_intron_size=min_intron_size,
        indel_pos_tol=indel_pos_tol,
        indel_len_tol=indel_len_tol,
        cell_to_stratum=None,
    )
    rows = [row for part in _run_pool(state, _count_batch, tasks, n_jobs) for row in part]
    counts_df = pd.DataFrame(rows, columns=_COUNT_COLS)
    if len(counts_df):
        counts_df = counts_df.sort_values(["pair_id", "cell"], kind="mergesort").reset_index(drop=True)
    counts_df["pair_id"] = counts_df["pair_id"].astype(pd.StringDtype())
    counts_df["cell"] = counts_df["cell"].astype(pd.StringDtype())
    for col in ("ref_inc", "ref_exc", "alt_inc", "alt_exc"):
        counts_df[col] = counts_df[col].astype(np.int32)

    pairs_meta = pairs_df[
        ["pair_id", "variant_id", "gene_id", "chrom", "pos", "ref", "alt", "strand", "junction_start", "junction_end", "junction"]
    ].drop_duplicates("pair_id").reset_index(drop=True)
    for col in ("pair_id", "variant_id", "gene_id", "chrom", "ref", "alt", "strand", "junction"):
        pairs_meta[col] = pairs_meta[col].astype(pd.StringDtype())

    if write:
        write_uns_payload(
            ldata,
            key_added,
            params={
                "allelic_key": None if pairs is not None else allelic_key,
                "fdr_threshold": float(fdr_threshold),
                "sample_col": sample_col,
                "min_intron_size": int(min_intron_size),
                "min_mapq": int(min_mapq),
                "n_cells": int(ctx.n_cells),
            },
            tables={"cell_counts": counts_df, "pairs": pairs_meta},
            summary={
                "n_pairs": len(pairs_meta),
                "n_cell_rows": len(counts_df),
            },
        )
    return counts_df
