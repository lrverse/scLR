"""Single-molecule allele-linked splicing tests and targeted phased junction counting."""

from __future__ import annotations

import atexit
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import chi2, fisher_exact

from sclr._resolvers import read_uns_payload, write_uns_payload
from sclr._stats._testing import bh_fdr
from sclr.bam._blocks import _read_structure
from sclr.bam._io import BamHandle, build_chrom_map, iter_reads, open_bam, run_bam_pool
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._variants import (
    NormalizedVariant,
    _is_symbolic,
    call_variants_on_read,
    load_variants,
    normalize_allele,
)

__all__ = ["allelic_splicing", "count_allelic_junctions"]

_RESULT_COLS = [
    "pair_id", "variant_id", "gene_id", "chrom", "pos", "ref", "alt", "strand",
    "junction_start", "junction_end", "junction",
    "ref_inc", "ref_exc", "alt_inc", "alt_exc", "ref_mol", "alt_mol",
    "share_ref", "share_alt", "delta_share", "odds_ratio", "p_value", "p_adj", "near_snp",
]
_COUNT_COLS = ["pair_id", "cell", "ref_inc", "ref_exc", "alt_inc", "alt_exc"]
_CLUSTER_GAP_BP = 10_000


@dataclass(frozen=True, slots=True)
class _VariantTarget:
    """One unique ``(chrom, pos, ref, alt, strand)`` target with its gene labels and optional target junctions."""

    chrom: str
    pos: int
    ref: str
    alt: str
    strand: str
    norm: NormalizedVariant
    gene_entries: tuple[tuple[str, str], ...]
    target_junctions: tuple[tuple[str, int, int], ...] = ()


@dataclass(slots=True)
class _SpanIndex:
    """Sorted molecule-span index supporting fast exact count of ``lo < js and hi > je``."""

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


@dataclass
class _SplicingScan:
    bc_by_path: dict[str, dict[str, str]]
    cb_tag: str
    ub_tag: str
    min_mapq: int
    min_baseq: int
    min_intron_size: int
    indel_pos_tol: int
    indel_len_tol: int
    cell_to_stratum: dict[str, int] | None
    handles: dict[str, BamHandle] = field(default_factory=dict, repr=False)
    chrom_maps: dict[str, dict[str, str | None]] = field(default_factory=dict, repr=False)

    def open_cached(self, path: str, chrom: str) -> tuple[BamHandle, dict[str, str], str | None]:
        bh = self.handles.get(path)
        if bh is None:
            bh = self.handles[path] = open_bam(path, cb_tag=self.cb_tag, ub_tag=self.ub_tag)
            self.chrom_maps[path] = {}
        cmap = self.chrom_maps[path]
        if chrom not in cmap:
            cmap[chrom] = bh.chrom_map([chrom])[chrom]
        return bh, self.bc_by_path[path], cmap[chrom]

    def close_all(self) -> None:
        for bh in self.handles.values():
            bh.close()
        self.handles.clear()
        self.chrom_maps.clear()


_WORKER_STATE: _SplicingScan | None = None
_ATEXIT_REGISTERED = False


def _cleanup_worker() -> None:
    global _WORKER_STATE  # noqa: PLW0603
    if _WORKER_STATE is not None:
        _WORKER_STATE.close_all()
        _WORKER_STATE = None


def _init_worker(state: _SplicingScan) -> None:
    global _WORKER_STATE, _ATEXIT_REGISTERED  # noqa: PLW0603
    _WORKER_STATE = state
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_worker)
        _ATEXIT_REGISTERED = True


def _cmh_test(strata_tables: dict[int, list[int]]) -> tuple[float, float]:
    """Stratified Cochran-Mantel-Haenszel test with clamped continuity correction.

    Returns ``(nan, nan)`` when no stratum is informative (``v_sum <= 0``).
    """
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
        return np.nan, np.nan
    diff = max(abs(a_sum - e_sum) - 0.5, 0.0)
    stat = (diff * diff) / v_sum
    odds = (num / den) if den > 0.0 else (np.inf if num > 0.0 else np.nan)
    return float(odds), float(chi2.sf(stat, df=1))


def _cluster_targets(targets: list[_VariantTarget]) -> list[list[_VariantTarget]]:
    """Collapse identical ``(chrom, pos, ref, alt, strand)`` targets and cluster by genomic gap."""
    grouped: dict[tuple[str, int, str, str, str], list[_VariantTarget]] = defaultdict(list)
    for t in targets:
        grouped[(t.chrom, t.pos, t.ref, t.alt, t.strand)].append(t)

    by_cs: dict[tuple[str, str], list[_VariantTarget]] = defaultdict(list)
    for (ch, pos, ref, alt, strand), items in grouped.items():
        first = items[0]
        seen_ge: set[tuple[str, str]] = set()
        gene_entries: list[tuple[str, str]] = []
        for it in items:
            for ge in it.gene_entries:
                if ge not in seen_ge:
                    seen_ge.add(ge)
                    gene_entries.append(ge)
        tj = tuple(j for it in items for j in it.target_junctions)
        by_cs[(ch, strand)].append(
            _VariantTarget(
                chrom=ch,
                pos=pos,
                ref=ref,
                alt=alt,
                strand=strand,
                norm=first.norm,
                gene_entries=tuple(gene_entries),
                target_junctions=tj,
            )
        )

    clusters: list[list[_VariantTarget]] = []
    for ulist in by_cs.values():
        ulist.sort(key=lambda u: (u.norm.start0, u.norm.end0, u.ref, u.alt))
        cur: list[_VariantTarget] = []
        cur_end = -1
        for u in ulist:
            u_end = max(u.norm.end0, u.norm.start0 + 1)
            if cur and (u.norm.start0 - cur_end > _CLUSTER_GAP_BP):
                clusters.append(cur)
                cur = []
            cur.append(u)
            cur_end = max(cur_end, u_end)
        if cur:
            clusters.append(cur)
    return clusters


def _pack_cluster_tasks(
    paths: list[str],
    clusters: list[list[_VariantTarget]],
    extra: tuple = (),
    *,
    max_vars_per_task: int = 100,
) -> list[tuple]:
    """Pack clusters into balanced per-chromosome worker tasks (largest-first)."""
    by_ch: dict[str, list[list[_VariantTarget]]] = defaultdict(list)
    for cl in clusters:
        by_ch[cl[0].chrom].append(cl)

    packed: list[tuple[int, list[list[_VariantTarget]]]] = []
    for ch_clusters in by_ch.values():
        cur_batch: list[list[_VariantTarget]] = []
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
    paths: list[str],
    cluster: list[_VariantTarget],
) -> list[list[tuple[str, int, int, int, frozenset[tuple[int, int]]]]]:
    """Single-pass BAM fetch for all variants in one ``(chrom, strand)`` cluster."""
    n_vars = len(cluster)
    chrom = cluster[0].chrom
    want_reverse = cluster[0].strand == "-"
    pad = max(state.indel_pos_tol, 1) + 1

    local_vars = [
        NormalizedVariant(
            i, u.norm.chrom, u.norm.start0, u.norm.end0,
            u.norm.ref, u.norm.alt, u.norm.kind, u.norm.is_del, u.norm.indel_len,
        )
        for i, u in enumerate(cluster)
    ]
    v_starts = [v.start0 for v in local_vars]
    prefix_max_end: list[int] = []
    m_end = -1
    for v in local_vars:
        m_end = max(m_end, v.end0, v.start0 + 1)
        prefix_max_end.append(m_end)

    fetch_lo = max(0, v_starts[0] - pad)
    fetch_hi = m_end + pad
    per_var_mols: list[list[tuple[str, int, int, int, frozenset[tuple[int, int]]]]] = [[] for _ in range(n_vars)]
    c2s = state.cell_to_stratum
    for path in paths:
        bh, bc_map, bch = state.open_cached(path, chrom)
        if bch is None:
            continue
        # Per-BAM molecule maps; UMI is scoped to this cluster + BAM.
        var_mols: list[dict[tuple[str, str], tuple[int, int, int, int, frozenset[tuple[int, int]]]]] = [
            {} for _ in range(n_vars)
        ]
        for read, cell, umi in iter_reads(
            bh,
            bam_bc_to_cell=bc_map,
            region=(bch, fetch_lo, fetch_hi),
            min_mapq=state.min_mapq,
            want_reverse=want_reverse,
            drop_no_umi=True,
        ):
            if c2s is not None and cell not in c2s:
                continue
            r_start = read.reference_start
            r_end = read.reference_end
            lo_idx = bisect_left(prefix_max_end, r_start - state.indel_pos_tol)
            hi_idx = bisect_right(v_starts, r_end + state.indel_pos_tol)
            if lo_idx >= hi_idx:
                continue

            calls = call_variants_on_read(
                read,
                local_vars[lo_idx:hi_idx],
                indel_pos_tol=state.indel_pos_tol,
                indel_len_tol=state.indel_len_tol,
                min_baseq=state.min_baseq,
            )
            if not calls:
                continue

            span = r_end - r_start
            key = (cell, umi)
            struct: tuple[frozenset[tuple[int, int]], int, int] | None = None
            for vi, code in calls:
                if code >= 2:
                    continue
                mdict = var_mols[vi]
                prev = mdict.get(key)
                if prev is not None and span <= prev[0]:
                    continue
                if struct is None:
                    struct = _read_structure(read, state.min_intron_size)
                introns, lo1, hi1 = struct
                mdict[key] = (span, code, lo1, hi1, introns)

        for vi, mdict in enumerate(var_mols):
            if mdict:
                per_var_mols[vi].extend((cell, code, lo1, hi1, introns) for (cell, _u), (_sp, code, lo1, hi1, introns) in mdict.items())

    return per_var_mols


def _make_result_rows(  # noqa: PLR0913
    spec: _VariantTarget,
    *,
    j_start: int,
    j_end: int,
    ref_inc: int,
    ref_exc: int,
    alt_inc: int,
    alt_exc: int,
    ref_mol: int,
    alt_mol: int,
    share_ref: float,
    share_alt: float,
    delta_share: float,
    odds: float,
    pval: float,
    near_snp_bp: int,
) -> list[dict]:
    v = spec.norm
    v_lo1 = v.start0 + 1
    v_hi1 = max(v.end0, v.start0 + 1)
    dist = min(
        abs(v_lo1 - j_start), abs(v_hi1 - j_start),
        abs(v_lo1 - j_end), abs(v_hi1 - j_end),
    )
    j_str = f"{j_start}-{j_end}"
    near = bool(dist <= near_snp_bp)
    return [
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
            "share_ref": float(share_ref),
            "share_alt": float(share_alt),
            "delta_share": float(delta_share),
            "odds_ratio": float(odds),
            "p_value": float(pval),
            "near_snp": near,
        }
        for vid, gid in spec.gene_entries
    ]


def _test_variant_molecules(
    state: _SplicingScan,
    spec: _VariantTarget,
    mols: list[tuple[str, int, int, int, frozenset[tuple[int, int]]]],
    min_mol: int,
    min_minor: int,
    near_snp_bp: int,
) -> list[dict]:
    """Unified single-molecule Fisher (unstratified) / CMH (stratified) allelic splicing tests for one variant."""
    if not mols:
        return []

    c2s = state.cell_to_stratum
    stratified = c2s is not None
    ref_spans_st: dict[int, list[tuple[int, int]]] = defaultdict(list)
    alt_spans_st: dict[int, list[tuple[int, int]]] = defaultdict(list)
    inc_strata: dict[tuple[int, int], dict[int, list[int]]] = {}
    n_ref_tot = n_alt_tot = 0

    for cell, allele, lo, hi, introns in mols:
        st = c2s[cell] if stratified else 0
        if allele == 1:
            alt_spans_st[st].append((lo, hi))
            n_alt_tot += 1
        else:
            ref_spans_st[st].append((lo, hi))
            n_ref_tot += 1
        for junc in introns:
            by_st = inc_strata.get(junc)
            if by_st is None:
                by_st = inc_strata[junc] = {}
            slot = by_st.get(st)
            if slot is None:
                slot = by_st[st] = [0, 0]
            slot[allele] += 1

    if n_ref_tot < min_mol or n_alt_tot < min_mol or not inc_strata:
        return []

    all_strata = sorted(set(ref_spans_st) | set(alt_spans_st))
    ref_idx_st = {st: _build_span_index(ref_spans_st[st]) for st in all_strata}
    alt_idx_st = {st: _build_span_index(alt_spans_st[st]) for st in all_strata}

    rows: list[dict] = []
    for (j_start, j_end), by_st in sorted(inc_strata.items()):
        tot_inc = sum(s[0] + s[1] for s in by_st.values())
        if tot_inc < min_minor:
            continue

        ref_inc = ref_mol = alt_inc = alt_mol = 0
        strata_tables: dict[int, list[int]] = {}
        for st in all_strata:
            rm = ref_idx_st[st].count_spanning(j_start, j_end)
            am = alt_idx_st[st].count_spanning(j_start, j_end)
            if rm == 0 and am == 0:
                continue
            ri, ai = by_st.get(st, (0, 0))
            ref_inc += ri
            ref_mol += rm
            alt_inc += ai
            alt_mol += am
            strata_tables[st] = [ai, am - ai, ri, rm - ri]

        if ref_mol < min_mol or alt_mol < min_mol:
            continue
        ref_exc = ref_mol - ref_inc
        alt_exc = alt_mol - alt_inc
        if ref_exc + alt_exc < min_minor:
            continue

        if not stratified:
            odds, pval = fisher_exact([[alt_inc, alt_exc], [ref_inc, ref_exc]], alternative="two-sided")
            share_ref = ref_inc / ref_mol
            share_alt = alt_inc / alt_mol
            delta_share = share_alt - share_ref
        else:
            has_both_alleles = any((ai + ae) > 0 and (ri + re_) > 0 for ai, ae, ri, re_ in strata_tables.values())
            if not has_both_alleles:
                continue
            odds, pval = _cmh_test(strata_tables)
            if not np.isfinite(pval):
                if min_minor > 0:
                    continue
                pval = 1.0
            # Compute effect sizes across informative (both-allele) strata using MH weights.
            inf_ri = inf_rm = inf_ai = inf_am = 0
            w_sum = wd_sum = 0.0
            for ai, ae, ri, re_ in strata_tables.values():
                am_s = ai + ae
                rm_s = ri + re_
                if am_s > 0 and rm_s > 0:
                    inf_ai += ai
                    inf_am += am_s
                    inf_ri += ri
                    inf_rm += rm_s
                    w = (am_s * rm_s) / (am_s + rm_s)
                    w_sum += w
                    wd_sum += w * ((ai / am_s) - (ri / rm_s))
            share_ref = (inf_ri / inf_rm) if inf_rm > 0 else (ref_inc / ref_mol)
            share_alt = (inf_ai / inf_am) if inf_am > 0 else (alt_inc / alt_mol)
            delta_share = (wd_sum / w_sum) if w_sum > 0.0 else (share_alt - share_ref)

        rows.extend(
            _make_result_rows(
                spec,
                j_start=j_start,
                j_end=j_end,
                ref_inc=ref_inc,
                ref_exc=ref_exc,
                alt_inc=alt_inc,
                alt_exc=alt_exc,
                ref_mol=ref_mol,
                alt_mol=alt_mol,
                share_ref=share_ref,
                share_alt=share_alt,
                delta_share=delta_share,
                odds=float(odds),
                pval=float(pval),
                near_snp_bp=near_snp_bp,
            )
        )
    return rows


def _test_batch(task: tuple) -> list[dict]:
    state = _WORKER_STATE
    assert state is not None
    paths, clusters, min_mol, min_minor, near_snp_bp = task
    out: list[dict] = []
    for cluster in clusters:
        per_var = _collect_cluster_molecules(state, paths, cluster)
        for spec, mols in zip(cluster, per_var, strict=True):
            out.extend(_test_variant_molecules(state, spec, mols, min_mol, min_minor, near_snp_bp))
    return out


def _count_batch(task: tuple) -> list[tuple[str, str, int, int, int, int]]:
    state = _WORKER_STATE
    assert state is not None
    paths, clusters = task
    out: list[tuple[str, str, int, int, int, int]] = []
    for cluster in clusters:
        per_var = _collect_cluster_molecules(state, paths, cluster)
        for spec, mols in zip(cluster, per_var, strict=True):
            if not mols or not spec.target_junctions:
                continue
            for pair_id, j_start, j_end in spec.target_junctions:
                by_cell: dict[str, list[int]] = {}
                for cell, allele, lo, hi, introns in mols:
                    if not (lo < j_start and hi > j_end):
                        continue
                    slot = by_cell.get(cell)
                    if slot is None:
                        slot = by_cell[cell] = [0, 0, 0, 0]
                    has_j = (j_start, j_end) in introns
                    if allele == 0:
                        slot[0 if has_j else 1] += 1
                    else:
                        slot[2 if has_j else 3] += 1
                for cell, cnt in by_cell.items():
                    out.append((pair_id, cell, cnt[0], cnt[1], cnt[2], cnt[3]))
    return out


def _map_variants_to_genes(
    var_df: pd.DataFrame,
    norm_vars: list[NormalizedVariant],
    catalog,
) -> list[_VariantTarget]:
    """Attach ``(gene_id, strand)`` to each variant using columns or catalog gene intervals."""
    has_gene = "gene_id" in var_df.columns
    has_strand = "strand" in var_df.columns
    genes_tbl = catalog.genes if catalog is not None else None
    gene_strand_map = genes_tbl["strand"].astype(str).to_dict() if genes_tbl is not None else {}

    def _make_target(vid: str, gid: str, ch: str, pos: int, ref: str, alt: str, strand: str, nv: NormalizedVariant) -> _VariantTarget:
        return _VariantTarget(
            chrom=ch, pos=pos, ref=ref, alt=alt, strand=strand, norm=nv, gene_entries=((vid, gid),),
        )

    if has_gene and has_strand:
        targets: list[_VariantTarget] = []
        for vid, ch, pos, ref, alt, gid, st, nv in zip(
            var_df.index, var_df["chrom"], var_df["pos"], var_df["ref"], var_df["alt"],
            var_df["gene_id"], var_df["strand"], norm_vars, strict=True,
        ):
            st_s = str(st)
            if st_s in ("+", "-"):
                targets.append(_make_target(str(vid), str(gid), str(ch), int(pos), str(ref), str(alt), st_s, nv))
        return targets

    if catalog is None:
        msg = "ldata.catalog is required to map variants to genes/strands (or supply `gene_id` and `strand` columns in `variants`)"
        raise ValueError(msg)

    if has_gene:
        targets = []
        for vid, ch, pos, ref, alt, gid, nv in zip(
            var_df.index, var_df["chrom"], var_df["pos"], var_df["ref"], var_df["alt"],
            var_df["gene_id"], norm_vars, strict=True,
        ):
            st_s = gene_strand_map.get(str(gid), "")
            if st_s in ("+", "-"):
                targets.append(_make_target(str(vid), str(gid), str(ch), int(pos), str(ref), str(alt), st_s, nv))
        return targets

    # Interval-map variants onto catalog.genes (retains exonic, canonical splice-site, and intronic variants).
    assert genes_tbl is not None
    g_valid = genes_tbl[genes_tbl["strand"].astype(str).isin(["+", "-"])]
    by_chrom: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ch, grp in g_valid.groupby(g_valid["chrom"].astype(str), sort=False):
        s_arr = grp["start"].to_numpy(dtype=np.int64)
        e_arr = grp["end"].to_numpy(dtype=np.int64)
        order = np.argsort(s_arr, kind="mergesort")
        s_ord = s_arr[order]
        e_ord = e_arr[order]
        pmax = np.maximum.accumulate(e_ord)
        by_chrom[str(ch)] = (
            s_ord, e_ord, pmax,
            grp.index.astype(str).to_numpy()[order],
            grp["strand"].astype(str).to_numpy()[order],
        )

    cat_chrom_map = build_chrom_map(by_chrom.keys(), var_df["chrom"].astype(str).unique().tolist())

    targets = []
    for vid, ch, pos, ref, alt, nv in zip(
        var_df.index, var_df["chrom"], var_df["pos"], var_df["ref"], var_df["alt"], norm_vars, strict=True,
    ):
        cat_ch = cat_chrom_map.get(str(ch))
        if cat_ch is None:
            continue
        s_arr, e_arr, pmax, g_arr, st_arr = by_chrom[cat_ch]
        pos_i = int(pos)
        hi = int(np.searchsorted(s_arr, pos_i, side="right"))
        lo = int(np.searchsorted(pmax[:hi], pos_i, side="left"))
        for idx in range(lo, hi):
            if e_arr[idx] >= pos_i:
                targets.append(_make_target(str(vid), str(g_arr[idx]), str(ch), pos_i, str(ref), str(alt), str(st_arr[idx]), nv))
    return targets


def _dedup_bh_fdr(df: pd.DataFrame) -> np.ndarray:
    """Compute BH-FDR over unique ``(chrom, pos, ref, alt, strand, junction_start, junction_end)`` tests."""
    test_keys = list(zip(
        df["chrom"], df["pos"], df["ref"], df["alt"], df["strand"],
        df["junction_start"], df["junction_end"], strict=True,
    ))
    first_pos: dict[tuple, int] = {}
    unique_p: list[float] = []
    key_idx: list[int] = []
    pvals = df["p_value"].to_numpy(dtype=np.float64)
    for k, p in zip(test_keys, pvals, strict=True):
        idx = first_pos.get(k)
        if idx is None:
            idx = len(unique_p)
            first_pos[k] = idx
            unique_p.append(float(p))
        key_idx.append(idx)
    adj_unique = bh_fdr(np.asarray(unique_p, dtype=np.float64))
    return adj_unique[np.asarray(key_idx, dtype=np.int64)]


def allelic_splicing(  # noqa: PLR0913
    ldata: LongData,
    variants: pd.DataFrame | str | Path,
    *,
    sample_col: str = "sample_name",
    cells: Iterable[str] | None = None,
    strata_cols: Sequence[str] | None = None,
    min_molecules_per_allele: int = 10,
    min_minor_molecules: int = 3,
    near_snp_bp: int = 15,
    min_intron_size: int = 20,
    min_mapq: int = 20,
    min_baseq: int = 0,
    indel_pos_tol: int = 4,
    indel_len_tol: int = 1,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    n_jobs: int | None = 1,
    key_added: str = "allelic_splicing",
    write: bool = True,
) -> pd.DataFrame:
    """Test single-molecule cis-linkage between alleles and splice junctions.

    For each variant and candidate splice junction observed on reads carrying
    that variant, counts reference and alternate molecules that **span** the
    entire junction interval (``lo < junction_start`` and ``hi > junction_end``)
    and compares junction inclusion between ``alt`` and ``ref`` molecules via
    two-sided Fisher exact test (unstratified) or stratified Cochran-Mantel-Haenszel
    (when ``strata_cols`` is provided).

    Parameters
    ----------
    ldata
        Container with BAM provenance (``ldata.bams``) and, unless ``variants``
        already carries ``gene_id`` and ``strand``, ``ldata.catalog``.
    variants
        DataFrame with ``chrom``, ``pos`` (1-based), ``ref``, ``alt`` (plus
        optional ``gene_id`` / ``strand``), or path to a VCF file.
    sample_col
        ``ldata.obs`` column naming each cell's sample (BAM).
    cells
        Optional subset of ``obs_names`` to scan (e.g., diploid control cells).
    strata_cols
        Optional ``ldata.obs`` columns defining stratification strata for CMH
        testing (e.g., ``["sample_name", "cell_type"]``). Cells with missing
        values in any stratum column are excluded.
    min_molecules_per_allele
        Minimum spanning molecules required on both ``ref`` and ``alt`` alleles.
    min_minor_molecules
        Unbiased independent-filtering floor requiring at least this many total
        included (``ref_inc + alt_inc``) AND excluded (``ref_exc + alt_exc``)
        molecules across both alleles combined before statistical testing.
    near_snp_bp
        Flag ``near_snp=True`` when the variant lies within this distance of
        either junction boundary (potential alignment-edge artifact).
    min_intron_size, min_mapq, min_baseq, indel_pos_tol, indel_len_tol, cb_tag, ub_tag, n_jobs
        BAM scanning, base-quality, indel tolerance, and parallelization controls.
    key_added, write
        Persist payload to ``ldata.uns[key_added]``.

    Returns
    -------
    pandas.DataFrame
        One row per tested ``(variant, gene, junction)`` with span-matched
        molecule counts, ``share_ref``, ``share_alt``, ``delta_share``,
        ``odds_ratio``, ``p_value``, ``p_adj``, and ``near_snp``.
    """
    require_pysam()
    if min_molecules_per_allele < 1:
        msg = f"min_molecules_per_allele must be >= 1, got {min_molecules_per_allele}"
        raise ValueError(msg)
    if min_minor_molecules < 0:
        msg = f"min_minor_molecules must be >= 0, got {min_minor_molecules}"
        raise ValueError(msg)
    if min_mapq < 0 or min_baseq < 0 or min_intron_size < 1:
        msg = f"invalid thresholds: min_mapq={min_mapq}, min_baseq={min_baseq}, min_intron_size={min_intron_size}"
        raise ValueError(msg)

    var_df, norm_vars, _ = load_variants(variants, allow_duplicate_loci=True)
    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=cells)

    # Validate BAM indices upfront before launching workers.
    for path in ctx.paths:
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True):
            pass

    cell_to_stratum: dict[str, int] | None = None
    strata_list: list[str] = []
    if strata_cols is not None:
        strata_list = [str(c) for c in strata_cols]
        if not strata_list:
            msg = "strata_cols must be None or a non-empty sequence of obs column names"
            raise ValueError(msg)
        missing_s = [c for c in strata_list if c not in ldata.obs.columns]
        if missing_s:
            msg = f"strata_cols not found in ldata.obs: {missing_s!r}"
            raise ValueError(msg)
        sub_obs = ldata.obs.loc[ctx.cells, strata_list]
        valid_mask = ~sub_obs.isna().any(axis=1)
        valid_obs = sub_obs.loc[valid_mask]
        if valid_obs.empty:
            cell_to_stratum = {}
        else:
            keys = list(zip(*(valid_obs[c].astype(str) for c in strata_list), strict=True))
            codes, _ = pd.factorize(pd.Index(keys), sort=False)
            cell_to_stratum = dict(zip(valid_obs.index.astype(str), (int(c) for c in codes), strict=True))

    targets = _map_variants_to_genes(var_df, norm_vars, ldata.catalog)
    clusters = _cluster_targets(targets)
    tasks = _pack_cluster_tasks(ctx.paths, clusters, (min_molecules_per_allele, min_minor_molecules, near_snp_bp))

    state = _SplicingScan(
        bc_by_path=ctx.bc_by_path,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        min_mapq=min_mapq,
        min_baseq=min_baseq,
        min_intron_size=min_intron_size,
        indel_pos_tol=indel_pos_tol,
        indel_len_tol=indel_len_tol,
        cell_to_stratum=cell_to_stratum,
    )
    all_rows = [
        row
        for part in run_bam_pool(
            tasks, _test_batch, init_fn=_init_worker, init_args=(state,),
            n_jobs=n_jobs, cleanup_fn=_cleanup_worker,
        )
        for row in part
    ]

    if all_rows:
        df = pd.DataFrame(all_rows)
        df["p_adj"] = _dedup_bh_fdr(df)
        df = df[_RESULT_COLS].sort_values(["p_value", "pair_id"], kind="mergesort").reset_index(drop=True)
    else:
        df = pd.DataFrame(
            {
                col: pd.Series(
                    dtype=(
                        pd.StringDtype() if col in ("pair_id", "variant_id", "gene_id", "chrom", "ref", "alt", "strand", "junction")
                        else (bool if col == "near_snp" else (np.int64 if col in ("pos", "junction_start", "junction_end", "ref_inc", "ref_exc", "alt_inc", "alt_exc", "ref_mol", "alt_mol") else np.float64))
                    )
                )
                for col in _RESULT_COLS
            }
        )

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
                "min_baseq": int(min_baseq),
                "n_cells": int(ctx.n_cells),
            },
            tables={"results": df},
            summary={
                "n_variant_genes": len(targets),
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
    min_baseq: int = 0,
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
    """
    require_pysam()
    if min_mapq < 0 or min_baseq < 0 or min_intron_size < 1:
        msg = f"invalid thresholds: min_mapq={min_mapq}, min_baseq={min_baseq}, min_intron_size={min_intron_size}"
        raise ValueError(msg)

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

    if not pairs_df.empty:
        pairs_df["chrom"] = pairs_df["chrom"].astype(str)
        pairs_df["pos"] = pairs_df["pos"].astype(int)
        pairs_df["strand"] = pairs_df["strand"].astype(str)
        bad_strand = ~pairs_df["strand"].isin(["+", "-"])
        if bad_strand.any():
            msg = f"{int(bad_strand.sum())} pair(s) have invalid strand (expected '+' or '-')"
            raise ValueError(msg)
        if pairs_df["ref"].isna().any() or pairs_df["alt"].isna().any():
            msg = "`pairs` contains missing ref/alt alleles"
            raise ValueError(msg)
        pairs_df["ref"] = pairs_df["ref"].astype(str).str.upper()
        pairs_df["alt"] = pairs_df["alt"].astype(str).str.upper()
        bad_allele = pairs_df["ref"].map(_is_symbolic) | pairs_df["alt"].map(_is_symbolic) | (pairs_df["ref"] == pairs_df["alt"])
        if bad_allele.any():
            msg = f"{int(bad_allele.sum())} pair(s) have symbolic or identical ref/alt alleles"
            raise ValueError(msg)
        pairs_df["junction_start"] = pairs_df["junction_start"].astype(int)
        pairs_df["junction_end"] = pairs_df["junction_end"].astype(int)
        if "variant_id" not in pairs_df.columns:
            pairs_df["variant_id"] = [
                f"{c}:{p}:{r}>{a}"
                for c, p, r, a in zip(pairs_df["chrom"], pairs_df["pos"], pairs_df["ref"], pairs_df["alt"], strict=True)
            ]
        if "gene_id" not in pairs_df.columns:
            pairs_df["gene_id"] = ""
        if "junction" not in pairs_df.columns:
            pairs_df["junction"] = [
                f"{js}-{je}" for js, je in zip(pairs_df["junction_start"], pairs_df["junction_end"], strict=True)
            ]
        if "pair_id" not in pairs_df.columns:
            pairs_df["pair_id"] = [
                f"{vid}|{gid}|{ch}:{jn}:{st}"
                for vid, gid, ch, jn, st in zip(
                    pairs_df["variant_id"], pairs_df["gene_id"], pairs_df["chrom"],
                    pairs_df["junction"], pairs_df["strand"], strict=True,
                )
            ]
        # Deduplicate on pair_id upfront so duplicate rows never double-count cell molecules.
        pairs_df = pairs_df.drop_duplicates("pair_id").reset_index(drop=True)

        for path in ctx.paths:
            with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True):
                pass

    by_var: dict[tuple[str, int, str, str, str], list[tuple[str, str, str, int, int]]] = defaultdict(list)
    if not pairs_df.empty:
        for pid, vid, gid, ch, pos, ref, alt, st, js, je in zip(
            pairs_df["pair_id"].astype(str),
            pairs_df["variant_id"].astype(str),
            pairs_df["gene_id"].astype(str),
            pairs_df["chrom"],
            pairs_df["pos"],
            pairs_df["ref"],
            pairs_df["alt"],
            pairs_df["strand"],
            pairs_df["junction_start"],
            pairs_df["junction_end"],
            strict=True,
        ):
            by_var[(ch, int(pos), ref, alt, st)].append((pid, vid, gid, int(js), int(je)))

    targets: list[_VariantTarget] = []
    for (ch, pos, ref, alt, strand), items in by_var.items():
        s0, e0, r_t, a_t, kind, is_del, indel_len = normalize_allele(pos, ref, alt)
        nv = NormalizedVariant(0, ch, s0, e0, r_t, a_t, kind, is_del, indel_len)
        targets.append(
            _VariantTarget(
                chrom=ch,
                pos=pos,
                ref=ref,
                alt=alt,
                strand=strand,
                norm=nv,
                gene_entries=((items[0][1], items[0][2]),),
                target_junctions=tuple((pid, js, je) for pid, _vid, _gid, js, je in items),
            )
        )

    clusters = _cluster_targets(targets)
    tasks = _pack_cluster_tasks(ctx.paths, clusters)
    state = _SplicingScan(
        bc_by_path=ctx.bc_by_path,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        min_mapq=min_mapq,
        min_baseq=min_baseq,
        min_intron_size=min_intron_size,
        indel_pos_tol=indel_pos_tol,
        indel_len_tol=indel_len_tol,
        cell_to_stratum=None,
    )
    rows = [
        row
        for part in run_bam_pool(
            tasks, _count_batch, init_fn=_init_worker, init_args=(state,),
            n_jobs=n_jobs, cleanup_fn=_cleanup_worker,
        )
        for row in part
    ]
    counts_df = pd.DataFrame(rows, columns=_COUNT_COLS)
    if len(counts_df):
        counts_df = counts_df.sort_values(["pair_id", "cell"], kind="mergesort").reset_index(drop=True)
    counts_df["pair_id"] = counts_df["pair_id"].astype(pd.StringDtype())
    counts_df["cell"] = counts_df["cell"].astype(pd.StringDtype())
    for col in ("ref_inc", "ref_exc", "alt_inc", "alt_exc"):
        counts_df[col] = counts_df[col].astype(np.int32)

    meta_cols = ["pair_id", "variant_id", "gene_id", "chrom", "pos", "ref", "alt", "strand", "junction_start", "junction_end", "junction"]
    if pairs_df.empty:
        pairs_meta = pd.DataFrame(
            {
                col: pd.Series(dtype=np.int64 if col in ("pos", "junction_start", "junction_end") else pd.StringDtype())
                for col in meta_cols
            }
        )
    else:
        pairs_meta = pairs_df[meta_cols].reset_index(drop=True)
        for col in ("pair_id", "variant_id", "gene_id", "chrom", "ref", "alt", "strand", "junction"):
            pairs_meta[col] = pairs_meta[col].astype(pd.StringDtype())

    if write:
        write_uns_payload(
            ldata,
            key_added,
            params={
                "sample_col": sample_col,
                "allelic_key": allelic_key if pairs is None else None,
                "fdr_threshold": float(fdr_threshold) if pairs is None else None,
                "min_intron_size": int(min_intron_size),
                "min_mapq": int(min_mapq),
                "min_baseq": int(min_baseq),
                "n_cells": int(ctx.n_cells),
            },
            tables={"cell_counts": counts_df, "pairs": pairs_meta},
            summary={
                "n_pairs": len(pairs_meta),
                "n_rows": len(counts_df),
                "n_cells_with_counts": int(counts_df["cell"].nunique()) if len(counts_df) else 0,
            },
        )
    return counts_df
