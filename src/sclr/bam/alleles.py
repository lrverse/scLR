"""Single-molecule SNV, MNV, and short-indel genotyping from long-read BAMs."""

from __future__ import annotations

import multiprocessing as mp
import os
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._variants import NormalizedVariant, call_variants_on_read, load_variants

__all__ = ["recover_alleles_from_bam"]

_MERGE_GAP_BP = 10_000


@dataclass(slots=True)
class _AlleleScan:
    """Read-only worker state shared across chromosome tasks."""

    bc_to_global_idx: dict[str, dict[str, int]]
    variants_by_chrom: dict[str, list[NormalizedVariant]]
    cb_tag: str
    ub_tag: str
    min_mapq: int
    min_reads_per_umi: int
    indel_pos_tol: int
    indel_len_tol: int
    want_reverse: bool | None


@dataclass(slots=True)
class _ChromResult:
    cells: np.ndarray
    var_ids: np.ndarray
    ref_counts: np.ndarray
    alt_counts: np.ndarray
    other_counts: np.ndarray
    co_counts: dict[tuple[int, int], int]
    var_mol_counts: dict[int, int]
    metrics: dict[str, int]


_WORKER_SCAN: _AlleleScan | None = None


def _init_worker(scan: _AlleleScan) -> None:
    global _WORKER_SCAN  # noqa: PLW0603
    _WORKER_SCAN = scan


def _merged_fetch_intervals(
    variants: list[NormalizedVariant],
    *,
    pad: int,
    merge_gap: int = _MERGE_GAP_BP,
) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for v in variants:
        lo = max(0, v.start0 - pad)
        hi = max(v.end0, v.start0 + 1) + pad
        if intervals and lo <= intervals[-1][1] + merge_gap:
            if hi > intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], hi)
        else:
            intervals.append((lo, hi))
    return intervals


def _scan_chrom_task(task: tuple[str, str, str]) -> _ChromResult:
    scan = _WORKER_SCAN
    assert scan is not None
    bam_path, user_chrom, bam_chrom = task
    bc_map = scan.bc_to_global_idx[bam_path]
    chrom_vars = scan.variants_by_chrom[user_chrom]
    starts = [v.start0 for v in chrom_vars]
    max_span = max((v.end0 - v.start0) for v in chrom_vars) + scan.indel_pos_tol + 1
    pad = max(scan.indel_pos_tol, 1) + 1
    intervals = _merged_fetch_intervals(chrom_vars, pad=pad)

    metrics: dict[str, int] = defaultdict(int)
    # (cell_idx, umi) -> {var_idx: [n_ref, n_alt, n_other]}
    mol_votes: dict[tuple[int, str], dict[int, list[int]]] = {}
    cb_tag, ub_tag = scan.cb_tag, scan.ub_tag
    min_mapq = scan.min_mapq
    want_reverse = scan.want_reverse
    pos_tol, len_tol = scan.indel_pos_tol, scan.indel_len_tol

    with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
        af = bh.af
        prev_fetch_end = -1
        for iv_lo, iv_hi in intervals:
            for read in af.fetch(bam_chrom, iv_lo, iv_hi):
                # Exact single-visit deduplication across non-overlapping fetch intervals.
                if read.reference_start < prev_fetch_end:
                    continue
                metrics["reads_total"] += 1
                if read.flag & 0x904:
                    metrics["reads_skipped_flag"] += 1
                    continue
                if read.mapping_quality < min_mapq:
                    metrics["reads_skipped_mapq"] += 1
                    continue
                if want_reverse is not None and read.is_reverse != want_reverse:
                    metrics["reads_wrong_strand"] += 1
                    continue
                try:
                    bc = read.get_tag(cb_tag)
                except KeyError:
                    metrics["reads_no_bc"] += 1
                    continue
                cell_idx = bc_map.get(bc)
                if cell_idx is None:
                    metrics["reads_bc_filtered"] += 1
                    continue
                try:
                    umi = read.get_tag(ub_tag)
                except KeyError:
                    metrics["reads_no_umi"] += 1
                    continue
                if not umi:
                    metrics["reads_no_umi"] += 1
                    continue

                lo = bisect_left(starts, read.reference_start - max_span)
                hi = bisect_right(starts, read.reference_end + pos_tol)
                if lo >= hi:
                    continue
                calls = call_variants_on_read(
                    read, chrom_vars[lo:hi], indel_pos_tol=pos_tol, indel_len_tol=len_tol,
                )
                if not calls:
                    continue
                metrics["reads_used"] += 1
                key = (cell_idx, umi)
                per_var = mol_votes.get(key)
                if per_var is None:
                    per_var = mol_votes[key] = {}
                for vi, code in calls:
                    slot = per_var.get(vi)
                    if slot is None:
                        slot = per_var[vi] = [0, 0, 0]
                    slot[code] += 1
            prev_fetch_end = iv_hi

    # Per-(cell, UMI) strict-majority voting and co-molecule link tallying.
    cell_var_counts: dict[tuple[int, int], list[int]] = {}
    co_counts: dict[tuple[int, int], int] = defaultdict(int)
    var_mol_counts: dict[int, int] = defaultdict(int)
    min_r = scan.min_reads_per_umi

    for (cell_idx, _umi), per_var in mol_votes.items():
        inf_vars: list[int] = []
        for vi, counts in per_var.items():
            metrics["n_umi_variants"] += 1
            total = counts[0] + counts[1] + counts[2]
            if total < min_r:
                metrics["umi_below_min_reads"] += 1
                continue
            best_code = 0
            best_n = counts[0]
            if counts[1] > best_n:
                best_code, best_n = 1, counts[1]
            if counts[2] > best_n:
                best_code, best_n = 2, counts[2]
            if 2 * best_n <= total:
                metrics["umi_ambiguous"] += 1
                continue
            metrics["umi_voted"] += 1
            cv_key = (cell_idx, vi)
            slot = cell_var_counts.get(cv_key)
            if slot is None:
                slot = cell_var_counts[cv_key] = [0, 0, 0]
            slot[best_code] += 1
            if best_code < 2:
                inf_vars.append(vi)

        if inf_vars:
            for vi in inf_vars:
                var_mol_counts[vi] += 1
            if len(inf_vars) >= 2:
                inf_vars.sort()
                for a, b in pairwise(inf_vars):
                    co_counts[(a, b)] += 1

    n_pairs = len(cell_var_counts)
    cells_arr = np.empty(n_pairs, dtype=np.int32)
    vars_arr = np.empty(n_pairs, dtype=np.int32)
    ref_arr = np.empty(n_pairs, dtype=np.int32)
    alt_arr = np.empty(n_pairs, dtype=np.int32)
    oth_arr = np.empty(n_pairs, dtype=np.int32)
    for idx, ((ci, vi), cnt) in enumerate(cell_var_counts.items()):
        cells_arr[idx] = ci
        vars_arr[idx] = vi
        ref_arr[idx] = cnt[0]
        alt_arr[idx] = cnt[1]
        oth_arr[idx] = cnt[2]

    return _ChromResult(
        cells=cells_arr,
        var_ids=vars_arr,
        ref_counts=ref_arr,
        alt_counts=alt_arr,
        other_counts=oth_arr,
        co_counts=dict(co_counts),
        var_mol_counts=dict(var_mol_counts),
        metrics=dict(metrics),
    )


def _run_tasks(scan: _AlleleScan, tasks: list[tuple[str, str, str]], n_jobs: int | None) -> list[_ChromResult]:
    if not tasks:
        return []
    if n_jobs is None:
        n_jobs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if n_jobs < 1:
        msg = f"n_jobs must be >= 1, got {n_jobs}"
        raise ValueError(msg)
    workers = min(n_jobs, len(tasks))
    if workers <= 1:
        _init_worker(scan)
        return [_scan_chrom_task(t) for t in tasks]
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(workers, initializer=_init_worker, initargs=(scan,)) as pool:
        return list(pool.imap_unordered(_scan_chrom_task, tasks))


def _compute_molecule_blocks(
    n_variants: int,
    co_counts: dict[tuple[int, int], int],
    var_mol_counts: dict[int, int],
    *,
    min_overlap: float,
) -> np.ndarray:
    parent = list(range(n_variants))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (u, v), cnt in co_counts.items():
        if cnt < 2:
            continue
        denom = min(var_mol_counts.get(u, 0), var_mol_counts.get(v, 0))
        if denom > 0 and (cnt / denom) >= min_overlap:
            ru, rv = _find(u), _find(v)
            if ru != rv:
                if ru < rv:
                    parent[rv] = ru
                else:
                    parent[ru] = rv

    relabel: dict[int, int] = {}
    blocks = np.empty(n_variants, dtype=np.int32)
    next_id = 0
    for i in range(n_variants):
        root = _find(i)
        bid = relabel.get(root)
        if bid is None:
            bid = next_id
            relabel[root] = bid
            next_id += 1
        blocks[i] = bid
    return blocks


def recover_alleles_from_bam(  # noqa: PLR0913
    ldata: LongData,
    variants: pd.DataFrame | str | Path,
    *,
    sample_col: str = "sample_name",
    modality: str = "allele",
    cells: Iterable[str] | None = None,
    min_mapq: int = 20,
    min_reads_per_umi: int = 1,
    indel_pos_tol: int = 4,
    indel_len_tol: int = 1,
    strand: Literal["+", "-"] | None = None,
    block_min_overlap: float = 0.2,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    n_jobs: int | None = 1,
    write: bool = True,
) -> AnnData:
    """Genotype single molecules at SNVs, MNVs, and short indels into ``mod["allele"]``.

    Uses a single-pass chromosome CIGAR scanner so reads spanning multiple
    variants are decoded once, computes strict-majority per-``(cell, UMI)``
    molecule counts as CSR sparse ``int32`` matrices, and records co-molecule
    linkage components in ``var["molecule_block"]`` for downstream long-read
    LOH calibration.

    Parameters
    ----------
    ldata
        Container with BAM provenance (``ldata.bams``).
    variants
        DataFrame with ``chrom``, ``pos`` (1-based), ``ref``, ``alt`` (plus
        optional annotations such as ``gene_id`` or ``arm``), or path to a
        ``.vcf`` / ``.vcf.gz`` file.
    sample_col
        ``ldata.obs`` column naming each cell's sample (BAM).
    modality
        Modality name written on ``ldata.mod`` when ``write=True``.
    cells
        Optional subset of ``obs_names`` to scan; rows outside ``cells`` are
        retained as zeros so the output stays aligned to ``ldata``.
    min_mapq, min_reads_per_umi
        Mapping-quality floor and minimum reads required per ``(cell, UMI)``.
    indel_pos_tol, indel_len_tol
        Position and length tolerances (bp) for CIGAR indel matching (set both
        to ``0`` for exact matching).
    strand
        ``None`` keeps both strands (recommended for germline/somatic DNA
        alleles); ``"+"`` or ``"-"`` restricts to reads on that genomic strand.
    block_min_overlap
        Minimum overlap coefficient ``n_shared / min(n_i, n_j)`` (with
        ``n_shared >= 2``) to link two variants sharing ``(cell, UMI)``
        molecules into the same ``var["molecule_block"]``.
    cb_tag, ub_tag
        SAM tags carrying the cell barcode and UMI.
    n_jobs
        Worker processes (``1`` runs in-process; ``None`` uses available CPUs).
    write
        Attach the resulting AnnData to ``ldata.mod[modality]``.

    Returns
    -------
    anndata.AnnData
        Cells × variants with CSR ``int32`` ``X`` (``ref + alt``),
        ``layers["ref"]``, ``layers["alt"]``, ``layers["other"]``, ``var``
        metadata including ``molecule_block``, and flat
        ``uns["recover_metrics"]``.
    """
    require_pysam()
    if strand not in (None, "+", "-"):
        msg = f"strand={strand!r}; expected '+', '-', or None"
        raise ValueError(msg)
    if min_reads_per_umi < 1:
        msg = f"min_reads_per_umi must be >= 1, got {min_reads_per_umi}"
        raise ValueError(msg)
    if not (0.0 <= block_min_overlap <= 1.0):
        msg = f"block_min_overlap must be in [0, 1], got {block_min_overlap}"
        raise ValueError(msg)

    var_df, norm_vars, load_metrics = load_variants(variants)
    all_cells = list(gene_modality(ldata).obs_names)
    global_cell_to_idx = {c: i for i, c in enumerate(all_cells)}
    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=cells)

    variants_by_chrom: dict[str, list[NormalizedVariant]] = defaultdict(list)
    for v in norm_vars:
        variants_by_chrom[v.chrom].append(v)
    for chrom_list in variants_by_chrom.values():
        chrom_list.sort(key=lambda v: (v.start0, v.end0, v.var_idx))

    bc_to_global_idx = {
        path: {bc: global_cell_to_idx[cell] for bc, cell in ctx.bc_map_for(path).items()}
        for path in ctx.paths
    }
    user_chroms = list(variants_by_chrom)
    tasks: list[tuple[str, str, str]] = []
    metrics: dict[str, int] = dict(load_metrics)
    for path in ctx.paths:
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            cmap = bh.chrom_map(user_chroms)
        for uch in user_chroms:
            bch = cmap[uch]
            if bch is None:
                metrics[f"chrom_unmapped:{uch}"] = metrics.get(f"chrom_unmapped:{uch}", 0) + 1
            else:
                tasks.append((path, uch, bch))

    scan = _AlleleScan(
        bc_to_global_idx=bc_to_global_idx,
        variants_by_chrom=dict(variants_by_chrom),
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        min_mapq=min_mapq,
        min_reads_per_umi=min_reads_per_umi,
        indel_pos_tol=indel_pos_tol,
        indel_len_tol=indel_len_tol,
        want_reverse=None if strand is None else (strand == "-"),
    )
    results = _run_tasks(scan, tasks, n_jobs)

    n_cells = len(all_cells)
    n_vars = len(var_df)
    co_counts: dict[tuple[int, int], int] = defaultdict(int)
    var_mol_counts: dict[int, int] = defaultdict(int)
    cell_parts: list[np.ndarray] = []
    var_parts: list[np.ndarray] = []
    ref_parts: list[np.ndarray] = []
    alt_parts: list[np.ndarray] = []
    oth_parts: list[np.ndarray] = []

    for res in results:
        for k, val in res.metrics.items():
            metrics[k] = metrics.get(k, 0) + val
        for pair, cnt in res.co_counts.items():
            co_counts[pair] += cnt
        for vi, cnt in res.var_mol_counts.items():
            var_mol_counts[vi] += cnt
        if len(res.cells):
            cell_parts.append(res.cells)
            var_parts.append(res.var_ids)
            ref_parts.append(res.ref_counts)
            alt_parts.append(res.alt_counts)
            oth_parts.append(res.other_counts)

    if cell_parts:
        c_all = np.concatenate(cell_parts)
        v_all = np.concatenate(var_parts)
        r_all = np.concatenate(ref_parts)
        a_all = np.concatenate(alt_parts)
        o_all = np.concatenate(oth_parts)
        ref_csr = sp.coo_matrix((r_all, (c_all, v_all)), shape=(n_cells, n_vars), dtype=np.int32).tocsr()
        alt_csr = sp.coo_matrix((a_all, (c_all, v_all)), shape=(n_cells, n_vars), dtype=np.int32).tocsr()
        oth_csr = sp.coo_matrix((o_all, (c_all, v_all)), shape=(n_cells, n_vars), dtype=np.int32).tocsr()
        ref_csr.eliminate_zeros()
        alt_csr.eliminate_zeros()
        oth_csr.eliminate_zeros()
    else:
        ref_csr = sp.csr_matrix((n_cells, n_vars), dtype=np.int32)
        alt_csr = sp.csr_matrix((n_cells, n_vars), dtype=np.int32)
        oth_csr = sp.csr_matrix((n_cells, n_vars), dtype=np.int32)

    total_csr = (ref_csr + alt_csr).tocsr().astype(np.int32)
    total_csr.eliminate_zeros()

    var_out = var_df.copy()
    var_out["n_ref"] = np.asarray(ref_csr.sum(axis=0)).ravel().astype(np.int64)
    var_out["n_alt"] = np.asarray(alt_csr.sum(axis=0)).ravel().astype(np.int64)
    var_out["n_cells"] = np.diff(total_csr.tocsc().indptr).astype(np.int64)
    var_out["molecule_block"] = _compute_molecule_blocks(
        n_vars, co_counts, var_mol_counts, min_overlap=block_min_overlap,
    )

    adata = AnnData(
        X=total_csr,
        obs=pd.DataFrame(index=pd.Index(all_cells, name=None)),
        var=var_out,
        layers={"ref": ref_csr, "alt": alt_csr, "other": oth_csr},
    )
    adata.uns["recover_metrics"] = metrics
    if write:
        ldata.mod[modality] = adata
    return adata
