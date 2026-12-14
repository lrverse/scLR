"""Single-molecule allele count recovery and empirical molecule-block phasing from BAMs."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr.bam._io import iter_reads, merge_intervals, open_bam, run_bam_pool
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._variants import NormalizedVariant, call_variants_on_read, load_variants

__all__ = ["recover_alleles_from_bam"]

_MAX_CO_VARS_PER_MOL = 64


@dataclass(frozen=True, slots=True)
class _AlleleScan:
    bc_to_global_idx: dict[str, dict[str, int]]
    variants_by_chrom: dict[str, list[NormalizedVariant]]
    cb_tag: str
    ub_tag: str
    min_mapq: int
    min_baseq: int
    min_reads_per_umi: int
    indel_pos_tol: int
    indel_len_tol: int
    want_reverse: bool | None


@dataclass(frozen=True, slots=True)
class _ChromResult:
    cells: np.ndarray
    var_indices: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    other: np.ndarray
    co_counts: dict[tuple[int, int], int]
    var_mol_counts: dict[int, int]
    metrics: dict[str, int]


_WORKER_SCAN: _AlleleScan | None = None


def _init_worker(scan: _AlleleScan) -> None:
    global _WORKER_SCAN  # noqa: PLW0603
    _WORKER_SCAN = scan


def _cleanup_worker() -> None:
    global _WORKER_SCAN  # noqa: PLW0603
    _WORKER_SCAN = None





def _flush_mol_votes(
    mol_votes: dict[tuple[int, str], dict[int, list[int]]],
    *,
    min_r: int,
    cell_var_counts: dict[tuple[int, int], list[int]],
    co_counts: dict[tuple[int, int], int],
    var_mol_counts: dict[int, int],
    metrics: dict[str, int],
) -> None:
    """Vote all accumulated ``(cell_idx, umi)`` molecules in the finished locus span and clear ``mol_votes``."""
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
            if 2 <= len(inf_vars) <= _MAX_CO_VARS_PER_MOL:
                inf_vars.sort()
                for a, b in combinations(inf_vars, 2):
                    co_counts[(a, b)] += 1
            elif len(inf_vars) > _MAX_CO_VARS_PER_MOL:
                inf_vars.sort()
                for idx in range(len(inf_vars) - 1):
                    co_counts[(inf_vars[idx], inf_vars[idx + 1])] += 1
    mol_votes.clear()


def _scan_chrom_task(task: tuple[str, str, str]) -> _ChromResult:
    scan = _WORKER_SCAN
    assert scan is not None
    bam_path, user_chrom, bam_chrom = task
    bc_map = scan.bc_to_global_idx[bam_path]
    chrom_vars = scan.variants_by_chrom[user_chrom]
    starts = [v.start0 for v in chrom_vars]
    prefix_max_end: list[int] = []
    cur_end = -1
    for v in chrom_vars:
        ve = max(v.end0, v.start0 + 1)
        cur_end = max(cur_end, ve)
        prefix_max_end.append(cur_end)

    pos_tol, len_tol = scan.indel_pos_tol, scan.indel_len_tol
    pad = max(pos_tol, 1) + 1
    intervals = merge_intervals(
        ((max(0, v.start0 - pad), max(v.end0, v.start0 + 1) + pad) for v in chrom_vars),
        gap=2000,
    )

    metrics: dict[str, int] = defaultdict(int)
    # Locus-scoped (cell_idx, umi) -> {var_idx: [n_ref, n_alt, n_other]}
    mol_votes: dict[tuple[int, str], dict[int, list[int]]] = {}
    cell_var_counts: dict[tuple[int, int], list[int]] = {}
    co_counts: dict[tuple[int, int], int] = defaultdict(int)
    var_mol_counts: dict[int, int] = defaultdict(int)

    min_baseq = scan.min_baseq
    min_r = scan.min_reads_per_umi

    with open_bam(bam_path, cb_tag=scan.cb_tag, ub_tag=scan.ub_tag) as bh:
        prev_fetch_end = -1
        running_max_read_end = -1
        for iv_lo, iv_hi in intervals:
            # No previously seen read bridges into [iv_lo, iv_hi): flush locus UMIs
            # to prevent cross-gene / cross-arm UMI collisions and bound worker RAM.
            if iv_lo >= running_max_read_end and mol_votes:
                _flush_mol_votes(
                    mol_votes,
                    min_r=min_r,
                    cell_var_counts=cell_var_counts,
                    co_counts=co_counts,
                    var_mol_counts=var_mol_counts,
                    metrics=metrics,
                )
            for read, cell_idx, umi in iter_reads(
                bh,
                bam_bc_to_cell=bc_map,
                region=(bam_chrom, iv_lo, iv_hi),
                min_mapq=scan.min_mapq,
                want_reverse=scan.want_reverse,
                drop_no_umi=True,
                min_start=prev_fetch_end,
                metrics=metrics,
            ):
                r_start = read.reference_start
                r_end = read.reference_end
                running_max_read_end = max(running_max_read_end, r_end)
                lo = bisect_left(prefix_max_end, r_start - pos_tol)
                hi = bisect_right(starts, r_end + pos_tol)
                if lo >= hi:
                    continue
                calls = call_variants_on_read(
                    read,
                    chrom_vars[lo:hi],
                    indel_pos_tol=pos_tol,
                    indel_len_tol=len_tol,
                    min_baseq=min_baseq,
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

    if mol_votes:
        _flush_mol_votes(
            mol_votes,
            min_r=min_r,
            cell_var_counts=cell_var_counts,
            co_counts=co_counts,
            var_mol_counts=var_mol_counts,
            metrics=metrics,
        )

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
        var_indices=vars_arr,
        ref=ref_arr,
        alt=alt_arr,
        other=oth_arr,
        co_counts=dict(co_counts),
        var_mol_counts=dict(var_mol_counts),
        metrics=dict(metrics),
    )


def _compute_molecule_blocks(
    n_vars: int,
    co_counts: dict[tuple[int, int], int],
    var_mol_counts: dict[int, int],
    *,
    min_overlap: float,
) -> np.ndarray:
    """Assign connected-component ``molecule_block`` IDs from co-molecule sharing."""
    parent = list(range(n_vars))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), cnt in co_counts.items():
        if cnt < 2:
            continue
        denom = min(var_mol_counts.get(a, 0), var_mol_counts.get(b, 0))
        if denom > 0 and (cnt / denom) >= min_overlap:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

    root_to_id: dict[int, int] = {}
    out = np.empty(n_vars, dtype=np.int32)
    next_id = 0
    for i in range(n_vars):
        r = _find(i)
        bid = root_to_id.get(r)
        if bid is None:
            bid = next_id
            root_to_id[r] = bid
            next_id += 1
        out[i] = bid
    return out


def recover_alleles_from_bam(  # noqa: PLR0913
    ldata: LongData,
    variants: pd.DataFrame | str | Path,
    *,
    sample_col: str = "sample_name",
    modality: str = "allele",
    cells: Iterable[str] | None = None,
    min_mapq: int = 20,
    min_baseq: int = 0,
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
    """Recover UMI-deduplicated per-cell allele counts and molecule linkage blocks.

    Walks registered BAMs in a single pass per ``(BAM, chromosome)``, calling
    SNVs, MNVs, and indels simultaneously via CIGAR traversal, voting each
    ``(cell, UMI)`` molecule by strict majority within locus spans, and
    recording empirical co-molecule linkage components in ``var["molecule_block"]``
    for downstream long-read LOH calibration.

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
    min_mapq, min_baseq, min_reads_per_umi
        Mapping-quality floor, Phred base-quality floor (SNV/MNV), and minimum
        reads required per ``(cell, UMI)``.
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
    if min_mapq < 0:
        msg = f"min_mapq must be >= 0, got {min_mapq}"
        raise ValueError(msg)
    if min_baseq < 0:
        msg = f"min_baseq must be >= 0, got {min_baseq}"
        raise ValueError(msg)
    if min_reads_per_umi < 1:
        msg = f"min_reads_per_umi must be >= 1, got {min_reads_per_umi}"
        raise ValueError(msg)
    if not (0.0 <= block_min_overlap <= 1.0):
        msg = f"block_min_overlap must be in [0, 1], got {block_min_overlap}"
        raise ValueError(msg)

    var_df, norm_vars, load_metrics = load_variants(variants)
    all_cells = list(ldata.obs.index)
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
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True) as bh:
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
        min_baseq=min_baseq,
        min_reads_per_umi=min_reads_per_umi,
        indel_pos_tol=indel_pos_tol,
        indel_len_tol=indel_len_tol,
        want_reverse=None if strand is None else (strand == "-"),
    )
    results = run_bam_pool(
        tasks,
        _scan_chrom_task,
        init_fn=_init_worker,
        init_args=(scan,),
        n_jobs=n_jobs,
        cleanup_fn=_cleanup_worker,
    )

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
            var_parts.append(res.var_indices)
            ref_parts.append(res.ref)
            alt_parts.append(res.alt)
            oth_parts.append(res.other)

    if cell_parts:
        rows = np.concatenate(cell_parts)
        cols = np.concatenate(var_parts)
        ref_v = np.concatenate(ref_parts)
        alt_v = np.concatenate(alt_parts)
        oth_v = np.concatenate(oth_parts)

        ref_csr = sp.csr_matrix((ref_v, (rows, cols)), shape=(n_cells, n_vars), dtype=np.int32)
        alt_csr = sp.csr_matrix((alt_v, (rows, cols)), shape=(n_cells, n_vars), dtype=np.int32)
        oth_csr = sp.csr_matrix((oth_v, (rows, cols)), shape=(n_cells, n_vars), dtype=np.int32)
        ref_csr.sum_duplicates()
        alt_csr.sum_duplicates()
        oth_csr.sum_duplicates()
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
    var_out["n_cells"] = np.bincount(total_csr.indices, minlength=n_vars).astype(np.int64)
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
