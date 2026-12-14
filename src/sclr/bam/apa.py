"""Per-(cell, polyA site) molecule counts from an upstream BAM.

A read votes for the site nearest its 3' alignment end (1-based inclusive,
within the site's window); votes are collapsed per ``(cell, UMI)`` (scoped
by gene to avoid cross-gene UMI collisions) by majority.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._stats._usage import proportion_within_gene
from sclr.bam._io import (
    BamHandle,
    ReadStrand,
    _end_position,
    check_read_strand,
    iter_reads,
    merge_intervals,
    open_bam,
)
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._umi import umi_majority_vote

__all__ = ["VAR_APA_COLS", "recover_apa_from_bam"]

VAR_APA_COLS: tuple[str, ...] = ("gene_id", "chrom", "polya_position", "strand", "utr_length", "ip_motif")


def recover_apa_from_bam(
    ldata: LongData,
    sites: pd.DataFrame,
    *,
    sample_col: str = "sample_name",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_reads_per_umi: int = 1,
    window: int = 25,
    strand: ReadStrand = "forward",
    write: bool = True,
) -> AnnData:
    """Count molecules per polyA site and build ``mod["apa"]``.

    Parameters
    ----------
    ldata
        Container with BAM provenance; cells are ``ldata.obs.index``.
    sites
        Columns ``chrom`` / ``polya_position`` (1-based cleavage
        coordinate) / ``strand``; optional ``gene_id``, ``utr_length``,
        ``ip_motif`` and a per-site ``window``. A non-unique or integer
        index is replaced by ``"<chrom>:<pos>:<strand>"``.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    cb_tag, ub_tag, min_mapq, min_reads_per_umi
        BAM tags, MAPQ floor and minimum reads per molecule.
    window
        Default tolerance (bp) between a read's 1-based 3' end and a site.
    strand
        Read orientation relative to the transcript: ``"forward"`` (read strand
        equals transcript strand), ``"reverse"`` (opposite strand), or ``None``
        (unoriented reads; matches against whichever strand carries a site).
    write
        Attach the result as ``ldata.mod["apa"]``.

    Returns
    -------
    AnnData
        Cells x sites, int32 ``X`` (also ``layers["counts"]``), per-gene
        ``layers["proportion"]`` and ``uns["recover_metrics"]``.
    """
    require_pysam()
    check_read_strand(strand)
    if min_mapq < 0:
        msg = f"min_mapq={min_mapq}; must be >= 0"
        raise ValueError(msg)
    if min_reads_per_umi < 1:
        msg = f"min_reads_per_umi={min_reads_per_umi}; must be >= 1"
        raise ValueError(msg)
    if window < 0:
        msg = f"window={window}; must be >= 0"
        raise ValueError(msg)
    if sites.empty:
        msg = "`sites` is empty"
        raise ValueError(msg)
    sites = _normalize_apa_sites(sites)
    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    n_sites = len(sites)

    per_site_window = (
        sites["window"].astype(int).to_numpy()
        if "window" in sites.columns
        else np.full(n_sites, int(window), dtype=int)
    )
    if (per_site_window < 0).any():
        msg = "sites['window'] must be >= 0"
        raise ValueError(msg)

    site_genes = (
        sites["gene_id"].fillna("").astype(str).to_numpy()
        if "gene_id" in sites.columns
        else np.full(n_sites, "", dtype=object)
    )
    by_chrom_strand: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for i, (ch, pos, st) in enumerate(zip(sites["chrom"], sites["polya_position"], sites["strand"], strict=True)):
        by_chrom_strand[(ch, st)].append((int(pos), i))
    for bucket in by_chrom_strand.values():
        bucket.sort()

    rows_l: list[int] = []
    cols_l: list[int] = []
    data_l: list[int] = []
    metrics: dict[str, int] = defaultdict(int)
    for bam_path in ctx.paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True) as bh:
            chrom_map = bh.chrom_map(sites["chrom"].unique().tolist())
            for user_chrom, bam_chrom in chrom_map.items():
                if bam_chrom is not None:
                    _process_apa_chrom(
                        bh,
                        bam_chrom=bam_chrom,
                        user_chrom=user_chrom,
                        sites_by_chrom_strand=by_chrom_strand,
                        per_site_window=per_site_window,
                        site_genes=site_genes,
                        strand_mode=strand,
                        bam_bc_to_cell=ctx.bc_map_for(bam_path),
                        cell_to_idx=ctx.cell_to_idx,
                        min_mapq=min_mapq,
                        min_reads_per_umi=min_reads_per_umi,
                        rows_l=rows_l,
                        cols_l=cols_l,
                        data_l=data_l,
                        metrics=metrics,
                    )

    counts_csr = sp.csr_matrix(
        (np.asarray(data_l, dtype=np.int32), (np.asarray(rows_l, dtype=np.int32), np.asarray(cols_l, dtype=np.int32))),
        shape=(ctx.n_cells, n_sites),
        dtype=np.int32,
    )
    counts_csr.sum_duplicates()
    var = _build_apa_var(sites)
    adata = AnnData(
        X=counts_csr,
        obs=pd.DataFrame(index=pd.Index(ctx.cells, name=None)),
        var=var,
        layers={
            "counts": counts_csr.copy(),
            "proportion": proportion_within_gene(counts_csr, var["gene_id"].to_numpy()),
        },
    )
    adata.uns["recover_metrics"] = dict(metrics)
    if write:
        ldata.mod["apa"] = adata
    return adata


def _normalize_apa_sites(sites: pd.DataFrame) -> pd.DataFrame:
    sites = sites.copy()
    missing = [c for c in ("chrom", "polya_position", "strand") if c not in sites.columns]
    if missing:
        msg = f"`sites` is missing required column(s) {missing!r}"
        raise ValueError(msg)
    sites["chrom"] = sites["chrom"].astype(str)
    sites["polya_position"] = sites["polya_position"].astype(int)
    if (sites["polya_position"] < 1).any():
        msg = "sites['polya_position'] must be 1-based (>= 1)"
        raise ValueError(msg)
    sites["strand"] = sites["strand"].astype(str)
    if (~sites["strand"].isin(["+", "-"])).any():
        msg = "`sites['strand']` must be '+' or '-'"
        raise ValueError(msg)
    if not sites.index.is_unique or sites.index.dtype.kind in "iu":
        sites.index = pd.Index(
            [
                f"{c}:{p}:{s}"
                for c, p, s in zip(sites["chrom"], sites["polya_position"], sites["strand"], strict=True)
            ],
            name=None,
        )
        if not sites.index.is_unique:
            msg = "(chrom, polya_position, strand) tuples are not unique; deduplicate `sites` first"
            raise ValueError(msg)
    else:
        sites.index = pd.Index(sites.index.astype(str), name=None)
    return sites


def _build_apa_var(sites: pd.DataFrame) -> pd.DataFrame:
    var = pd.DataFrame(index=pd.Index(sites.index, name=None))
    var["gene_id"] = sites["gene_id"].fillna("").astype(str).to_numpy() if "gene_id" in sites.columns else ""
    for col in ("chrom", "polya_position", "strand"):
        var[col] = sites[col].to_numpy()
    var["utr_length"] = pd.to_numeric(sites["utr_length"], errors="coerce").to_numpy() if "utr_length" in sites.columns else np.nan
    var["ip_motif"] = sites["ip_motif"].astype(bool).to_numpy() if "ip_motif" in sites.columns else False
    return var[list(VAR_APA_COLS)]





def _match_strand_site(
    three_prime: int,
    positions: np.ndarray,
    indices: np.ndarray,
    max_w: int,
    per_site_window: np.ndarray,
) -> tuple[int, int | None]:
    """Return ``(best_site_idx, best_dist)`` among sites within their individual windows."""
    lo = int(np.searchsorted(positions, three_prime - max_w, side="left"))
    hi = int(np.searchsorted(positions, three_prime + max_w, side="right"))
    best_idx, best_d = -1, None
    for cidx in range(lo, hi):
        site_idx = int(indices[cidx])
        d = abs(three_prime - int(positions[cidx]))
        if d <= int(per_site_window[site_idx]) and (best_d is None or d < best_d):
            best_d, best_idx = d, site_idx
    return best_idx, best_d


def _process_apa_chrom(  # noqa: PLR0913
    bh: BamHandle,
    *,
    bam_chrom: str,
    user_chrom: str,
    sites_by_chrom_strand: dict[tuple[str, str], list[tuple[int, int]]],
    per_site_window: np.ndarray,
    site_genes: np.ndarray,
    strand_mode: ReadStrand,
    bam_bc_to_cell: dict[str, str],
    cell_to_idx: dict[str, int],
    min_mapq: int,
    min_reads_per_umi: int,
    rows_l: list[int],
    cols_l: list[int],
    data_l: list[int],
    metrics: dict[str, int],
) -> None:
    """Merged-interval scan over a contig, voting per (cell, scope, UMI) into COO lists."""
    by_strand: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for st in ("+", "-"):
        bucket = sites_by_chrom_strand.get((user_chrom, st), [])
        if bucket:
            pos_arr = np.array([p for p, _ in bucket], dtype=np.int64)
            idx_arr = np.array([i for _, i in bucket], dtype=np.int64)
            by_strand[st] = (pos_arr, idx_arr, int(per_site_window[idx_arr].max()))
    if not by_strand:
        return

    intervals = merge_intervals(
        (
            (max(0, pos - int(per_site_window[idx]) - 1), pos + int(per_site_window[idx]) + 1)
            for positions, indices, _max_w in by_strand.values()
            for pos, idx in zip(positions.tolist(), indices.tolist(), strict=True)
        ),
        gap=2000,
    )
    evidence: dict[tuple[str, str], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    prev_fetch_end = -1

    for iv_lo, iv_hi in intervals:
        for read, cell, umi in iter_reads(
            bh,
            region=(bam_chrom, iv_lo, iv_hi),
            bam_bc_to_cell=bam_bc_to_cell,
            min_mapq=min_mapq,
            drop_no_umi=True,
            min_start=prev_fetch_end,
            metrics=metrics,
        ):
            if strand_mode is None:
                best_idx, best_d = -1, None
                best_st = ""
                for st, (positions, indices, max_w) in by_strand.items():
                    tp = _end_position(read, strand=st, end="3p")
                    s_idx, d = _match_strand_site(tp, positions, indices, max_w, per_site_window)
                    if s_idx >= 0 and (best_d is None or d < best_d):
                        best_idx, best_d, best_st = s_idx, d, st
                if best_idx < 0:
                    metrics["reads_outside_window"] += 1
                    continue
                matched_strand = best_st
            else:
                if strand_mode == "forward":
                    matched_strand = "-" if read.is_reverse else "+"
                else:
                    matched_strand = "+" if read.is_reverse else "-"
                entry = by_strand.get(matched_strand)
                if entry is None:
                    metrics["reads_no_site_on_strand"] += 1
                    continue
                positions, indices, max_w = entry
                tp = _end_position(read, strand=matched_strand, end="3p")
                best_idx, _ = _match_strand_site(tp, positions, indices, max_w, per_site_window)
                if best_idx < 0:
                    metrics["reads_outside_window"] += 1
                    continue

            # Scope UMI by gene (or strand when unannotated) so unrelated genes on the
            # same chromosome do not collide under a shared UMI.
            scope = site_genes[best_idx] or f"__strand_{matched_strand}"
            evidence[(cell, f"{scope}\0{umi}")][best_idx] += 1
        prev_fetch_end = iv_hi

    if not evidence:
        return
    vote_counts, vote_metrics = umi_majority_vote(evidence, min_reads_per_umi=min_reads_per_umi)
    for (cell, site_idx), n in vote_counts.items():
        rows_l.append(cell_to_idx[cell])
        cols_l.append(int(site_idx))
        data_l.append(int(n))
    for k, v in vote_metrics.items():
        metrics[k] += v
