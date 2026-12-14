"""Per-(cell, site) RNA-editing counts from an upstream BAM.

Sites are swept per chromosome in merged fetch intervals with a zero-allocation
two-pointer CIGAR walker. At each site, aligned bases (and deletions, excluding
CIGAR ``N`` intron skips) are grouped by ``(cell, UMI)`` and strict-majority
voted across all observed bases before tallying the site's unedited vs edited
genomic bases.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr.bam._io import BamHandle, ReadStrand, check_read_strand, iter_reads, merge_intervals, open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._umi import umi_majority_vote

__all__ = ["VAR_EDITING_COLS", "recover_editing_from_bam"]

VAR_EDITING_COLS: tuple[str, ...] = (
    "chrom", "pos", "strand", "ref_base", "alt_base", "gene_id", "transcript_ids", "region", "coverage_min",
)

_COMPLEMENT: dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}
_VALID_BASES: frozenset[str] = frozenset(_COMPLEMENT)


def recover_editing_from_bam(  # noqa: PLR0913
    ldata: LongData,
    sites: pd.DataFrame,
    *,
    sample_col: str = "sample_name",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_base_quality: int = 0,
    min_reads_per_umi: int = 1,
    min_coverage: int = 1,
    strand: ReadStrand = None,
    write: bool = True,
) -> AnnData:
    """Count edited / unedited molecules per site and build ``mod["editing"]``.

    Parameters
    ----------
    ldata
        Container with BAM provenance; cells are ``ldata.obs.index``.
    sites
        Columns ``chrom`` / ``pos`` (1-based) / ``strand`` (``"+"`` or ``"-"``);
        optional ``ref_base`` (default ``"A"``), ``alt_base`` (default ``"G"``),
        ``gene_id``, ``transcript_ids``, ``region`` are carried into ``var``.
        Transcript-oriented ``(ref_base, alt_base)`` are complemented to the
        genomic forward strand on ``"-"`` sites (e.g., ``A>G`` counts ``T`` vs ``C``).
        A non-unique or integer index is replaced by
        ``"<chrom>:<pos>:<strand>:<ref>><alt>"``.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    cb_tag, ub_tag, min_mapq, min_base_quality, min_reads_per_umi
        BAM tags, MAPQ floor, Phred base-quality floor and minimum covering
        reads per molecule.
    min_coverage
        ``X`` is NaN where a cell holds fewer callable molecules than this at a site.
    strand
        Optional read orientation filter relative to each site's ``strand``:
        ``None`` (default; keep reads on both strands), ``"forward"`` (read
        strand matches site strand), or ``"reverse"`` (opposite).
    write
        Attach the result as ``ldata.mod["editing"]``.

    Returns
    -------
    AnnData
        Cells x sites: ``X`` = edited / (edited + unedited) (float32),
        ``layers["edited"]`` / ``["unedited"]`` (int32 CSR) and
        ``uns["recover_metrics"]``.
    """
    require_pysam()
    check_read_strand(strand)
    if min_mapq < 0:
        msg = f"min_mapq={min_mapq}; must be >= 0"
        raise ValueError(msg)
    if min_base_quality < 0:
        msg = f"min_base_quality={min_base_quality}; must be >= 0"
        raise ValueError(msg)
    if min_reads_per_umi < 1:
        msg = f"min_reads_per_umi={min_reads_per_umi}; must be >= 1"
        raise ValueError(msg)
    if min_coverage < 1:
        msg = f"min_coverage={min_coverage}; must be >= 1"
        raise ValueError(msg)
    if sites.empty:
        msg = "`sites` is empty"
        raise ValueError(msg)

    sites = _normalize_sites(sites)
    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    n_sites = len(sites)

    # Pre-group sites per chromosome sorted by 0-based position.
    # Each entry: (ref0, site_idx, u_base, e_base, site_strand_is_minus)
    sites_by_chrom: dict[str, list[tuple[int, int, str, str, bool]]] = defaultdict(list)
    for site_idx, (ch, pos1, st, rb, ab) in enumerate(zip(
        sites["chrom"], sites["pos"], sites["strand"], sites["ref_base"], sites["alt_base"], strict=True,
    )):
        is_minus = st == "-"
        u_base = _COMPLEMENT[rb] if is_minus else rb
        e_base = _COMPLEMENT[ab] if is_minus else ab
        sites_by_chrom[ch].append((int(pos1) - 1, site_idx, u_base, e_base, is_minus))
    for bucket in sites_by_chrom.values():
        bucket.sort()

    ed_rows: list[int] = []
    ed_cols: list[int] = []
    ed_data: list[int] = []
    un_rows: list[int] = []
    un_cols: list[int] = []
    un_data: list[int] = []
    metrics: dict[str, int] = defaultdict(int)

    for bam_path in ctx.paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True) as bh:
            cmap = bh.chrom_map(list(sites_by_chrom))
            bc_map = ctx.bc_map_for(bam_path)
            for user_chrom, chrom_sites in sites_by_chrom.items():
                bam_chrom = cmap.get(user_chrom)
                if bam_chrom is None:
                    metrics["site_skipped_no_chrom"] += len(chrom_sites)
                    continue
                _scan_editing_chrom(
                    bh,
                    bam_chrom=bam_chrom,
                    chrom_sites=chrom_sites,
                    bam_bc_to_cell=bc_map,
                    cell_to_idx=ctx.cell_to_idx,
                    min_mapq=min_mapq,
                    min_base_quality=min_base_quality,
                    min_reads_per_umi=min_reads_per_umi,
                    strand_mode=strand,
                    ed_triplets=(ed_rows, ed_cols, ed_data),
                    un_triplets=(un_rows, un_cols, un_data),
                    metrics=metrics,
                )

    shape = (ctx.n_cells, n_sites)
    edited_csr = sp.csr_matrix(
        (np.asarray(ed_data, dtype=np.int32), (np.asarray(ed_rows, dtype=np.int32), np.asarray(ed_cols, dtype=np.int32))),
        shape=shape, dtype=np.int32,
    )
    edited_csr.sum_duplicates()
    unedited_csr = sp.csr_matrix(
        (np.asarray(un_data, dtype=np.int32), (np.asarray(un_rows, dtype=np.int32), np.asarray(un_cols, dtype=np.int32))),
        shape=shape, dtype=np.int32,
    )
    unedited_csr.sum_duplicates()

    total_csr = (edited_csr + unedited_csr).tocsr()
    total_csr.eliminate_zeros()

    # Build ratio array with a single float32 allocation (zero extra dense int64 matrices).
    ratio = np.full(shape, np.nan, dtype=np.float32)
    if total_csr.nnz:
        tot_coo = total_csr.tocoo()
        ok = tot_coo.data >= min_coverage
        if ok.any():
            r_ok = tot_coo.row[ok]
            c_ok = tot_coo.col[ok]
            t_ok = tot_coo.data[ok].astype(np.float32)
            e_ok = np.asarray(edited_csr[r_ok, c_ok], dtype=np.float32).ravel()
            ratio[r_ok, c_ok] = e_ok / t_ok

    adata = AnnData(
        X=ratio,
        obs=pd.DataFrame(index=pd.Index(ctx.cells, name=None)),
        var=_build_editing_var(sites, total_csr, n_cells=ctx.n_cells),
        layers={"edited": edited_csr, "unedited": unedited_csr},
    )
    adata.uns["recover_metrics"] = dict(metrics)
    if write:
        ldata.mod["editing"] = adata
    return adata


def _normalize_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """Typed ``chrom``/``pos``/``strand``/``ref_base``/``alt_base`` with a unique string index."""
    sites = sites.copy()
    missing = [c for c in ("chrom", "pos", "strand") if c not in sites.columns]
    if missing:
        msg = f"`sites` is missing required column(s) {missing!r}"
        raise ValueError(msg)
    sites["chrom"] = sites["chrom"].astype(str)
    sites["pos"] = sites["pos"].astype(int)
    if (sites["pos"] < 1).any():
        msg = "sites['pos'] must be 1-based (>= 1)"
        raise ValueError(msg)
    sites["strand"] = sites["strand"].astype(str)
    bad = ~sites["strand"].isin(["+", "-"])
    if bad.any():
        msg = f"{int(bad.sum())} site(s) have an unparseable strand (expected '+' or '-')"
        raise ValueError(msg)
    sites["ref_base"] = sites["ref_base"].astype(str).str.upper() if "ref_base" in sites.columns else "A"
    sites["alt_base"] = sites["alt_base"].astype(str).str.upper() if "alt_base" in sites.columns else "G"
    bad_base = (~sites["ref_base"].isin(_VALID_BASES)) | (~sites["alt_base"].isin(_VALID_BASES)) | (sites["ref_base"] == sites["alt_base"])
    if bad_base.any():
        msg = f"{int(bad_base.sum())} site(s) have invalid ref_base/alt_base (expected distinct single bases in A/C/G/T)"
        raise ValueError(msg)
    if not sites.index.is_unique or sites.index.dtype.kind in "iu":
        sites.index = pd.Index(
            [f"{c}:{p}:{s}:{r}>{a}" for c, p, s, r, a in zip(
                sites["chrom"], sites["pos"], sites["strand"], sites["ref_base"], sites["alt_base"], strict=True,
            )],
            name=None,
        )
        if not sites.index.is_unique:
            msg = "(chrom, pos, strand, ref, alt) tuples are not unique; deduplicate `sites` first"
            raise ValueError(msg)
    else:
        sites.index = pd.Index(sites.index.astype(str), name=None)
    return sites


def _sparse_col_min(total_csr: sp.csr_matrix, n_cells: int) -> np.ndarray:
    """Column-wise minimum across ``n_cells`` rows strictly from sparse CSC (O(nnz), zero dense allocation)."""
    n_sites = total_csr.shape[1]
    if n_cells == 0 or n_sites == 0:
        return np.zeros(n_sites, dtype=np.int64)
    csc = total_csr.tocsc()
    out = np.zeros(n_sites, dtype=np.int64)
    indptr = csc.indptr
    data = csc.data
    for j in range(n_sites):
        s, e = int(indptr[j]), int(indptr[j + 1])
        if e - s == n_cells:
            out[j] = int(data[s:e].min())
    return out


def _build_editing_var(sites: pd.DataFrame, total_csr: sp.csr_matrix, *, n_cells: int) -> pd.DataFrame:
    var = pd.DataFrame(index=pd.Index(sites.index, name=None))
    for col in ("chrom", "pos", "strand", "ref_base", "alt_base"):
        var[col] = sites[col].to_numpy()
    for col in ("gene_id", "transcript_ids", "region"):
        var[col] = sites[col].to_numpy() if col in sites.columns else ""
    var["coverage_min"] = _sparse_col_min(total_csr, n_cells)
    return var[list(VAR_EDITING_COLS)]





def _call_sites_on_read(
    read,
    chrom_sites: list[tuple[int, int, str, str, bool]],
    lo: int,
    hi: int,
    *,
    min_base_quality: int,
) -> list[tuple[int, str | None]]:
    """Two-pointer CIGAR scan returning ``(local_idx, base_or_None)`` for matched bases and deletions.

    CIGAR ``N`` intron skips are NOT emitted (spliced-out introns do not cover intronic sites).
    """
    cigar = read.cigartuples
    seq = read.query_sequence
    if not cigar or seq is None:
        return []
    quals = read.query_qualities if min_base_quality > 0 else None
    out: list[tuple[int, str | None]] = []
    rpos = read.reference_start
    qpos = 0
    idx = lo
    seq_len = len(seq)

    for op, length in cigar:
        if idx >= hi:
            break
        if op in (0, 7, 8):  # M, =, X
            rend = rpos + length
            while idx < hi and chrom_sites[idx][0] < rend:
                spos = chrom_sites[idx][0]
                if spos >= rpos:
                    q = qpos + (spos - rpos)
                    if q < seq_len and (quals is None or quals[q] >= min_base_quality):
                            b = seq[q].upper()
                            out.append((idx, b if b in _VALID_BASES else None))
                idx += 1
            rpos = rend
            qpos += length
        elif op == 2:  # D (deletion covers locus without base)
            rend = rpos + length
            while idx < hi and chrom_sites[idx][0] < rend:
                if chrom_sites[idx][0] >= rpos:
                    out.append((idx, None))
                idx += 1
            rpos = rend
        elif op == 3:  # N (intron skip: advance without emitting coverage)
            rend = rpos + length
            while idx < hi and chrom_sites[idx][0] < rend:
                idx += 1
            rpos = rend
        elif op in (1, 4):  # I, S
            qpos += length
    return out


def _scan_editing_chrom(  # noqa: PLR0913
    bh: BamHandle,
    *,
    bam_chrom: str,
    chrom_sites: list[tuple[int, int, str, str, bool]],
    bam_bc_to_cell: dict[str, str],
    cell_to_idx: dict[str, int],
    min_mapq: int,
    min_base_quality: int,
    min_reads_per_umi: int,
    strand_mode: ReadStrand,
    ed_triplets: tuple[list[int], list[int], list[int]],
    un_triplets: tuple[list[int], list[int], list[int]],
    metrics: dict[str, int],
) -> None:
    """Single-pass merged-interval scan over one chromosome's editing sites."""
    positions = [entry[0] for entry in chrom_sites]
    intervals = merge_intervals(((p, p + 1) for p in positions), gap=2000)

    # Active per-local-site evidence & read_totals; flushed as soon as reads pass a site.
    site_evidence: dict[int, dict[tuple[str, str], dict[str, int]]] = {}
    site_totals: dict[int, dict[tuple[str, str], int]] = {}
    ed_rows, ed_cols, ed_data = ed_triplets
    un_rows, un_cols, un_data = un_triplets

    def _flush_sites(max_pos: int | None) -> None:
        done = [li for li in site_totals if max_pos is None or chrom_sites[li][0] < max_pos]
        for li in done:
            _pos0, site_idx, u_base, e_base, _is_minus = chrom_sites[li]
            ev = site_evidence.pop(li, {})
            rt = site_totals.pop(li)
            vote_counts, vote_metrics = umi_majority_vote(
                ev, min_reads_per_umi=min_reads_per_umi, umi_read_totals=rt, strict_majority=True,
            )
            for (cell, base), n in vote_counts.items():
                ci = cell_to_idx[cell]
                if base == u_base:
                    un_rows.append(ci)
                    un_cols.append(site_idx)
                    un_data.append(n)
                elif base == e_base:
                    ed_rows.append(ci)
                    ed_cols.append(site_idx)
                    ed_data.append(n)
                else:
                    metrics["umi_non_target_base"] += n
            for k, v in vote_metrics.items():
                metrics[k] += v

    prev_fetch_end = -1
    running_max_end = -1
    for iv_lo, iv_hi in intervals:
        if iv_lo >= running_max_end and site_totals:
            _flush_sites(iv_lo)
        for read, cell, umi in iter_reads(
            bh,
            region=(bam_chrom, iv_lo, iv_hi),
            bam_bc_to_cell=bam_bc_to_cell,
            min_mapq=min_mapq,
            drop_no_umi=True,
            min_start=prev_fetch_end,
            metrics=metrics,
        ):
            r_start = read.reference_start
            r_end = read.reference_end
            running_max_end = max(running_max_end, r_end)
            lo = bisect_left(positions, r_start)
            hi = bisect_left(positions, r_end)
            if lo >= hi:
                continue
            calls = _call_sites_on_read(read, chrom_sites, lo, hi, min_base_quality=min_base_quality)
            if not calls:
                continue
            key = (cell, umi)
            r_rev = read.is_reverse
            for li, base in calls:
                if strand_mode is not None:
                    site_is_minus = chrom_sites[li][4]
                    want_rev = site_is_minus if strand_mode == "forward" else (not site_is_minus)
                    if r_rev != want_rev:
                        metrics["reads_wrong_strand"] += 1
                        continue
                rt = site_totals.get(li)
                if rt is None:
                    rt = site_totals[li] = defaultdict(int)
                rt[key] += 1
                if base is None:
                    metrics["reads_with_deletion_or_skip"] += 1
                    continue
                ev = site_evidence.get(li)
                if ev is None:
                    ev = site_evidence[li] = defaultdict(lambda: defaultdict(int))
                ev[key][base] += 1
        prev_fetch_end = iv_hi

    if site_totals:
        _flush_sites(None)
