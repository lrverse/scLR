"""Per-(cell, junction) molecule counts from the CIGAR-N introns of an upstream BAM.

The genome is walked in 10 Mb windows in parallel; the per-window (cell,
molecule, junction) triples are deduplicated globally with numpy, so a
molecule whose reads straddle a window boundary still votes once. Keys are
``"<chrom>:<start>-<end>:<strand>"`` over the 1-based inclusive intron span,
the catalog's own junction id.
"""

from __future__ import annotations

import atexit
import hashlib
import warnings
from array import array
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr.bam._blocks import _iter_introns, aligned_blocks
from sclr.bam._io import BamHandle, iter_reads, merge_intervals, open_bam, run_bam_pool
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context

__all__ = ["derive_junction_matrix"]

_WINDOW_BP = 10_000_000
_STRAND_MODES = ("forward", "reverse", "ts", "XS")
JunctionStrand = Literal["forward", "reverse", "ts", "XS"]


def derive_junction_matrix(  # noqa: PLR0913
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    junctions: pd.DataFrame | None = None,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_anchor: int = 0,
    min_reads_per_umi: int = 1,
    strand: JunctionStrand = "forward",
    n_jobs: int | None = None,
    write: bool = True,
) -> AnnData:
    """Count molecules per junction and build ``mod["junction"]``.

    Parameters
    ----------
    ldata
        Container with BAM provenance; cells are ``ldata.obs.index``.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    junctions
        Junctions to count, with ``chrom`` / ``start`` / ``end`` /
        ``strand`` over the 1-based inclusive intron span
        (``catalog.junctions`` works directly); the index becomes
        ``var_names`` and list-valued columns are left out of ``var``.
        ``None`` discovers junctions from the BAM, named after the
        catalog's chromosome style when a catalog is attached.
    cb_tag, ub_tag, min_mapq, min_reads_per_umi
        BAM tags, MAPQ floor and minimum supporting reads per ``(cell, UMI, junction)``.
    min_intron_size
        CIGAR-N skips shorter than this are not introns (sicelore's
        ``--MINIMUM_INTRON_LENGTH`` default).
    min_anchor
        Minimum merged exon-block overhang (bp) required on both sides of a
        CIGAR-N intron. ``0`` disables anchor filtering.
    strand
        How each spliced read's transcript strand is determined:
        ``"forward"`` (read alignment strand; oriented cDNA / dRNA),
        ``"reverse"`` (opposite to alignment strand),
        ``"ts"`` (minimap2 ``ts`` tag XOR ``read.is_reverse`` — for unoriented long reads),
        or ``"XS"`` (STAR/HISAT2 genomic ``XS`` tag).
    n_jobs
        Worker processes; ``None`` uses every CPU available, ``1`` runs
        in-process.
    write
        Attach the result as ``ldata.mod["junction"]``.

    Returns
    -------
    AnnData
        Cells x junctions, int32 ``X`` (also ``layers["counts"]``) and
        ``uns["recover_metrics"]``.
    """
    require_pysam()
    if min_mapq < 0:
        msg = f"min_mapq={min_mapq}; must be >= 0"
        raise ValueError(msg)
    if min_intron_size < 1:
        msg = f"min_intron_size={min_intron_size}; must be >= 1"
        raise ValueError(msg)
    if min_anchor < 0:
        msg = f"min_anchor={min_anchor}; must be >= 0"
        raise ValueError(msg)
    if min_reads_per_umi < 1:
        msg = f"min_reads_per_umi={min_reads_per_umi}; must be >= 1"
        raise ValueError(msg)
    if strand not in _STRAND_MODES:
        msg = f"strand={strand!r}; expected one of {_STRAND_MODES}"
        raise ValueError(msg)

    ctx = resolve_bam_context(ldata, sample_col=sample_col)

    if junctions is not None:
        junctions = _normalize_junctions(junctions)
        user_chroms = junctions["chrom"].unique().tolist()
    elif ldata.catalog is not None:
        user_chroms = ldata.catalog.genes["chrom"].astype(str).unique().tolist()
    else:
        user_chroms = []

    layouts = [
        _BamLayout.read(path, cb_tag=cb_tag, ub_tag=ub_tag, user_chroms=user_chroms,
                        require=junctions is not None)
        for path in ctx.paths
    ]
    chrom_codes = {name: i for i, name in enumerate(sorted({n for lo in layouts for n in lo.user_names}))}

    supplied = None
    if junctions is not None:
        supplied = _SuppliedSet(
            chrom=junctions["chrom"].to_numpy(dtype=object),
            start=junctions["start"].to_numpy(dtype=np.int64),
            end=junctions["end"].to_numpy(dtype=np.int64),
            strand=(junctions["strand"].to_numpy() == "-").astype(np.int8),
        )
    scan = _Scan(
        bam_bc_to_cell=ctx.bc_by_path,
        cell_to_idx=ctx.cell_to_idx,
        cb_tag=cb_tag, ub_tag=ub_tag,
        min_mapq=min_mapq, min_intron_size=min_intron_size, min_anchor=min_anchor,
        strand_mode=strand,
        user_to_bam={lo.path: lo.user_to_bam for lo in layouts},
        supplied=supplied,
        count_reads=min_reads_per_umi > 1,
    )
    tasks = [
        (lo.path, contig, s, e, prev_end)
        for lo in layouts
        for contig, s, e, prev_end in lo.windows(supplied=supplied)
    ]
    results = run_bam_pool(
        tasks, _scan_window, init_fn=_init_worker, init_args=(scan,),
        n_jobs=n_jobs, cleanup_fn=_cleanup_worker,
    )

    metrics: dict[str, int] = {}
    for r in results:
        for k, v in r.metrics.items():
            metrics[k] = metrics.get(k, 0) + v

    cell = np.concatenate([r.cell for r in results]) if results else np.zeros(0, np.int64)
    umi = np.concatenate([r.umi for r in results]) if results else np.zeros(0, np.int64)
    occ_reads = np.concatenate([r.occ_reads for r in results]) if (results and min_reads_per_umi > 1) else None

    if supplied is not None:
        col = np.concatenate([r.col for r in results]) if results else np.zeros(0, np.int64)
        jc_keys = junctions.index.tolist()
        discovered: list[tuple[str, int, int, str]] = []
    else:
        tid_to_code = {
            lo.path: np.asarray([chrom_codes[n] for n in lo.user_names], np.int32)
            for lo in layouts
        }
        chrom_code = np.concatenate([tid_to_code[r.path][r.tid] for r in results]) if results else np.zeros(0, np.int32)
        start = np.concatenate([r.start for r in results]) if results else np.zeros(0, np.int64)
        end = np.concatenate([r.end for r in results]) if results else np.zeros(0, np.int64)
        st_arr = np.concatenate([r.strand for r in results]) if results else np.zeros(0, np.int8)
        col, (u_chrom, u_start, u_end, u_strand) = _group_ids(chrom_code, start, end, st_arr)
        code_to_name = {i: n for n, i in chrom_codes.items()}
        discovered = [
            (code_to_name[int(c)], int(s), int(e), "-" if st else "+")
            for c, s, e, st in zip(u_chrom, u_start, u_end, u_strand, strict=True)
        ]
        jc_keys = [f"{c}:{s}-{e}:{st}" for c, s, e, st in discovered]
    n_jc = len(jc_keys)

    g_ids, (cell, umi, col) = _group_ids(cell, umi, col)
    metrics["umi_below_min_reads"] = 0
    if min_reads_per_umi > 1 and len(cell):
        total_reads = np.bincount(g_ids, weights=occ_reads, minlength=len(cell))
        keep = total_reads >= min_reads_per_umi
        metrics["umi_below_min_reads"] = int((~keep).sum())
        cell, umi, col = cell[keep], umi[keep], col[keep]
    metrics["n_umi_junction_pairs"] = len(col)
    # (cell, umi, col) is already lexicographically sorted by (cell, umi)
    metrics["n_umis"] = (
        1 + int(np.count_nonzero((cell[1:] != cell[:-1]) | (umi[1:] != umi[:-1])))
        if len(cell)
        else 0
    )

    packed = cell.astype(np.int64) * max(n_jc, 1) + col.astype(np.int64)
    packed_u, counts = np.unique(packed, return_counts=True)
    counts_csr = sp.csr_matrix(
        (counts.astype(np.int32), (packed_u // max(n_jc, 1), packed_u % max(n_jc, 1))),
        shape=(ctx.n_cells, n_jc), dtype=np.int32,
    )

    var = _build_junction_var(jc_keys, junctions, discovered)
    obs = pd.DataFrame(index=pd.Index(ctx.cells, name=None))
    adata = AnnData(
        X=counts_csr,
        obs=obs,
        var=var,
        layers={"counts": counts_csr.copy()},
    )
    adata.uns["recover_metrics"] = metrics

    if write:
        ldata.mod["junction"] = adata
    return adata


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _normalize_junctions(jc: pd.DataFrame) -> pd.DataFrame:
    jc = jc.copy()
    for col in ("chrom", "start", "end", "strand"):
        if col not in jc.columns:
            msg = f"`junctions` is missing column {col!r}"
            raise ValueError(msg)
    jc["chrom"] = jc["chrom"].astype(str)
    jc["start"] = jc["start"].astype(int)
    jc["end"] = jc["end"].astype(int)
    jc["strand"] = jc["strand"].astype(str)
    bad_strand = ~jc["strand"].isin(["+", "-"])
    if bad_strand.any():
        bad_vals = jc.loc[bad_strand, "strand"].unique()[:3].tolist()
        msg = f"{int(bad_strand.sum())} junction(s) have invalid strand {bad_vals!r}; expected '+' or '-'"
        raise ValueError(msg)
    bad_span = jc["start"] > jc["end"]
    if bad_span.any():
        msg = f"{int(bad_span.sum())} junction(s) have start > end"
        raise ValueError(msg)
    coord_keys = pd.Index(
        [
            f"{c}:{s}-{e}:{st}"
            for c, s, e, st in zip(jc["chrom"], jc["start"], jc["end"], jc["strand"], strict=True)
        ],
        name=None,
    )
    if not coord_keys.is_unique:
        msg = "(chrom, start, end, strand) tuples are not unique; deduplicate `junctions` first"
        raise ValueError(msg)
    if not jc.index.is_unique or jc.index.dtype.kind in "iu":
        jc.index = coord_keys
    else:
        jc.index = pd.Index(jc.index.astype(str), name=None)
    return jc


def _check_contigs(bh: BamHandle, chrom_map: dict[str, str | None], *, require: bool) -> None:
    """With ``require`` (a supplied junction table), unmatched chromosomes warn and an entirely unmatched table raises."""
    missing = [u for u, b in chrom_map.items() if b is None]
    if require and missing:
        if len(missing) == len(chrom_map):
            msg = (
                f"none of the junction chromosomes {missing[:3]}... match a contig of "
                f"{bh.path.name} (contigs start {list(bh.references[:3])})"
            )
            raise ValueError(msg)
        warnings.warn(
            f"{len(missing)} junction chromosome(s) have no contig in {bh.path.name} "
            f"(e.g. {missing[:3]}); their junctions stay at zero.",
            stacklevel=3,
        )


def _build_junction_var(
    jc_keys: list[str],
    supplied: pd.DataFrame | None,
    discovered: list[tuple[str, int, int, str]],
) -> pd.DataFrame:
    """``var`` from the supplied table (scalar columns only) or the discovered coordinates."""
    var = pd.DataFrame(index=pd.Index(jc_keys, name=None))
    if supplied is not None:
        for col in supplied.columns:
            values = supplied[col]
            if not values.map(lambda v: isinstance(v, (list, tuple, set, np.ndarray))).any():
                var[col] = values.to_numpy()
        return var
    for i, col in enumerate(("chrom", "start", "end", "strand")):
        var[col] = [t[i] for t in discovered]
    return var


# ---------------------------------------------------------------------------
# Parallel window scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SuppliedSet:
    """The junction table to count, as arrays (strand: 0 = ``+``, 1 = ``-``)."""

    chrom: np.ndarray
    start: np.ndarray
    end: np.ndarray
    strand: np.ndarray


@dataclass(frozen=True)
class _BamLayout:
    """One BAM's contigs, their lengths and their names in the caller's style."""

    path: str
    references: tuple[str, ...]
    lengths: tuple[int, ...]
    user_names: tuple[str, ...]          # per tid: the caller-side chromosome name
    user_to_bam: dict[str, str]          # caller-side name -> BAM contig

    @classmethod
    def read(cls, path: str, *, cb_tag: str, ub_tag: str, user_chroms: list[str],
             require: bool) -> _BamLayout:
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True) as bh:
            chrom_map = bh.chrom_map(user_chroms)
            _check_contigs(bh, chrom_map, require=require)
            rename = {b: u for u, b in chrom_map.items() if b is not None and b != u}
            return cls(
                path=path,
                references=tuple(bh.references),
                lengths=tuple(int(n) for n in bh.af.lengths),
                user_names=tuple(rename.get(r, r) for r in bh.references),
                user_to_bam={u: b for u, b in chrom_map.items() if b is not None},
            )

    def windows(self, *, supplied: _SuppliedSet | None):
        if supplied is None:
            for contig, length in zip(self.references, self.lengths, strict=True):
                for start in range(0, length, _WINDOW_BP):
                    yield contig, start, min(start + _WINDOW_BP, length), start
            return
        # Targeted supplied mode: merge intervals around supplied junctions per contig
        # and track prev_end for exact single-visit deduplication without scanning empty deserts.
        length_of = dict(zip(self.references, self.lengths, strict=True))
        by_contig: dict[str, list[tuple[int, int]]] = {}
        for ch, s, e in zip(supplied.chrom.tolist(), supplied.start.tolist(), supplied.end.tolist(), strict=True):
            bch = self.user_to_bam.get(ch)
            if bch is not None:
                c_len = length_of[bch]
                by_contig.setdefault(bch, []).append((max(0, int(s) - 1), min(c_len, int(e) + 1)))
        for contig in self.references:
            raw = by_contig.get(contig)
            if not raw:
                continue
            prev_end = 0
            for lo, hi in merge_intervals(raw, gap=50_000):
                for start in range(lo, hi, _WINDOW_BP):
                    end = min(start + _WINDOW_BP, hi)
                    yield contig, start, end, prev_end
                    prev_end = end


@dataclass
class _Scan:
    """Everything a worker needs; sent once per worker, never per window."""

    bam_bc_to_cell: dict[str, dict[str, str]]  # per BAM path (see BamContext)
    cell_to_idx: dict[str, int]
    cb_tag: str
    ub_tag: str
    min_mapq: int
    min_intron_size: int
    min_anchor: int
    strand_mode: JunctionStrand
    user_to_bam: dict[str, dict[str, str]]
    supplied: _SuppliedSet | None
    count_reads: bool                           # tally reads per (cell, umi, junction)
    handles: dict[str, BamHandle] = field(default_factory=dict, repr=False)
    key_to_col: dict[str, dict] = field(default_factory=dict, repr=False)

    def handle(self, path: str) -> BamHandle:
        if path not in self.handles:
            self.handles[path] = open_bam(path, cb_tag=self.cb_tag, ub_tag=self.ub_tag)
        return self.handles[path]

    def columns_for(self, path: str) -> dict | None:
        """``{(tid, start, end, strand) -> column}`` for the supplied set, per BAM."""
        if self.supplied is None:
            return None
        if path not in self.key_to_col:
            tid_of = {name: i for i, name in enumerate(self.handle(path).references)}
            user_to_bam = self.user_to_bam[path]
            sup = self.supplied
            lookup = {}
            for i, (chrom, s, e, st) in enumerate(zip(
                sup.chrom.tolist(), sup.start.tolist(), sup.end.tolist(), sup.strand.tolist(), strict=True,
            )):
                bam_name = user_to_bam.get(chrom)
                if bam_name is not None:
                    lookup[(tid_of[bam_name], s, e, st)] = i
            self.key_to_col[path] = lookup
        return self.key_to_col[path]


@dataclass(frozen=True)
class _WindowResult:
    path: str
    cell: np.ndarray
    umi: np.ndarray
    col: np.ndarray
    tid: np.ndarray
    start: np.ndarray
    end: np.ndarray
    strand: np.ndarray
    occ_reads: np.ndarray
    metrics: dict[str, int]


_SCAN: _Scan | None = None
_ATEXIT_REGISTERED = False


def _cleanup_worker() -> None:
    global _SCAN  # noqa: PLW0603
    if _SCAN is not None:
        for bh in _SCAN.handles.values():
            bh.close()
        _SCAN.handles.clear()
        _SCAN = None


def _init_worker(scan: _Scan) -> None:
    global _SCAN, _ATEXIT_REGISTERED  # noqa: PLW0603
    _SCAN = scan
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_worker)
        _ATEXIT_REGISTERED = True


_UMI_TRANSLATE = str.maketrans("ACGT", "0123")


def _umi_code(umi: str) -> int:
    """Deterministic int64 code of a UMI: non-negative 2-bit ACGT (<=31 nt) or disjoint negative hash."""
    if len(umi) <= 31 and not umi.strip("ACGT"):
        return (1 << (2 * len(umi))) | int(umi.translate(_UMI_TRANSLATE), 4)
    h = int.from_bytes(hashlib.blake2b(umi.encode(), digest_size=8).digest(), "big") >> 1
    return ~h


def _read_strand_code(read, mode: JunctionStrand) -> int | None:
    """0 for '+', 1 for '-', or None if the requested strand tag is missing/invalid."""
    if mode == "forward":
        return 1 if read.is_reverse else 0
    if mode == "reverse":
        return 0 if read.is_reverse else 1
    try:
        tag = read.get_tag(mode)
    except KeyError:
        return None
    if tag not in ("+", "-"):
        return None
    if mode == "XS":
        return 1 if tag == "-" else 0
    # minimap2 ts:A:+/- is transcript strand relative to alignment orientation
    return int((tag == "-") ^ read.is_reverse)


def _extract_introns(read, *, min_intron_size: int, min_anchor: int) -> list[tuple[int, int]]:
    """Extract 1-based inclusive introns, optionally enforcing merged-block overhang ``min_anchor``."""
    if min_anchor <= 0:
        return list(_iter_introns(read, min_intron_size))
    blocks = aligned_blocks(read, min_intron_size=min_intron_size)
    if len(blocks) < 2:
        return []
    return [
        (e0 + 1, s1)
        for (s0, e0), (s1, e1) in pairwise(blocks)
        if (e0 - s0) >= min_anchor and (e1 - s1) >= min_anchor
    ]


def _scan_window(task: tuple[str, str, int, int, int]) -> _WindowResult:
    """Collect (cell, molecule, junction) occurrences for reads starting at/after ``prev_end``."""
    path, contig, start, end, prev_end = task
    scan = _SCAN
    assert scan is not None
    bh = scan.handle(path)
    key_to_col = scan.columns_for(path)
    cell_to_idx = scan.cell_to_idx
    min_intron_size = scan.min_intron_size
    min_anchor = scan.min_anchor
    strand_mode = scan.strand_mode
    count_reads = scan.count_reads

    cell_a = array("i")
    umi_a = array("q")
    col_a = array("i")
    tid_a = array("i")
    s_a = array("i")
    e_a = array("i")
    st_a = array("b")
    n_reads = n_spliced = n_not_in_set = n_no_strand = 0

    for read, cell, umi in iter_reads(
        bh, bam_bc_to_cell=scan.bam_bc_to_cell[path], region=(contig, start, end),
        min_mapq=scan.min_mapq, drop_no_umi=True, min_start=prev_end,
    ):
        n_reads += 1
        cigar = read.cigarstring
        if cigar is None or "N" not in cigar:
            continue
        introns = _extract_introns(read, min_intron_size=min_intron_size, min_anchor=min_anchor)
        if not introns:
            continue
        strand = _read_strand_code(read, strand_mode)
        if strand is None:
            n_no_strand += 1
            continue
        n_spliced += 1
        ci = cell_to_idx[cell]
        uc = _umi_code(umi)
        tid = read.reference_id
        if key_to_col is None:
            for s, e in introns:
                cell_a.append(ci)
                umi_a.append(uc)
                tid_a.append(tid)
                s_a.append(s)
                e_a.append(e)
                st_a.append(strand)
        else:
            for s, e in introns:
                col = key_to_col.get((tid, s, e, strand))
                if col is None:
                    n_not_in_set += 1
                    continue
                cell_a.append(ci)
                umi_a.append(uc)
                col_a.append(col)

    cell = np.frombuffer(cell_a, dtype=np.int32).astype(np.int64, copy=False)
    umi = np.frombuffer(umi_a, dtype=np.int64)
    if key_to_col is None:
        g_ids, (cell, umi, tid, s, e, st) = _group_ids(
            cell, umi,
            np.frombuffer(tid_a, dtype=np.int32),
            np.frombuffer(s_a, dtype=np.int32).astype(np.int64, copy=False),
            np.frombuffer(e_a, dtype=np.int32).astype(np.int64, copy=False),
            np.frombuffer(st_a, dtype=np.int8),
        )
        col = np.zeros(0, np.int64)
    else:
        g_ids, (cell, umi, col) = _group_ids(cell, umi, np.frombuffer(col_a, dtype=np.int32).astype(np.int64, copy=False))
        tid = np.zeros(0, np.int32)
        s = e = np.zeros(0, np.int64)
        st = np.zeros(0, np.int8)
    occ_reads = np.bincount(g_ids, minlength=len(cell)).astype(np.int32) if count_reads else np.zeros(0, np.int32)
    win_metrics = {"reads_used": n_reads, "reads_spliced": n_spliced, "junctions_not_in_set": n_not_in_set}
    if n_no_strand:
        win_metrics["reads_no_strand_tag"] = n_no_strand
    return _WindowResult(path, cell, umi, col, tid, s, e, st, occ_reads, win_metrics)


def _group_ids(*cols: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Dense group id per row under the sorted order of ``cols``, plus the unique rows."""
    if len(cols[0]) == 0:
        return np.zeros(0, np.int64), [c[:0] for c in cols]
    order = np.lexsort(cols[::-1])
    sorted_cols = [c[order] for c in cols]
    new = np.ones(len(order), dtype=bool)
    new[1:] = np.any([c[1:] != c[:-1] for c in sorted_cols], axis=0)
    ids_sorted = np.cumsum(new) - 1
    ids = np.empty(len(order), np.int64)
    ids[order] = ids_sorted
    return ids, [c[new] for c in sorted_cols]
