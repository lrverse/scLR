"""Thin wrappers over :mod:`pysam.AlignmentFile`: open, iterate, pool, map contig names."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from operator import itemgetter
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr.bam._pysam import require_pysam
from sclr.bam._umi import _MISSING_TAGS

T = TypeVar("T")

#: Shared SAM alignment exclusion mask: unmapped (0x4), secondary (0x100),
#: QC-fail (0x200), and supplementary (0x800). PCR-duplicate (0x400) is kept
#: unmasked because sclr.bam performs UMI-level deduplication.
_SKIP_FLAGS: int = 0x4 | 0x100 | 0x200 | 0x800

_MITO_ALIASES: tuple[str, ...] = ("chrM", "MT", "chrMT", "M")


def build_chrom_map(
    bam_references: Iterable[str],
    user_chroms: Iterable[str],
) -> dict[str, str | None]:
    """Map each caller-side chromosome name to the BAM contig it denotes.

    Tries, in order: exact match, strip ``chr``, add ``chr``, and symmetric
    mitochondrial aliases (``chrM``/``MT``/``chrMT``/``M``). A name with no
    match maps to ``None``; callers decide whether to skip or raise.
    """
    bam_set = bam_references if isinstance(bam_references, (set, frozenset)) else set(bam_references)
    out: dict[str, str | None] = {}
    for ch in user_chroms:
        if ch in bam_set:
            out[ch] = ch
        elif ch.startswith("chr") and ch[3:] in bam_set:
            out[ch] = ch[3:]
        elif not ch.startswith("chr") and ("chr" + ch) in bam_set:
            out[ch] = "chr" + ch
        elif ch in _MITO_ALIASES:
            out[ch] = next((alias for alias in _MITO_ALIASES if alias in bam_set), None)
        else:
            out[ch] = None
    return out


@dataclass(slots=True)
class BamHandle:
    """An open :class:`pysam.AlignmentFile` plus its barcode / UMI tag names."""

    path: Path
    cb_tag: str
    ub_tag: str | None
    _af: object = field(repr=False)
    references: tuple[str, ...] = field(repr=False, default=())
    _ref_set: frozenset[str] = field(repr=False, default=frozenset())

    def __post_init__(self) -> None:
        if self.references and not self._ref_set:
            self._ref_set = frozenset(self.references)

    def chrom_map(self, user_chroms: Iterable[str]) -> dict[str, str | None]:
        """``{user_chrom -> bam_contig_or_None}``; see :func:`build_chrom_map`."""
        return build_chrom_map(self._ref_set or self.references, user_chroms)

    def has_index(self) -> bool:
        """Whether the underlying BAM/CRAM has a usable index."""
        return bool(self._af.has_index())

    def close(self) -> None:
        self._af.close()

    def __enter__(self) -> BamHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def af(self) -> object:
        """The underlying :class:`pysam.AlignmentFile`."""
        return self._af


def open_bam(
    path: str | Path,
    *,
    cb_tag: str = "CB",
    ub_tag: str | None = "UB",
    mode: str = "rb",
    threads: int = 1,
    require_index: bool = False,
) -> BamHandle:
    """Open a BAM and return a :class:`BamHandle`.

    Parameters
    ----------
    path
        BAM file; ``fetch`` on a region needs an index next to it.
    cb_tag, ub_tag
        SAM tags carrying the cell barcode and UMI (``CB``/``UB`` for
        10x, ``BC``/``U8`` for sicelore; ``ub_tag=None`` skips UMI lookup).
    mode
        Forwarded to :class:`pysam.AlignmentFile`.
    threads
        BGZF decompression threads forwarded to :class:`pysam.AlignmentFile`.
    require_index
        If ``True``, verify that a ``.bai``/``.csi`` index is present and
        raise a descriptive :class:`ValueError` immediately if missing.
    """
    p = Path(path)
    if not p.exists():
        msg = f"BAM file not found: {p}"
        raise FileNotFoundError(msg)
    pysam = require_pysam()
    af = pysam.AlignmentFile(str(p), mode, threads=threads)
    if require_index and not af.has_index():
        af.close()
        msg = f"BAM {str(p)!r} has no index (.bai/.csi); run `samtools index {p}` first"
        raise ValueError(msg)
    refs = tuple(af.references)
    return BamHandle(
        path=p,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        _af=af,
        references=refs,
        _ref_set=frozenset(refs),
    )


def _bump(metrics: dict[str, int], key: str) -> None:
    metrics[key] = metrics.get(key, 0) + 1


def iter_reads(
    bam: BamHandle,
    *,
    bam_bc_to_cell: dict[str, T],
    region: tuple[str, int, int] | None = None,
    min_mapq: int = 0,
    want_reverse: bool | None = None,
    drop_no_umi: bool = False,
    min_start: int | None = None,
    metrics: dict[str, int] | None = None,
) -> Iterator[tuple[object, T, str]]:
    """Yield ``(read, cell_name, umi)`` for the reads that pass the shared filters.

    Unmapped, secondary, QC-fail, supplementary, and CIGAR-less alignments,
    reads below ``min_mapq``, wrong-strand reads (when ``want_reverse`` is
    given), reads without a valid barcode tag, and reads whose barcode is not
    in ``bam_bc_to_cell`` are dropped. Known missing-tag placeholders
    (``""``, ``"-"``, ``"*"``, ``"."``) are treated as missing.

    Parameters
    ----------
    bam
        Open :class:`BamHandle`.
    bam_bc_to_cell
        ``{bam_barcode -> cell_name}``.
    region
        ``(bam_chrom, start_0based, end_0based_exclusive)``; ``None``
        rewinds and walks the whole file.
    min_mapq
        Minimum mapping quality.
    want_reverse
        When not ``None``, keep only reads with ``read.is_reverse == want_reverse``.
    drop_no_umi
        Drop reads without a UMI instead of yielding them with ``umi == ""``.
    metrics
        Tallies ``reads_total``, ``reads_skipped_flag``,
        ``reads_skipped_mapq``, ``reads_wrong_strand``, ``reads_no_bc``,
        ``reads_bc_filtered`` and ``reads_no_umi``.
    """
    if region is None:
        bam.af.reset()
        read_iter = bam.af
    else:
        chrom, start, end = region
        if chrom not in bam._ref_set:
            msg = f"region chrom {chrom!r} not in BAM references; translate via BamHandle.chrom_map first"
            raise ValueError(msg)
        if not bam.af.has_index():
            msg = f"BAM {str(bam.path)!r} has no index (.bai/.csi); run `samtools index {bam.path}` first"
            raise ValueError(msg)
        read_iter = bam.af.fetch(chrom, start, end)

    cb_tag = bam.cb_tag
    ub_tag = bam.ub_tag
    bc_get = bam_bc_to_cell.get
    skip_flags = _SKIP_FLAGS
    missing_tags = _MISSING_TAGS

    n_total = n_flag = n_mapq = n_strand = n_no_bc = n_bc_filt = n_no_umi = 0
    try:
        for read in read_iter:
            if min_start is not None and read.reference_start < min_start:
                continue
            n_total += 1
            if (read.flag & skip_flags) or read.reference_end is None:
                n_flag += 1
                continue
            if read.mapping_quality < min_mapq:
                n_mapq += 1
                continue
            if want_reverse is not None and read.is_reverse != want_reverse:
                n_strand += 1
                continue
            try:
                cb = read.get_tag(cb_tag)
            except KeyError:
                n_no_bc += 1
                continue
            if cb in missing_tags:
                n_no_bc += 1
                continue
            cell = bc_get(cb)
            if cell is None:
                n_bc_filt += 1
                continue
            if ub_tag is None:
                umi = ""
            else:
                try:
                    raw_umi = read.get_tag(ub_tag)
                except KeyError:
                    raw_umi = ""
                if raw_umi is None:
                    umi = ""
                elif isinstance(raw_umi, str):
                    umi = "" if raw_umi in missing_tags else raw_umi
                else:
                    umi = str(raw_umi)
                    if umi in missing_tags:
                        umi = ""
            if not umi:
                n_no_umi += 1
                if drop_no_umi:
                    continue
            yield read, cell, umi
    finally:
        if metrics is not None:
            for key, val in (
                ("reads_total", n_total),
                ("reads_skipped_flag", n_flag),
                ("reads_skipped_mapq", n_mapq),
                ("reads_wrong_strand", n_strand),
                ("reads_no_bc", n_no_bc),
                ("reads_bc_filtered", n_bc_filt),
                ("reads_no_umi", n_no_umi),
            ):
                if val:
                    metrics[key] = metrics.get(key, 0) + val


#: Read orientation relative to the transcript: ``"forward"`` (the read lies on
#: the transcript's strand — oriented long reads), ``"reverse"`` (it lies on
#: the opposite strand) or ``None`` (unoriented reads; both strands kept).
ReadStrand = Literal["forward", "reverse"] | None


def check_read_strand(strand: ReadStrand) -> None:
    """Raise unless ``strand`` is ``"forward"``, ``"reverse"`` or ``None``."""
    if strand not in ("forward", "reverse", None):
        msg = f"strand={strand!r}; expected 'forward', 'reverse' or None"
        raise ValueError(msg)


def require_gene_strands(genes: pd.DataFrame, *, reason: str) -> None:
    """Raise unless every gene of ``genes`` has a ``+`` or ``-`` strand; ``reason`` says why it is needed."""
    if "strand" not in genes.columns:
        msg = f"the genes table has no 'strand' column: {reason}"
        raise ValueError(msg)
    bad = ~genes["strand"].astype(str).isin(["+", "-"]).to_numpy()
    if bad.any():
        msg = (f"{int(bad.sum())} gene(s) have no '+'/'-' strand (e.g. {list(genes.index[bad][:3])!r}): {reason}. "
               "Leave them out, e.g. genes=catalog.genes.index[catalog.genes['strand'].isin(['+', '-'])]")
        raise ValueError(msg)


def _gene_wants_reverse(genes: pd.DataFrame, strand: ReadStrand) -> np.ndarray | None:
    """Per gene, whether its reads must be reverse-mapped; ``None`` keeps both strands."""
    check_read_strand(strand)
    if strand is None:
        return None
    require_gene_strands(genes, reason="their reads cannot be told from an antisense gene's (strand=None keeps both strands)")
    gene_strand = genes["strand"].astype(str).to_numpy()
    return (gene_strand == "-") if strand == "forward" else (gene_strand == "+")


def iter_gene_reads(
    ctx,
    genes: pd.DataFrame,
    *,
    strand: ReadStrand,
    cb_tag: str = "CB",
    ub_tag: str | None = "UB",
    min_mapq: int = 0,
    drop_no_umi: bool = False,
    metrics: dict[str, int] | None = None,
) -> Iterator[tuple[str, object, str, str]]:
    """Yield ``(gene_id, read, cell_name, umi)`` for the reads over each gene's locus, gene by gene.

    A gene's reads come out together — those of each BAM of ``ctx`` in turn,
    each in coordinate order within its BAM (note: coordinates reset at BAM
    boundaries) — and the genes in the order of ``genes``, so grouping on the
    gene id gives one group per gene. A read overlapping several loci is
    yielded once per locus. Every BAM is opened once, for the whole walk.
    """
    m = metrics if metrics is not None else {}
    want_reverse = _gene_wants_reverse(genes, strand)
    gene_ids = genes.index.astype(str)
    chroms = genes["chrom"].astype(str).to_numpy()
    starts = genes["start"].astype(int).to_numpy()
    ends = genes["end"].astype(int).to_numpy()
    with ExitStack() as stack:
        bams = []
        for path in ctx.paths:
            bh = stack.enter_context(open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag, require_index=True))
            bams.append((bh, ctx.bc_map_for(path), bh.chrom_map(set(chroms))))
        for k, (gene_id, chrom, start, end) in enumerate(zip(gene_ids, chroms, starts, ends, strict=True)):
            reverse = None if want_reverse is None else bool(want_reverse[k])
            for bh, bc_map, chrom_map in bams:
                bam_chrom = chrom_map[chrom]
                if bam_chrom is None:
                    _bump(m, f"gene_chrom_unmapped:{chrom}")
                    continue
                for read, cell, umi in iter_reads(
                    bh,
                    bam_bc_to_cell=bc_map,
                    region=(bam_chrom, max(0, start - 1), end),
                    min_mapq=min_mapq,
                    want_reverse=reverse,
                    drop_no_umi=drop_no_umi,
                    metrics=m,
                ):
                    yield gene_id, read, cell, umi


def collapse_umis(
    reads: Iterable[tuple[str, object, str, str]],
    extract: Callable[[object], T],
    *,
    metrics: dict[str, int] | None = None,
) -> list[tuple[str, str, T]]:
    """One ``(cell_name, umi, extract(read))`` per molecule of one gene's reads.

    ``reads`` are one gene's ``(gene_id, read, cell_name, umi)``, as
    :func:`iter_gene_reads` yields them. A (cell, UMI) is represented by its
    read with the longest reference span — the first of them on a tie —
    and only what ``extract`` takes from that read is held, so the reads
    are walked once and none is kept. The molecules come in the file order
    of their reads; a read without a UMI is a molecule of its own. The
    reads collapsed away are counted under ``metrics["reads_umi_dup"]``.
    """
    kept: dict[tuple[str, str], list] = {}            # (cell, umi) -> [span, position, extract]
    alone: list[tuple] = []                           # reads without a UMI: (position, cell, umi, extract)
    n_dup = 0
    for pos, (_gene, read, cell, umi) in enumerate(reads):
        rend = read.reference_end
        if rend is None:
            continue
        if not umi:
            alone.append((pos, cell, umi, extract(read)))
            continue
        span = rend - read.reference_start
        best = kept.get((cell, umi))
        if best is None:
            kept[(cell, umi)] = [span, pos, extract(read)]
            continue
        n_dup += 1
        if span > best[0]:
            best[:] = (span, pos, extract(read))
    if metrics is not None and n_dup:
        metrics["reads_umi_dup"] = metrics.get("reads_umi_dup", 0) + n_dup
    found = [(pos, cell, umi, x) for (cell, umi), (_span, pos, x) in kept.items()] + alone
    found.sort(key=itemgetter(0))
    return [(cell, umi, x) for _pos, cell, umi, x in found]


def resolve_n_jobs(n_jobs: int | None) -> int:
    """Resolve ``n_jobs`` (``None`` -> available CPUs) and validate ``>= 1``."""
    if n_jobs is None:
        n_jobs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if n_jobs < 1:
        msg = f"n_jobs must be >= 1, got {n_jobs}"
        raise ValueError(msg)
    return int(n_jobs)


def run_bam_pool(
    tasks: Sequence,
    worker_fn: Callable,
    *,
    init_fn: Callable,
    init_args: tuple,
    n_jobs: int | None,
    cleanup_fn: Callable[[], None] | None = None,
    ordered: bool = False,
) -> list:
    """Execute ``worker_fn`` across ``tasks`` in-process or in a process pool with guaranteed cleanup."""
    workers = min(resolve_n_jobs(n_jobs), len(tasks))
    if not tasks:
        return []
    if workers <= 1:
        init_fn(*init_args)
        try:
            return [worker_fn(t) for t in tasks]
        finally:
            if cleanup_fn is not None:
                cleanup_fn()
    methods = mp.get_all_start_methods()
    method = "fork" if sys.platform == "linux" and "fork" in methods else "spawn"
    with mp.get_context(method).Pool(workers, initializer=init_fn, initargs=init_args) as pool:
        it = pool.imap(worker_fn, tasks) if ordered else pool.imap_unordered(worker_fn, tasks)
        return list(it)


def proportion_within_gene(counts: sp.csr_matrix, gene_ids: np.ndarray) -> sp.csr_matrix:
    """Each feature's share of its gene's counts per cell in O(nnz), without dense allocation.

    Features with blank or missing ``gene_id`` stay 0.
    """
    gene_arr = pd.Series(gene_ids).fillna("").astype(str).to_numpy()
    has_gene = gene_arr != ""
    if counts.shape[1] == 0 or counts.nnz == 0 or not has_gene.any():
        return sp.csr_matrix(counts.shape, dtype=np.float32)
    codes, uniques = pd.factorize(gene_arr, sort=False)
    n_genes = len(uniques)
    csr = counts.tocsr()
    csr.sum_duplicates()
    rows = np.repeat(np.arange(csr.shape[0], dtype=np.int64), np.diff(csr.indptr))
    cols = csr.indices
    data = csr.data.astype(np.float64, copy=False)
    valid = has_gene[cols]
    if not valid.any():
        return sp.csr_matrix(counts.shape, dtype=np.float32)
    v_rows = rows[valid]
    v_cols = cols[valid]
    v_data = data[valid]
    keys = v_rows * n_genes + codes[v_cols]
    _, inv = np.unique(keys, return_inverse=True)
    denom = np.bincount(inv, weights=v_data)[inv]
    out_data = np.where(denom > 0, v_data / denom, 0.0).astype(np.float32)
    out = sp.csr_matrix((out_data, (v_rows, v_cols)), shape=counts.shape, dtype=np.float32)
    out.eliminate_zeros()
    return out


def _end_is_left(strand: str, end: Literal["5p", "3p"]) -> bool:
    """Whether the requested end of a ``strand`` gene is its genomic left end."""
    return (end == "5p" and strand == "+") or (end == "3p" and strand == "-")


def _end_position(read, *, strand: str, end: Literal["5p", "3p"]) -> int:
    """1-based inclusive genomic position of ``read``'s 5' or 3' end on ``strand``."""
    if _end_is_left(strand, end):
        return int(read.reference_start) + 1
    return int(read.reference_end)


def merge_intervals(intervals: Iterable[tuple[int, int]], *, gap: int = 0) -> list[tuple[int, int]]:
    """Merge sorted intervals whose separation is ``<= gap``."""
    out: list[tuple[int, int]] = []
    for lo, hi in sorted((int(a), int(b)) for a, b in intervals):
        if out and lo <= out[-1][1] + gap:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out
