"""Derive a per-(cell, junction) count matrix from an upstream BAM.

CIGAR-N intron pass over the BAM, with one vote per ``(cell, UMI)`` —
needed because FLAMES / IsoQuant / wf-single-cell don't emit junction
matrices directly. The genome is walked in windows, in parallel, and the
per-window (cell, molecule, junction) triples are deduplicated globally
with numpy, so a molecule whose reads straddle a window boundary still
votes once.

Junction key: ``"<chrom>:<start>-<end>:<strand>"`` over the 1-based
inclusive intron span — the catalog's own junction id — so a BAM-derived
matrix lines up with ``catalog.junctions`` (and STAR ``SJ.out.tab``
coordinates) without re-keying.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import multiprocessing as mp
import os
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr.bam._resolve import resolve_bam_context
from sclr.bam._io import BamHandle, iter_reads, open_bam
from lrdata import LongData


VAR_JUNCTION_COLS: tuple[str, ...] = (
    "chrom",
    "start",
    "end",
    "strand",
    "motif",
    "canonical",
    "novel",
    "gene_id",
    "donor_site",
    "acceptor_site",
    "confidence",
    "maxent_5p",
    "maxent_3p",
    "spliceai_donor",
    "spliceai_acceptor",
)

_WINDOW_BP = 10_000_000


def derive_junction_matrix(
    ldata: LongData,
    sample_col: str = "sample_name",
    *,
    junctions: pd.DataFrame | None = None,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_reads_per_umi: int = 1,
    n_jobs: int | None = None,
    write: bool = True,
) -> AnnData:
    """Build ``mod["junction"]`` directly from a BAM via CIGAR-N introns.

    Parameters
    ----------
    sample_col
        Column in ``ldata.obs`` naming which BAM each cell came from.
        Resolved against ``ldata.bams``; the default suits a
        single-sample container.
    ldata
        Target :class:`LongData` (cells from ``ldata.mod["gene"].obs_names``).
    junctions
        Optional DataFrame constraining the output features. Columns
        ``chrom`` / ``start`` / ``end`` / ``strand`` over the 1-based
        inclusive intron span (``catalog.junctions`` can be passed
        directly). Row index becomes the ``var_names``. When ``None``,
        junctions are discovered from the BAM and keyed as
        ``chrom:start-end:strand``. Chromosome names follow the supplied
        table, else the catalog (a ``1`` contig is written ``chr1`` when
        the catalog says so), else the BAM.
    cb_tag, ub_tag, min_mapq
        See :func:`sclr.bam.editing.recover_editing_from_bam`.
    min_intron_size
        CIGAR-N segments below this length are ignored (STAR default
        is 20; we use 30 to match sicelore's --MINIMUM_INTRON_LENGTH).
    min_reads_per_umi
        Molecules (``cell``, UMI) seen in fewer reads than this do not
        vote.
    n_jobs
        Worker processes walking 10 Mb genome windows in parallel.
        ``None`` uses every CPU available to this process; ``1`` runs
        in-process.
    write
        Attach result as ``ldata.mod["junction"]`` when True (default).

    Returns
    -------
    AnnData
        Cells × junctions, sparse int32 ``.X`` (also in
        ``layers["counts"]``); ``uns["recover_metrics"]`` tallies reads
        used, molecules and junctions outside the supplied set.
    """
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
        min_mapq=min_mapq, min_intron_size=min_intron_size,
        user_to_bam={lo.path: lo.user_to_bam for lo in layouts},
        supplied=supplied,
    )
    tasks = [(lo.path, contig, s, e)
             for lo in layouts for contig, s, e in lo.windows(supplied_only=supplied is not None)]
    results = _run_windows(scan, tasks, n_jobs)

    metrics: dict[str, int] = {}
    for r in results:
        for k, v in r.metrics.items():
            metrics[k] = metrics.get(k, 0) + v

    cell = np.concatenate([r.cell for r in results]) if results else np.zeros(0, np.int64)
    umi = np.concatenate([r.umi for r in results]) if results else np.zeros(0, np.int64)
    if supplied is not None:
        col = np.concatenate([r.col for r in results]) if results else np.zeros(0, np.int64)
        jc_keys = junctions.index.astype(str).tolist()
        discovered: list[tuple[str, int, int, str]] = []
    else:
        by_path = {lo.path: lo for lo in layouts}
        chrom_code = np.concatenate([
            np.asarray([chrom_codes[n] for n in by_path[r.path].user_names], np.int64)[r.tid]
            for r in results
        ]) if results else np.zeros(0, np.int64)
        start = np.concatenate([r.start for r in results]) if results else np.zeros(0, np.int64)
        end = np.concatenate([r.end for r in results]) if results else np.zeros(0, np.int64)
        strand = np.concatenate([r.strand for r in results]) if results else np.zeros(0, np.int64)
        col, (u_chrom, u_start, u_end, u_strand) = _group_ids(chrom_code, start, end, strand)
        code_to_name = {i: n for n, i in chrom_codes.items()}
        discovered = [
            (code_to_name[int(c)], int(s), int(e), "-" if st else "+")
            for c, s, e, st in zip(u_chrom, u_start, u_end, u_strand)
        ]
        jc_keys = [f"{c}:{s}-{e}:{st}" for c, s, e, st in discovered]
    n_jc = len(jc_keys)

    cell, umi, col = _unique_rows(cell, umi, col)
    if min_reads_per_umi > 1:
        keep = _molecule_mask(results, cell, umi, min_reads_per_umi)
        metrics["umi_below_min_reads"] = int((~keep).sum())
        cell, umi, col = cell[keep], umi[keep], col[keep]
    else:
        metrics["umi_below_min_reads"] = 0
    metrics["n_umi_junction_pairs"] = int(len(col))
    metrics["n_umis"] = int(len(_unique_rows(cell, umi)[0]))

    packed = cell * max(n_jc, 1) + col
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


# CIGAR op codes (per pysam): 0=M 1=I 2=D 3=N 4=S 5=H 6=P 7== 8=X
_CIGAR_REF_CONSUMING = {0, 2, 3, 7, 8}


def _normalize_junctions(jc: pd.DataFrame) -> pd.DataFrame:
    jc = jc.copy()
    for col in ("chrom", "start", "end", "strand"):
        if col not in jc.columns:
            raise ValueError(
                f"derive_junction_matrix: `junctions` missing column {col!r}."
            )
    jc["chrom"] = jc["chrom"].astype(str)
    jc["start"] = jc["start"].astype(int)
    jc["end"] = jc["end"].astype(int)
    jc["strand"] = jc["strand"].astype(str)
    if not jc.index.is_unique:
        jc.index = pd.Index(
            [
                f"{c}:{s}-{e}:{st}"
                for c, s, e, st in zip(jc["chrom"], jc["start"], jc["end"], jc["strand"])
            ],
            name=None,
        )
        if not jc.index.is_unique:
            raise ValueError(
                "derive_junction_matrix: junction (chrom, start, end, strand) "
                "tuples are non-unique. Deduplicate first."
            )
    return jc


def _iter_introns(read, min_intron_size: int):
    """Yield ``(start, end, strand)`` per CIGAR-N, 1-based inclusive intron span."""
    if read.cigartuples is None:
        return
    ref_pos = read.reference_start
    strand = "-" if read.is_reverse else "+"
    for op, length in read.cigartuples:
        if op == 3:  # N — intron / ref skip
            if length >= min_intron_size:
                yield ref_pos + 1, ref_pos + length, strand
            ref_pos += length
        elif op in _CIGAR_REF_CONSUMING:
            ref_pos += length


def _contig_renames(
    bh: BamHandle, user_chroms: list[str], *, require: bool,
) -> dict[str, str]:
    """``{bam_contig -> user_chrom}`` for the contigs whose names differ.

    ``require`` is for a supplied junction table: every chromosome it
    names must be countable, so unmatched ones warn and an entirely
    unmatched table raises.
    """
    chrom_map = bh.chrom_map(user_chroms)
    missing = [u for u, b in chrom_map.items() if b is None]
    if require and missing:
        if len(missing) == len(chrom_map):
            raise ValueError(
                f"derive_junction_matrix: none of the junction chromosomes "
                f"{missing[:3]}... match a contig of {bh.path.name} "
                f"(contigs start {list(bh.references[:3])})."
            )
        warnings.warn(
            f"derive_junction_matrix: {len(missing)} junction chromosome(s) "
            f"have no contig in {bh.path.name} (e.g. {missing[:3]}); their "
            f"junctions stay at zero."
        )
    return {b: u for u, b in chrom_map.items() if b is not None and b != u}


def _build_junction_var(
    jc_keys: list[str],
    supplied: pd.DataFrame | None,
    discovered: list[tuple[str, int, int, str]],
) -> pd.DataFrame:
    """Compose the junction.var DataFrame. supplied wins; discovered fills.

    List-valued columns of the supplied table (the catalog's
    ``gene_ids_all``) are not copied: ``var`` must be h5-serialisable,
    and the catalog keeps them.
    """
    if supplied is not None:
        var = pd.DataFrame(index=pd.Index(jc_keys, name=None))
        for col in supplied.columns:
            values = supplied[col].reindex(jc_keys)
            if values.map(lambda v: isinstance(v, (list, tuple, set, np.ndarray))).any():
                continue
            var[col] = values.to_numpy()
    else:
        var = pd.DataFrame(index=pd.Index(jc_keys, name=None))
        var["chrom"] = [t[0] for t in discovered]
        var["start"] = [t[1] for t in discovered]
        var["end"] = [t[2] for t in discovered]
        var["strand"] = [t[3] for t in discovered]

    defaults = {
        "motif": "",
        "canonical": False,
        "novel": True,
        "gene_id": "",
        "donor_site": np.nan,
        "acceptor_site": np.nan,
        "confidence": np.nan,
    }
    for col in VAR_JUNCTION_COLS:
        if col not in var.columns:
            var[col] = defaults.get(col, "")
    ordered = [c for c in VAR_JUNCTION_COLS if c in var.columns]
    return var[ordered]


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
             require: bool) -> "_BamLayout":
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            if not bh.af.has_index():
                raise ValueError(
                    f"derive_junction_matrix: {path} has no index; run pysam.index / samtools index."
                )
            rename = _contig_renames(bh, user_chroms, require=require)
            chrom_map = bh.chrom_map(user_chroms)
            return cls(
                path=path,
                references=tuple(bh.references),
                lengths=tuple(int(n) for n in bh.af.lengths),
                user_names=tuple(rename.get(r, r) for r in bh.references),
                user_to_bam={u: b for u, b in chrom_map.items() if b is not None},
            )

    def windows(self, *, supplied_only: bool):
        wanted = set(self.user_to_bam.values()) if supplied_only else None
        for contig, length in zip(self.references, self.lengths):
            if wanted is not None and contig not in wanted:
                continue
            for start in range(0, length, _WINDOW_BP):
                yield contig, start, min(start + _WINDOW_BP, length)


@dataclass
class _Scan:
    """Everything a worker needs; sent once per worker, never per window."""

    bam_bc_to_cell: dict[str, dict[str, str]]  # per BAM path (see BamContext)
    cell_to_idx: dict[str, int]
    cb_tag: str
    ub_tag: str
    min_mapq: int
    min_intron_size: int
    user_to_bam: dict[str, dict[str, str]]
    supplied: _SuppliedSet | None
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
                sup.chrom.tolist(), sup.start.tolist(), sup.end.tolist(), sup.strand.tolist(),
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
    mol_cell: np.ndarray
    mol_umi: np.ndarray
    mol_reads: np.ndarray
    metrics: dict[str, int]


_SCAN: _Scan | None = None


def _init_worker(scan: _Scan) -> None:
    global _SCAN
    _SCAN = scan


_UMI_TRANSLATE = str.maketrans("ACGT", "0123")


def _umi_code(umi: str) -> int:
    """Deterministic int64 code of a UMI: exact 2-bit packing for ACGT
    strings up to 31 nt, a stable 63-bit hash otherwise."""
    if len(umi) <= 31 and not umi.strip("ACGT"):
        return (1 << (2 * len(umi))) | int(umi.translate(_UMI_TRANSLATE), 4)
    return int.from_bytes(hashlib.blake2b(umi.encode(), digest_size=8).digest(), "big") >> 1


def _scan_window(task: tuple[str, str, int, int]) -> _WindowResult:
    """Collect (cell, molecule, junction) occurrences for reads starting in a window."""
    path, contig, start, end = task
    scan = _SCAN
    bh = scan.handle(path)
    key_to_col = scan.columns_for(path)
    cell_to_idx = scan.cell_to_idx
    min_intron_size = scan.min_intron_size
    cell_l: list[int] = []
    umi_l: list[int] = []
    col_l: list[int] = []
    tid_l: list[int] = []
    s_l: list[int] = []
    e_l: list[int] = []
    st_l: list[int] = []
    molecules: dict[tuple[int, int], int] = {}
    n_reads = n_spliced = n_not_in_set = 0

    for read, cell, umi in iter_reads(
        bh, bam_bc_to_cell=scan.bam_bc_to_cell[path], region=(contig, start, end),
        min_mapq=scan.min_mapq, drop_no_umi=True,
    ):
        if read.reference_start < start:
            continue  # owned by the previous window
        n_reads += 1
        ci = cell_to_idx[cell]
        uc = _umi_code(umi)
        mol = (ci, uc)
        molecules[mol] = molecules.get(mol, 0) + 1
        cigar = read.cigarstring
        if cigar is None or "N" not in cigar:
            continue
        introns = [(s, e) for s, e, _ in _iter_introns(read, min_intron_size)]
        if not introns:
            continue
        n_spliced += 1
        tid = read.reference_id
        strand = 1 if read.is_reverse else 0
        if key_to_col is None:
            for s, e in introns:
                cell_l.append(ci)
                umi_l.append(uc)
                tid_l.append(tid)
                s_l.append(s)
                e_l.append(e)
                st_l.append(strand)
        else:
            for s, e in introns:
                col = key_to_col.get((tid, s, e, strand))
                if col is None:
                    n_not_in_set += 1
                    continue
                cell_l.append(ci)
                umi_l.append(uc)
                col_l.append(col)

    cell = np.asarray(cell_l, np.int64)
    umi = np.asarray(umi_l, np.int64)
    if key_to_col is None:
        cell, umi, tid, s, e, st = _unique_rows(
            cell, umi, np.asarray(tid_l, np.int64), np.asarray(s_l, np.int64),
            np.asarray(e_l, np.int64), np.asarray(st_l, np.int64),
        )
        col = np.zeros(0, np.int64)
    else:
        cell, umi, col = _unique_rows(cell, umi, np.asarray(col_l, np.int64))
        tid = s = e = st = np.zeros(0, np.int64)
    mol_cell = np.fromiter((k[0] for k in molecules), np.int64, len(molecules))
    mol_umi = np.fromiter((k[1] for k in molecules), np.int64, len(molecules))
    mol_reads = np.fromiter(molecules.values(), np.int64, len(molecules))
    return _WindowResult(
        path, cell, umi, col, tid, s, e, st, mol_cell, mol_umi, mol_reads,
        {"reads_used": n_reads, "reads_spliced": n_spliced, "junctions_not_in_set": n_not_in_set},
    )


def _run_windows(scan: _Scan, tasks: list, n_jobs: int | None) -> list[_WindowResult]:
    if n_jobs is None:
        n_jobs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if n_jobs < 1:
        raise ValueError(f"derive_junction_matrix: n_jobs must be >= 1, got {n_jobs}.")
    n_jobs = min(n_jobs, len(tasks))
    if n_jobs <= 1:
        _init_worker(scan)
        try:
            return [_scan_window(t) for t in tasks]
        finally:
            for bh in scan.handles.values():
                bh.close()
            scan.handles.clear()
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(n_jobs, initializer=_init_worker, initargs=(scan,)) as pool:
        return list(pool.imap_unordered(_scan_window, tasks))


def _unique_rows(*cols: np.ndarray) -> list[np.ndarray]:
    """Sort rows by ``cols`` (first column primary) and drop duplicate rows."""
    if len(cols[0]) == 0:
        return [c[:0] for c in cols]
    order = np.lexsort(cols[::-1])
    sorted_cols = [c[order] for c in cols]
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = np.any([c[1:] != c[:-1] for c in sorted_cols], axis=0)
    return [c[keep] for c in sorted_cols]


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


def _molecule_mask(results: list[_WindowResult], cell: np.ndarray, umi: np.ndarray,
                   min_reads: int) -> np.ndarray:
    """True for triples whose molecule was seen in at least ``min_reads`` reads."""
    m_cell = np.concatenate([r.mol_cell for r in results])
    m_umi = np.concatenate([r.mol_umi for r in results])
    m_reads = np.concatenate([r.mol_reads for r in results])
    ids, _ = _group_ids(m_cell, m_umi)
    total = np.bincount(ids, weights=m_reads)
    shallow = set(zip(m_cell[total[ids] < min_reads].tolist(), m_umi[total[ids] < min_reads].tolist()))
    if not shallow:
        return np.ones(len(cell), dtype=bool)
    return np.fromiter(((c, u) not in shallow for c, u in zip(cell.tolist(), umi.tolist())),
                       dtype=bool, count=len(cell))

