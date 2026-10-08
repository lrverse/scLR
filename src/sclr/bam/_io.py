"""Thin wrappers over :mod:`pysam.AlignmentFile`: open, iterate, map contig names."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from sclr.bam._pysam import require_pysam


def build_chrom_map(
    bam_references: Iterable[str],
    user_chroms: Iterable[str],
) -> dict[str, str | None]:
    """Map each caller-side chromosome name to the BAM contig it denotes.

    Tries, in order: exact match, strip ``chr``, add ``chr``,
    ``chrM``/``MT`` aliases. A name with no match maps to ``None``;
    callers decide whether to skip or raise.
    """
    bam_set = set(bam_references)
    out: dict[str, str | None] = {}
    for ch in user_chroms:
        if ch in bam_set:
            out[ch] = ch
        elif ch.startswith("chr") and ch[3:] in bam_set:
            out[ch] = ch[3:]
        elif not ch.startswith("chr") and ("chr" + ch) in bam_set:
            out[ch] = "chr" + ch
        elif ch in ("chrM", "M") and "MT" in bam_set:
            out[ch] = "MT"
        elif ch in ("chrMT", "MT") and "chrM" in bam_set:
            out[ch] = "chrM"
        else:
            out[ch] = None
    return out


@dataclass(slots=True)
class BamHandle:
    """An open :class:`pysam.AlignmentFile` plus its barcode / UMI tag names."""

    path: Path
    cb_tag: str
    ub_tag: str
    _af: object = field(repr=False)
    references: tuple[str, ...] = field(repr=False, default=())

    def chrom_map(self, user_chroms: Iterable[str]) -> dict[str, str | None]:
        """``{user_chrom -> bam_contig_or_None}``; see :func:`build_chrom_map`."""
        return build_chrom_map(self.references, user_chroms)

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
    ub_tag: str = "UB",
    mode: str = "rb",
) -> BamHandle:
    """Open a BAM and return a :class:`BamHandle`.

    Parameters
    ----------
    path
        BAM file; ``fetch`` on a region needs an index next to it.
    cb_tag, ub_tag
        SAM tags carrying the cell barcode and UMI (``CB``/``UB`` for
        10x, ``BC``/``U8`` for sicelore). Never autodetected.
    mode
        Forwarded to :class:`pysam.AlignmentFile`.
    """
    p = Path(path)
    if not p.exists():
        msg = f"BAM file not found: {p}"
        raise FileNotFoundError(msg)
    pysam = require_pysam()
    af = pysam.AlignmentFile(str(p), mode)
    return BamHandle(path=p, cb_tag=cb_tag, ub_tag=ub_tag, _af=af, references=tuple(af.references))


def _bump(metrics: dict[str, int], key: str) -> None:
    metrics[key] = metrics.get(key, 0) + 1


def iter_reads(
    bam: BamHandle,
    *,
    bam_bc_to_cell: dict[str, str],
    region: tuple[str, int, int] | None = None,
    min_mapq: int = 0,
    drop_no_umi: bool = False,
    metrics: dict[str, int] | None = None,
) -> Iterator[tuple[object, str, str]]:
    """Yield ``(read, cell_name, umi)`` for the reads that pass the shared filters.

    Unmapped, secondary and supplementary alignments, reads below
    ``min_mapq``, reads without a barcode tag and reads whose barcode is
    not in ``bam_bc_to_cell`` are dropped.

    Parameters
    ----------
    bam
        Open :class:`BamHandle`.
    bam_bc_to_cell
        ``{bam_barcode -> cell_name}``.
    region
        ``(bam_chrom, start_0based, end_0based_exclusive)``; ``None``
        walks the whole file.
    min_mapq
        Minimum mapping quality.
    drop_no_umi
        Drop reads without a UMI instead of yielding them with ``umi == ""``.
    metrics
        Tallies ``reads_total``, ``reads_skipped_flag``,
        ``reads_skipped_mapq``, ``reads_no_bc``, ``reads_bc_filtered``
        and ``reads_no_umi``.
    """
    if region is None:
        read_iter = bam.af
    else:
        chrom, start, end = region
        if chrom not in bam.references:
            msg = f"region chrom {chrom!r} not in BAM references; translate via BamHandle.chrom_map first"
            raise ValueError(msg)
        read_iter = bam.af.fetch(chrom, start, end)

    cb_tag, ub_tag = bam.cb_tag, bam.ub_tag
    m = metrics if metrics is not None else {}
    for read in read_iter:
        _bump(m, "reads_total")
        if read.is_unmapped or read.is_secondary or read.is_supplementary:
            _bump(m, "reads_skipped_flag")
            continue
        if read.mapping_quality < min_mapq:
            _bump(m, "reads_skipped_mapq")
            continue
        if not read.has_tag(cb_tag):
            _bump(m, "reads_no_bc")
            continue
        cell = bam_bc_to_cell.get(read.get_tag(cb_tag))
        if cell is None:
            _bump(m, "reads_bc_filtered")
            continue
        umi = read.get_tag(ub_tag) if read.has_tag(ub_tag) else ""
        if not umi:
            _bump(m, "reads_no_umi")
            if drop_no_umi:
                continue
        yield read, cell, umi


def iter_gene_reads(
    ctx,
    genes: pd.DataFrame,
    *,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    dedupe_umi: bool = True,
    drop_no_umi: bool = False,
    metrics: dict[str, int] | None = None,
) -> Iterator[tuple[str, object, str, str]]:
    """Yield ``(gene_id, read, cell_name, umi)`` over each gene's locus in every BAM of ``ctx``.

    Parameters
    ----------
    ctx
        :class:`~sclr.bam.BamContext`; each BAM is matched against its own
        barcode map.
    genes
        Indexed by gene id with ``chrom`` / ``start`` / ``end`` (1-based
        inclusive). A gene whose chromosome has no contig in a BAM is
        skipped and counted under ``metrics["gene_chrom_unmapped:<chrom>"]``.
    cb_tag, ub_tag, min_mapq, drop_no_umi, metrics
        As for :func:`iter_reads`.
    dedupe_umi
        Yield only the first read of each (gene, cell, UMI) and count the
        rest under ``metrics["reads_umi_dup"]``; reads without a UMI are
        never collapsed.
    """
    m = metrics if metrics is not None else {}
    gene_ids = genes.index.astype(str)
    chroms = genes["chrom"].astype(str).to_numpy()
    starts = genes["start"].astype(int).to_numpy()
    ends = genes["end"].astype(int).to_numpy()
    for path in ctx.paths:
        bc_map = ctx.bc_map_for(path)
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_map = bh.chrom_map(set(chroms))
            for gene_id, chrom, start, end in zip(gene_ids, chroms, starts, ends, strict=False):
                bam_chrom = chrom_map.get(chrom)
                if bam_chrom is None:
                    _bump(m, f"gene_chrom_unmapped:{chrom}")
                    continue
                seen: set[tuple[str, str]] = set()
                for read, cell, umi in iter_reads(
                    bh, bam_bc_to_cell=bc_map, region=(bam_chrom, max(0, start - 1), end),
                    min_mapq=min_mapq, drop_no_umi=drop_no_umi, metrics=metrics,
                ):
                    if dedupe_umi and umi:
                        if (cell, umi) in seen:
                            _bump(m, "reads_umi_dup")
                            continue
                        seen.add((cell, umi))
                    yield gene_id, read, cell, umi
