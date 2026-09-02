"""Thin I/O wrappers over :mod:`pysam.AlignmentFile`.

Iterator-driven — BAM contents are never materialised in memory.
Readers yield raw :class:`pysam.AlignedSegment` objects; counting
logic lives in the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from sclr.bam._chrom import build_chrom_map
from sclr.bam._pysam import require_pysam


@dataclass(slots=True)
class BamHandle:
    """Lazy handle over an open :class:`pysam.AlignmentFile`.

    Carries the per-source bc/UMI tag names and references-set so
    downstream loops don't have to re-derive them. Construct via
    :func:`open_bam`; close via :meth:`close` or the ``with`` block.
    """

    path: Path
    cb_tag: str
    ub_tag: str
    _af: "object" = field(repr=False)  # pysam.AlignmentFile
    references: tuple[str, ...] = field(repr=False, default=())

    def chrom_map(self, user_chroms: Iterable[str]) -> dict[str, str | None]:
        """Build a user→BAM contig map; see :func:`build_chrom_map`."""
        return build_chrom_map(self.references, user_chroms)

    def close(self) -> None:
        self._af.close()

    def __enter__(self) -> "BamHandle":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def af(self) -> "object":
        """The underlying :class:`pysam.AlignmentFile`. Use sparingly."""
        return self._af


def open_bam(
    path: str | Path,
    *,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    mode: str = "rb",
) -> BamHandle:
    """Open a BAM in read-binary mode and return a :class:`BamHandle`.

    Parameters
    ----------
    path
        BAM file path (must exist; indexed BAMs preferred but not
        required — ``bam.fetch`` requires an index, full-iteration
        ``bam.head`` / iteration does not).
    cb_tag, ub_tag
        Per-source SAM tags that carry the cell barcode (``CB`` for
        10x, ``BC`` for sicelore) and UMI (``UB`` for 10x, ``U8`` for
        sicelore). The caller MUST pass these explicitly when the BAM
        is not 10x — we do not autodetect from the BAM header (some
        sicelore BAMs are written with no PG line; relying on PG would
        be a silent failure mode).
    mode
        Forwarded to :class:`pysam.AlignmentFile`.

    Raises
    ------
    FileNotFoundError
        ``path`` does not exist.
    ImportError
        ``pysam`` is not installed.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"BAM file not found: {p}")
    pysam = require_pysam()
    af = pysam.AlignmentFile(str(p), mode)
    return BamHandle(
        path=p,
        cb_tag=cb_tag,
        ub_tag=ub_tag,
        _af=af,
        references=tuple(af.references),
    )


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
) -> Iterator[tuple["object", str, str]]:
    """Yield ``(read, cell_name, umi)`` for the reads that pass the filters.

    Unmapped, secondary and supplementary alignments, reads below
    ``min_mapq``, reads without a CB tag and reads whose barcode is not
    in ``bam_bc_to_cell`` are always dropped. This is the one read filter
    every BAM walker shares; counting logic lives in the caller.

    Parameters
    ----------
    bam
        Open :class:`BamHandle`.
    bam_bc_to_cell
        ``{bam_bc -> cell_name}`` lookup (typically from
        :func:`sclr.bam.build_bam_bc_to_cell`).
    region
        ``(chrom, start_0based, end_0based_exclusive)`` restricting the
        walk via :meth:`pysam.AlignmentFile.fetch`; ``None`` walks the
        whole file. ``chrom`` is in BAM coordinates (``bam.chrom_map``).
    min_mapq
        Skip reads with mapping quality below this threshold.
    drop_no_umi
        Also drop reads whose UMI tag is missing or empty. With ``False``
        (default) they are yielded with ``umi == ""``.
    metrics
        Optional dict accumulating per-filter tallies under
        ``reads_total``, ``reads_skipped_flag``, ``reads_skipped_mapq``,
        ``reads_no_bc``, ``reads_bc_filtered`` and ``reads_no_umi``.

    Yields
    ------
    (read, cell_name, umi)
        ``read`` is the :class:`pysam.AlignedSegment`, ``cell_name`` the
        LongData obs_name and ``umi`` the UMI tag value (``""`` when
        absent and ``drop_no_umi=False``).
    """
    if region is None:
        read_iter = bam.af
    else:
        chrom, start, end = region
        if chrom not in bam.references:
            raise ValueError(
                f"iter_reads: region chrom {chrom!r} not in BAM references "
                f"(n={len(bam.references)}). Translate via "
                f"BamHandle.chrom_map(...) first."
            )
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
