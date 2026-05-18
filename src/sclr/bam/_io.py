"""Thin I/O wrappers over :mod:`pysam.AlignmentFile`.

These wrappers attach the chrom-map and bc-lookup eagerly so per-read
iteration stays in the hot loop. Nothing here is "smart": readers
return raw :class:`pysam.AlignedSegment` objects, the caller decides
what to count.

We never store BAM contents in memory; everything is iterator-driven.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from sclr._exceptions import ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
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
        ``pysam`` is not installed (call-time, per DESIGN Principle 12).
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


def iter_reads(
    bam: BamHandle,
    *,
    region: tuple[str, int, int] | None = None,
    bam_bc_to_cell: dict[str, str] | None = None,
    drop_unbarcoded: bool = True,
    drop_secondary: bool = True,
    drop_supplementary: bool = True,
    drop_unmapped: bool = True,
    min_mapq: int = 0,
) -> Iterator[tuple["object", str, str]]:
    """Yield ``(read, cell_name, umi)`` for reads passing the filters.

    Parameters
    ----------
    bam
        Open :class:`BamHandle`.
    region
        Optional ``(chrom, start_0based, end_0based)`` to restrict via
        :meth:`pysam.AlignmentFile.fetch`. When ``None``, iterates the
        whole file. The chrom string must be in BAM coordinates
        (use ``bam.chrom_map`` to translate).
    bam_bc_to_cell
        ``{bam_bc -> cell_name}`` lookup (typically from
        :func:`sclr.bam._bc.build_bam_bc_to_cell`). When supplied,
        reads whose CB-tag value is not in the map are dropped (subject
        to ``drop_unbarcoded``). When ``None``, the second tuple
        element is the raw CB-tag value verbatim.
    drop_unbarcoded
        Drop reads with no CB-tag or whose CB-tag is unknown to
        ``bam_bc_to_cell``. The default is True; setting False is only
        useful for raw-read tallying that doesn't care about cells.
    drop_secondary, drop_supplementary, drop_unmapped
        Standard alignment-flag filters.
    min_mapq
        Skip reads with mapping quality below this threshold.

    Yields
    ------
    (read, cell_name, umi)
        ``read`` is the :class:`pysam.AlignedSegment`; ``cell_name`` is
        the canonical LongData obs_name (or raw CB value if no map);
        ``umi`` is the UMI tag value or empty string if absent.

    Notes
    -----
    Reads missing the UMI tag yield ``umi == ""`` and are NOT dropped —
    UMI-aware counters (e.g. :func:`umi_majority_vote`) explicitly skip
    empty UMIs; UMI-agnostic counters (e.g. raw coverage) can use them.
    """
    af = bam.af
    if region is None:
        read_iter = af
    else:
        chrom, start, end = region
        if chrom not in bam.references:
            raise ValidationError(
                f"iter_reads: region chrom {chrom!r} not in BAM "
                f"references (n={len(bam.references)}). Translate via "
                f"BamHandle.chrom_map(...) first."
            )
        read_iter = af.fetch(chrom, start, end)

    cb_tag = bam.cb_tag
    ub_tag = bam.ub_tag

    for read in read_iter:
        if drop_unmapped and read.is_unmapped:
            continue
        if drop_secondary and read.is_secondary:
            continue
        if drop_supplementary and read.is_supplementary:
            continue
        if read.mapping_quality < min_mapq:
            continue

        try:
            bc_raw = read.get_tag(cb_tag)
        except KeyError:
            if drop_unbarcoded:
                continue
            bc_raw = ""

        if bam_bc_to_cell is not None and bc_raw:
            cell = bam_bc_to_cell.get(bc_raw)
            if cell is None:
                if drop_unbarcoded:
                    continue
                cell = bc_raw
        else:
            cell = bc_raw

        try:
            umi = read.get_tag(ub_tag)
        except KeyError:
            umi = ""

        yield read, cell, umi
