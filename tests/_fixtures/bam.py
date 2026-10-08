"""Write small coordinate-sorted, indexed BAMs for ``sclr.bam`` tests.

Each read is a kwargs dict for :func:`make_read`; ``seq`` is derived from
the CIGAR when omitted. ``pysam`` is imported lazily so collecting a test
module that uses these helpers does not require it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

__all__ = ["make_read", "query_length", "write_bam"]

_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


def query_length(cigar: str) -> int:
    """Count the query bases a CIGAR string consumes (M/I/S/=/X)."""
    return sum(int(n) for n, op in _CIGAR_RE.findall(cigar) if op in "MIS=X")


def make_read(
    *,
    name: str,
    ref_start_0based: int,
    cigar: str,
    cb: str,
    ub: str,
    seq: str | None = None,
    is_reverse: bool = False,
    mapq: int = 40,
    reference_id: int = 0,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
):
    """Construct one :class:`pysam.AlignedSegment`."""
    import pysam

    if seq is None:
        seq = "A" * query_length(cigar)
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = seq
    a.flag = 16 if is_reverse else 0
    a.reference_id = reference_id
    a.reference_start = ref_start_0based
    a.mapping_quality = mapq
    a.cigarstring = cigar
    a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
    a.set_tag(cb_tag, cb)
    a.set_tag(ub_tag, ub)
    return a


def write_bam(
    path: str | Path,
    reads: Iterable[Mapping],
    *,
    ref_name: str = "chr1",
    ref_len: int = 2000,
    refs: Mapping[str, int] | None = None,
) -> Path:
    """Write ``reads`` (kwargs dicts for :func:`make_read`) to ``path``.

    The BAM is written coordinate-sorted and indexed in place; the returned
    path is ``path`` itself. ``refs`` (``{name: length}``) overrides the
    single-contig ``ref_name``/``ref_len`` header.
    """
    import pysam

    refs = dict(refs) if refs else {ref_name: ref_len}
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": n, "LN": ln} for n, ln in refs.items()],
    }
    segs = sorted(
        (make_read(**rd) for rd in reads),
        key=lambda r: (r.reference_id, r.reference_start),
    )
    path = Path(path)
    with pysam.AlignmentFile(str(path), "wb", header=header) as bf:
        for r in segs:
            bf.write(r)
    pysam.index(str(path))
    return path
