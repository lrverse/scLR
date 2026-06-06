"""Aligned reference-block extraction — split on CIGAR ``N`` only.

``pysam``'s :meth:`AlignedSegment.get_blocks` breaks an alignment into
fragments at *both* ``N`` (ref-skip / intron) **and** ``D`` (deletion).
For long-read isoform views that is wrong: a deletion is a small gap the
read still aligns *across*, so ``get_blocks`` invents spurious read
fragments (and spurious "introns" in a read's intron chain) wherever a
deletion occurs.

This module provides the single block-extraction used by the reads-track
and coverage figures, consistent with junction discovery
(:func:`sclr.bam.junction._iter_introns`): blocks break **only** at an
``N`` skip; ``M``/``=``/``X``/``D`` all stay within a block.
"""

from __future__ import annotations

from typing import List, Tuple

__all__ = ["aligned_blocks"]

# Reference-consuming CIGAR ops that stay *within* an aligned block:
# M (0), D (2), = (7), X (8). N (3) is the block separator.
_REF_CONSUMING_IN_BLOCK = frozenset({0, 2, 7, 8})


def aligned_blocks(read, *, min_intron_size: int = 1) -> List[Tuple[int, int]]:
    """Reference blocks of *read*, splitting only on CIGAR ``N``.

    Parameters
    ----------
    read
        A ``pysam.AlignedSegment``.
    min_intron_size
        Only an ``N`` skip of at least this length splits the alignment
        into separate blocks; shorter skips are absorbed into the current
        block (consuming reference). Default ``1`` splits on every ``N``
        (matching ``get_blocks``' intron behaviour while *not* splitting
        on deletions).

    Returns
    -------
    list of (start, end)
        0-based, half-open reference intervals, in ascending order.
    """
    cigar = read.cigartuples
    if not cigar:
        return []
    blocks: List[Tuple[int, int]] = []
    ref = read.reference_start
    block_start = ref
    for op, length in cigar:
        if op == 3 and length >= min_intron_size:  # N — close block, skip
            if ref > block_start:
                blocks.append((block_start, ref))
            ref += length
            block_start = ref
        elif op in _REF_CONSUMING_IN_BLOCK or op == 3:  # M/D/=/X or short N
            ref += length
        # query-only ops (I=1, S=4, H=5, P=6) do not advance the reference
    if ref > block_start:
        blocks.append((block_start, ref))
    return blocks
