"""CIGAR walkers: a read's aligned reference blocks and the introns between them."""

from __future__ import annotations

from collections.abc import Iterator

__all__ = ["aligned_blocks"]

# Reference-consuming CIGAR ops, as pysam codes them: M, D, N, =, X.
_REF_CONSUMING = frozenset({0, 2, 3, 7, 8})


def aligned_blocks(read, *, min_intron_size: int = 1) -> list[tuple[int, int]]:
    """0-based half-open reference intervals of ``read``, in ascending order.

    Only an ``N`` skip of at least ``min_intron_size`` bases separates two
    blocks; shorter skips and deletions are absorbed into the current block.
    """
    cigar = read.cigartuples
    if not cigar:
        return []
    blocks: list[tuple[int, int]] = []
    ref = read.reference_start
    block_start = ref
    for op, length in cigar:
        if op == 3 and length >= min_intron_size:
            if ref > block_start:
                blocks.append((block_start, ref))
            ref += length
            block_start = ref
        elif op in _REF_CONSUMING:
            ref += length
    if ref > block_start:
        blocks.append((block_start, ref))
    return blocks


def _read_structure(read, min_intron_size: int) -> tuple[frozenset[tuple[int, int]], int, int]:
    """``(spliced introns, first aligned base, last aligned base)`` of ``read``, all 1-based inclusive."""
    rend = read.reference_end
    if rend is None:
        return frozenset(), 0, 0
    return frozenset(_iter_introns(read, min_intron_size)), read.reference_start + 1, rend


def _iter_introns(read, min_intron_size: int) -> Iterator[tuple[int, int]]:
    """1-based inclusive ``(start, end)`` of each CIGAR ``N`` skip of length ``>= min_intron_size``."""
    cigar = read.cigartuples
    if not cigar:
        return
    ref = read.reference_start
    for op, length in cigar:
        if op == 3:
            if length >= min_intron_size:
                yield ref + 1, ref + length
            ref += length
        elif op in _REF_CONSUMING:
            ref += length
