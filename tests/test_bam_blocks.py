"""The two CIGAR walkers of :mod:`sclr.bam._blocks`.

``aligned_blocks`` splits a read only on an ``N`` skip: a deletion is a
small variant the read still aligns across, and splitting there would
invent a coverage gap. ``_iter_introns`` names the skips between those
blocks, so the two must agree on the same ``min_intron_size`` floor.
"""

from __future__ import annotations

import itertools

import pytest

from sclr.bam._blocks import _iter_introns, aligned_blocks

# CIGAR op codes, as pysam reports them in ``cigartuples``.
_M, _I, _D, _N, _S = 0, 1, 2, 3, 4


class _Read:
    """Minimal stand-in: both walkers read only these two attributes."""

    def __init__(self, reference_start, cigartuples):
        self.reference_start = reference_start
        self.cigartuples = cigartuples


class TestAlignedBlocks:
    def test_deletion_does_not_split(self):
        read = _Read(100, [(_M, 50), (_D, 5), (_M, 50)])
        assert aligned_blocks(read) == [(100, 205)]

    def test_skip_splits(self):
        read = _Read(100, [(_M, 50), (_N, 1000), (_M, 50)])
        assert aligned_blocks(read) == [(100, 150), (1150, 1200)]

    def test_short_skip_below_threshold_does_not_split(self):
        read = _Read(100, [(_M, 50), (_N, 10), (_M, 50)])
        assert aligned_blocks(read, min_intron_size=30) == [(100, 210)]
        assert aligned_blocks(read, min_intron_size=5) == [(100, 150), (160, 210)]

    def test_query_only_ops_do_not_advance_reference(self):
        read = _Read(100, [(_S, 20), (_M, 30), (_I, 7), (_M, 30), (_S, 12)])
        assert aligned_blocks(read) == [(100, 160)]

    def test_no_cigar_is_empty(self):
        assert aligned_blocks(_Read(100, None)) == []


class TestIterIntrons:
    def test_skip_is_one_based_inclusive(self):
        # 50M100N50M from 0-based 200: skipped bases 250..349 -> 1-based 251..350
        read = _Read(200, [(_M, 50), (_N, 100), (_M, 50)])
        assert list(_iter_introns(read, 30)) == [(251, 350)]

    def test_short_skip_still_advances_the_reference(self):
        read = _Read(100, [(_M, 50), (_N, 10), (_M, 50), (_N, 100), (_M, 50)])
        assert list(_iter_introns(read, 30)) == [(211, 310)]
        assert list(_iter_introns(read, 5)) == [(151, 160), (211, 310)]

    def test_deletion_and_query_only_ops(self):
        read = _Read(100, [(_S, 20), (_M, 30), (_I, 7), (_D, 3), (_M, 30), (_N, 40), (_M, 10)])
        assert list(_iter_introns(read, 1)) == [(164, 203)]

    def test_no_cigar_is_empty(self):
        assert list(_iter_introns(_Read(100, None), 1)) == []

    @pytest.mark.parametrize("floor", [1, 5, 30])
    def test_introns_are_the_gaps_between_blocks(self, floor):
        read = _Read(100, [(_M, 50), (_N, 10), (_M, 50), (_D, 4), (_M, 20), (_N, 100), (_M, 50)])
        blocks = aligned_blocks(read, min_intron_size=floor)
        gaps = [(b_end + 1, b_start) for (_, b_end), (b_start, _) in itertools.pairwise(blocks)]
        assert list(_iter_introns(read, floor)) == gaps
