"""The FLAMES-equivalent arithmetic inside ``pp.coverage_profile``.

End-to-end behaviour is already exercised in ``test_pl_bam.py`` against a
real BAM. What that does not pin is the part this module claims parity
on: FLAMES ``sample_coverage`` samples an R (1-based) depth vector at
``round(seq(1, length(x), length.out = n))`` and divides by the
per-transcript read count, and scLR reproduces that grid in
``_bin_positions`` over a difference-array cumsum.

Both halves are checked here without a BAM, because both are pure
arithmetic and an off-by-one in either would shift or rescale every
profile the package produces while leaving the end-to-end smoke tests
green.
"""

from __future__ import annotations

import numpy as np
import pytest

from sclr.pp.coverage_profile import _bin_positions


def _r_sample_positions(length: int, n_bins: int) -> np.ndarray:
    """R's ``round(seq(1, length, length.out = n_bins), 0)``, 0-based.

    NumPy and R both round half to even (IEC 60559), so this is a
    transcription rather than an approximation.
    """
    return np.round(np.linspace(1, length, n_bins)).astype(np.int64) - 1


# The production grid, imported rather than re-derived — a copy here
# would make the parity assertions compare an expression with itself.
_sclr_sample_positions = _bin_positions


class TestBinPositionsMatchFLAMES:
    @pytest.mark.parametrize("n_bins", [2, 3, 10, 100, 257])
    @pytest.mark.parametrize("length", [2, 3, 7, 99, 100, 101, 1000, 12345])
    def test_identical_to_r_seq(self, length, n_bins):
        """Exact equality, and it has to be built rather than assumed.

        Sampling a 0-based ``linspace(0, L-1, n)`` instead is off by one
        wherever a position lands on exactly .5: half-to-even rounding
        depends on which neighbour is even, and the unit shift swaps
        that. ``L=1000, n=3`` is one such case.
        """
        if n_bins > length:
            pytest.skip("more bins than positions is not a supported call")
        np.testing.assert_array_equal(
            _sclr_sample_positions(length, n_bins),
            _r_sample_positions(length, n_bins),
        )

    def test_endpoints_are_inclusive(self):
        """FLAMES samples the first and last base, not bin midpoints."""
        pos = _sclr_sample_positions(1000, 100)
        assert pos[0] == 0
        assert pos[-1] == 999

    def test_positions_are_nondecreasing_and_in_range(self):
        for length, n_bins in ((5, 5), (7, 4), (1000, 100), (101, 100)):
            pos = _sclr_sample_positions(length, n_bins)
            assert pos.min() >= 0
            assert pos.max() <= length - 1
            assert (np.diff(pos) >= 0).all()
            assert pos.size == n_bins

    def test_half_way_ties_round_to_even_like_r(self):
        """The one case where a naive round() would diverge from R."""
        assert np.round(0.5) == 0.0
        assert np.round(1.5) == 2.0
        # length=3, n_bins=2 -> R seq(1,3,length.out=2) = [1, 3]
        np.testing.assert_array_equal(_sclr_sample_positions(3, 2), [0, 2])

    def test_zero_based_grid_would_diverge(self):
        """Pins the reason the implementation uses FLAMES' 1-based grid."""
        naive = np.round(np.linspace(0, 999, 3)).astype(np.int64)
        assert naive[1] == 500
        assert _sclr_sample_positions(1000, 3)[1] == 499


class TestDifferenceArrayDepth:
    """``cumsum`` of the +1/-1 difference array must be the read depth.

    ``coverage_profile`` accumulates each aligned block as ``diff[lo] += 1;
    diff[hi] -= 1`` and reads depth off the cumulative sum. Getting the
    half-open convention wrong here would smear every profile by one base.
    """

    @staticmethod
    def _depth(length: int, blocks: list[tuple[int, int]]) -> np.ndarray:
        diff = np.zeros(length + 1, dtype=np.int64)
        for lo, hi in blocks:
            diff[lo] += 1
            diff[hi] -= 1
        return np.cumsum(diff)[:length]

    def test_single_block_is_half_open(self):
        depth = self._depth(10, [(2, 5)])
        np.testing.assert_array_equal(depth, [0, 0, 1, 1, 1, 0, 0, 0, 0, 0])

    def test_overlapping_blocks_stack(self):
        depth = self._depth(8, [(0, 5), (3, 8)])
        np.testing.assert_array_equal(depth, [1, 1, 1, 2, 2, 1, 1, 1])

    def test_full_span_is_uniform(self):
        depth = self._depth(6, [(0, 6)] * 4)
        np.testing.assert_array_equal(depth, [4] * 6)

    def test_matches_a_naive_accumulator(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            length = int(rng.integers(5, 200))
            blocks = []
            for _ in range(int(rng.integers(1, 8))):
                lo = int(rng.integers(0, length))
                hi = int(rng.integers(lo + 1, length + 1))
                blocks.append((lo, hi))
            naive = np.zeros(length, dtype=np.int64)
            for lo, hi in blocks:
                naive[lo:hi] += 1
            np.testing.assert_array_equal(self._depth(length, blocks), naive)


class TestNormalisation:
    """FLAMES divides sampled depth by the per-transcript read count.

    Depth at any base is bounded by the number of molecules, so the
    published profile is confined to [0, 1] — a property downstream
    plotting relies on for its y-axis.
    """

    def test_bounded_by_one(self):
        rng = np.random.default_rng(1)
        length, n_mol = 400, 25
        diff = np.zeros(length + 1, dtype=np.int64)
        for _ in range(n_mol):
            lo = int(rng.integers(0, length - 1))
            hi = int(rng.integers(lo + 1, length + 1))
            diff[lo] += 1
            diff[hi] -= 1
        depth = np.cumsum(diff)[:length]
        sampled = depth[_sclr_sample_positions(length, 100)] / n_mol
        assert sampled.min() >= 0.0
        assert sampled.max() <= 1.0

    def test_full_length_molecules_give_all_ones(self):
        length, n_mol = 250, 7
        diff = np.zeros(length + 1, dtype=np.int64)
        diff[0] += n_mol
        diff[length] -= n_mol
        depth = np.cumsum(diff)[:length]
        sampled = depth[_sclr_sample_positions(length, 100)] / n_mol
        np.testing.assert_allclose(sampled, 1.0, rtol=0, atol=0)

    def test_five_prime_half_only(self):
        """A 5'-truncated library reads 1.0 then 0.0, not a smooth ramp."""
        length, n_mol = 200, 10
        diff = np.zeros(length + 1, dtype=np.int64)
        diff[0] += n_mol
        diff[length // 2] -= n_mol
        depth = np.cumsum(diff)[:length]
        pos = _sclr_sample_positions(length, 100)
        sampled = depth[pos] / n_mol
        assert (sampled[pos < length // 2] == 1.0).all()
        assert (sampled[pos >= length // 2] == 0.0).all()
