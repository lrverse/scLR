"""Tests for ``sclr._stats._maxent``.

Validates the inline MaxEntScan port against:

1. **Canonical scores** from the maxentpy doctests (the upstream
   Python port we adapted). These are themselves derived from the
   original Perl ``score5.pl`` / ``score3.pl`` outputs, so matching
   to two decimals anchors algorithmic correctness across the chain.

2. **Batch vs scalar** identity — the vectorised path must produce
   the same numbers as the scalar path on the same inputs.

3. **Resource integrity** — matrices load with the expected dense
   cardinality (4^7 for the 7-mer matrices etc).

4. **NaN paths** — non-ACGT bases must produce NaN, not an exception
   or a misleading numeric.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from sclr._exceptions import ValidationError
from sclr._stats._maxent import (
    _SCORE3_WINDOWS,
    get_matrix3,
    get_matrix5,
    score3,
    score3_batch,
    score5,
    score5_batch,
)


# ---------------------------------------------------------------------------
# Canonical doctest values (from kepbod/maxentpy, MIT-licensed)
# ---------------------------------------------------------------------------


_SCORE5_GOLDEN: list[tuple[str, float]] = [
    ("cagGTAAGT", 10.86),
    ("gagGTAAGT", 11.08),
    ("taaATAAGT", -0.12),
]

_SCORE3_GOLDEN: list[tuple[str, float]] = [
    ("ttccaaacgaacttttgtAGgga", 2.89),
    ("tgtctttttctgtgtggcAGtgg", 8.19),
    ("ttctctcttcagacttatAGcaa", -0.08),
]


class TestCanonicalScores:
    @pytest.mark.parametrize("seq, expected", _SCORE5_GOLDEN)
    def test_score5(self, seq, expected):
        assert round(score5(seq), 2) == expected

    @pytest.mark.parametrize("seq, expected", _SCORE3_GOLDEN)
    def test_score3(self, seq, expected):
        assert round(score3(seq), 2) == expected


# ---------------------------------------------------------------------------
# Batch vs scalar parity
# ---------------------------------------------------------------------------


class TestBatchParity:
    def test_score5_batch_matches_scalar(self):
        seqs = [s for s, _ in _SCORE5_GOLDEN]
        scalar = np.array([score5(s) for s in seqs])
        batch = score5_batch(seqs)
        np.testing.assert_allclose(batch, scalar, rtol=0, atol=0)

    def test_score3_batch_matches_scalar(self):
        seqs = [s for s, _ in _SCORE3_GOLDEN]
        scalar = np.array([score3(s) for s in seqs])
        batch = score3_batch(seqs)
        np.testing.assert_allclose(batch, scalar, rtol=0, atol=0)

    def test_batch_empty_input(self):
        assert score5_batch([]).shape == (0,)
        assert score3_batch([]).shape == (0,)


# ---------------------------------------------------------------------------
# Resource integrity
# ---------------------------------------------------------------------------


class TestResources:
    def test_matrix5_dense_full_7mer(self):
        m = get_matrix5()
        assert len(m) == 4 ** 7  # all 7-mers present

    def test_matrix3_dense_kmers(self):
        m = get_matrix3()
        # Per Yeo & Burge §2.4 sub-matrix sizes
        expected = (4 ** 7,) * 5 + (4 ** 3, 4 ** 4, 4 ** 3, 4 ** 4)
        for i, exp in enumerate(expected):
            assert len(m[i]) == exp, f"matrix3[{i}] has {len(m[i])} entries, expected {exp}"

    def test_score3_windows_well_defined(self):
        # Sanity: each window starts inside [0, 18] and ends within (start, 21]
        # (rest sequence is 21 nt long).
        for s, e in _SCORE3_WINDOWS:
            assert 0 <= s < e <= 21


# ---------------------------------------------------------------------------
# NaN propagation for non-ACGT
# ---------------------------------------------------------------------------


class TestNaNHandling:
    def test_score5_full_n_is_nan(self):
        assert math.isnan(score5("NNNNNNNNN"))

    def test_score5_n_in_key_position_is_nan(self):
        assert math.isnan(score5("cagNNAAGT"))

    def test_score5_n_in_rest_is_nan(self):
        # First exon position is N
        assert math.isnan(score5("NagGTAAGT"))

    def test_score3_full_n_is_nan(self):
        assert math.isnan(score3("N" * 23))

    def test_score3_n_in_key_position_is_nan(self):
        seq = "ttccaaacgaacttttgtNNgga"
        assert math.isnan(score3(seq))

    def test_score3_n_in_rest_is_nan(self):
        # Replace first base of canonical 23-mer with N
        seq = "N" + "tccaaacgaacttttgt" + "AG" + "gga"
        assert len(seq) == 23
        assert math.isnan(score3(seq))

    def test_batch_mixes_nan_and_real(self):
        seqs = ["cagGTAAGT", "NNNNNNNNN", "gagGTAAGT"]
        out = score5_batch(seqs)
        assert round(out[0], 2) == 10.86
        assert math.isnan(out[1])
        assert round(out[2], 2) == 11.08


# ---------------------------------------------------------------------------
# Length / programmer-error paths (raise, don't NaN)
# ---------------------------------------------------------------------------


class TestProgrammerErrors:
    def test_score5_wrong_length_raises(self):
        with pytest.raises(ValidationError, match="length must be 9"):
            score5("AGT")

    def test_score3_wrong_length_raises(self):
        with pytest.raises(ValidationError, match="length must be 23"):
            score3("AG")

    def test_score5_batch_wrong_length_raises(self):
        with pytest.raises(ValidationError, match="length must be 9"):
            score5_batch(["cagGTAAGT", "shorter"])

    def test_score3_batch_wrong_length_raises(self):
        with pytest.raises(ValidationError, match="length must be 23"):
            score3_batch(["ttccaaacgaacttttgtAGgga", "short"])


# ---------------------------------------------------------------------------
# Case-insensitivity (the original Perl is case-insensitive; we match)
# ---------------------------------------------------------------------------


class TestCaseInsensitive:
    def test_score5_lowercase_matches_uppercase(self):
        lo = score5("cagGTAAGT")
        hi = score5("CAGGTAAGT")
        assert lo == hi

    def test_score3_lowercase_matches_uppercase(self):
        lo = score3("ttccaaacgaacttttgtAGgga")
        hi = score3("TTCCAAACGAACTTTTGTAGGGA")
        assert lo == hi


# ---------------------------------------------------------------------------
# Caching: matrix accessor returns the same object across calls
# ---------------------------------------------------------------------------


class TestCaching:
    def test_matrix5_cached(self):
        a = get_matrix5()
        b = get_matrix5()
        assert a is b

    def test_matrix3_cached(self):
        a = get_matrix3()
        b = get_matrix3()
        assert a is b
