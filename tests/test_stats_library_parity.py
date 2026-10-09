"""Check BH correction values and the scLR masking/NaN contract."""

from __future__ import annotations

import numpy as np
import pytest

from sclr._stats._testing import bh_fdr


class TestBHCorrection:
    @pytest.mark.parametrize(
        ("p_values", "expected"),
        [
            pytest.param([0.04, 0.01, 0.03, 0.2], [0.04 * 4 / 3, 0.04, 0.04 * 4 / 3, 0.2],
                         id="unsorted-and-monotonic-adjustment"),
            pytest.param([0, 0.02, 0.02, 1], [0, 0.02 * 4 / 3, 0.02 * 4 / 3, 1],
                         id="ties-and-boundaries"),
            pytest.param([0.3], [0.3], id="single-hypothesis"),
            pytest.param([], [], id="no-hypotheses"),
        ],
    )
    def test_hand_calculated_q_values(self, p_values, expected):
        np.testing.assert_allclose(bh_fdr(np.array(p_values)), expected, rtol=0, atol=1e-12)

    def test_nan_excluded_from_the_correction(self):
        """Missing tests do not increase the number of corrected hypotheses."""
        p = np.array([0.01, np.nan, 0.04, 0.2])
        np.testing.assert_allclose(bh_fdr(p), [0.03, np.nan, 0.06, 0.2], rtol=0, atol=1e-12)

    def test_mask_restricts_the_correction(self):
        p = np.array([0.001, 0.01, 0.04, 0.2, np.nan])
        mask = np.array([False, True, True, False, True])
        np.testing.assert_allclose(
            bh_fdr(p, mask=mask), [np.nan, 0.02, 0.04, np.nan, np.nan], rtol=0, atol=1e-12,
        )

    def test_mask_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="mask shape"):
            bh_fdr(np.array([0.1, 0.2]), mask=np.array([True]))
