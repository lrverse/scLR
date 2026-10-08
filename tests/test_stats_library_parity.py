"""BH correction against statsmodels."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from sclr._stats._testing import bh_fdr


@pytest.mark.filterwarnings(
    # SciPy warns about catastrophic cancellation on constant input. The
    # zero-variance tests below feed it exactly that on purpose, to pin
    # the df=1 substitution; the warning is the expected response.
    "ignore:Precision loss occurred in moment calculation:RuntimeWarning"
)
class TestBHMatchesStatsmodels:
    @pytest.mark.parametrize("seed", range(6))
    def test_random_including_ties_and_bounds(self, seed):
        rng = np.random.default_rng(seed)
        for _ in range(60):
            n = int(rng.integers(1, 300))
            p = rng.random(n)
            if seed % 3 == 0:
                p = rng.choice([0.01, 0.2, 0.2, 0.5, 1.0], size=n)
            p[rng.random(n) < 0.1] = 0.0
            p[rng.random(n) < 0.1] = 1.0
            np.testing.assert_allclose(
                bh_fdr(p), multipletests(p, method="fdr_bh")[1],
                rtol=0, atol=1e-12,
            )

    def test_nan_excluded_from_the_correction(self):
        """NaN must not count toward n — it would deflate every q-value."""
        rng = np.random.default_rng(7)
        p = rng.random(50)
        p[[3, 17, 40]] = np.nan
        out = bh_fdr(p)
        keep = ~np.isnan(p)
        assert np.isnan(out[~keep]).all()
        np.testing.assert_allclose(
            out[keep], multipletests(p[keep], method="fdr_bh")[1],
            rtol=0, atol=1e-12,
        )

    def test_mask_restricts_the_correction(self):
        """The masked path equals statsmodels applied to the masked subset alone.

        statsmodels has no masked analogue of its own.
        """
        rng = np.random.default_rng(8)
        p = rng.random(60)
        mask = rng.random(60) < 0.5
        out = bh_fdr(p, mask=mask)
        assert np.isnan(out[~mask]).all()
        np.testing.assert_allclose(
            out[mask], multipletests(p[mask], method="fdr_bh")[1],
            rtol=0, atol=1e-12,
        )

    def test_mask_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="mask shape"):
            bh_fdr(np.array([0.1, 0.2]), mask=np.array([True]))
