"""Parity for the primitives scLR hand-rolls instead of calling.

``_welch_ttest_columns`` and :func:`bh_fdr` each reproduce a library
function — SciPy's Welch t-test and statsmodels' Benjamini-Hochberg —
for reasons of batching and NaN policy that the library versions do not
offer. Both claimed agreement in their docstrings without a test to hold
them to it. These are that test: the library is the oracle, and any
divergence is scLR's bug.

The degenerate-variance cases matter most. SciPy substitutes ``df = 1``
when the Welch-Satterthwaite ratio is 0/0, on the reasoning that the
variances are then zero and the df is irrelevant; that convention is
reproduced here, so it has to be pinned rather than rediscovered.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sclr._stats._testing import bh_fdr
from sclr.tl.switch import _welch_ttest_columns


def _scipy_per_column(a: np.ndarray, b: np.ndarray):
    """Column-wise ``ttest_ind(equal_var=False)`` with NaNs dropped."""
    t = np.full(a.shape[1], np.nan)
    p = np.full(a.shape[1], np.nan)
    for j in range(a.shape[1]):
        aj = a[:, j][~np.isnan(a[:, j])]
        bj = b[:, j][~np.isnan(b[:, j])]
        if len(aj) < 2 or len(bj) < 2:
            continue
        t[j], p[j] = stats.ttest_ind(aj, bj, equal_var=False)
    return t, p


def _assert_matches_scipy(a, b, *, atol=1e-11):
    n_a, n_b, stat, pval = _welch_ttest_columns(a, b)
    t_ref, p_ref = _scipy_per_column(a, b)
    testable = (n_a >= 2) & (n_b >= 2)
    np.testing.assert_array_equal(
        n_a[testable], (~np.isnan(a[:, testable])).sum(axis=0)
    )
    both = testable & np.isfinite(t_ref)
    assert both.any(), "fixture produced no testable column"
    np.testing.assert_allclose(stat[both], t_ref[both], rtol=0, atol=atol)
    np.testing.assert_allclose(pval[both], p_ref[both], rtol=0, atol=atol)


@pytest.mark.filterwarnings(
    # SciPy warns about catastrophic cancellation on constant input. The
    # zero-variance tests below feed it exactly that on purpose, to pin
    # the df=1 substitution; the warning is the expected response.
    "ignore:Precision loss occurred in moment calculation:RuntimeWarning"
)
class TestWelchMatchesScipy:
    def test_balanced(self):
        rng = np.random.default_rng(0)
        _assert_matches_scipy(
            rng.normal(size=(40, 200)), rng.normal(0.4, 1.3, size=(35, 200))
        )

    def test_heavy_nan(self):
        """The reason this is hand-rolled: per-column NaN masks."""
        rng = np.random.default_rng(1)
        a = rng.normal(size=(60, 300))
        b = rng.normal(size=(60, 300))
        a[rng.random(a.shape) < 0.45] = np.nan
        b[rng.random(b.shape) < 0.45] = np.nan
        _assert_matches_scipy(a, b)

    def test_unequal_n_and_variance(self):
        """Where Welch and Student diverge, so a mix-up would show."""
        rng = np.random.default_rng(2)
        _assert_matches_scipy(
            rng.normal(0, 0.05, size=(80, 150)),
            rng.normal(0.1, 5.0, size=(6, 150)),
        )

    def test_minimum_n(self):
        rng = np.random.default_rng(3)
        _assert_matches_scipy(
            rng.normal(size=(2, 100)), rng.normal(size=(2, 100))
        )

    def test_large_offset(self):
        """Two-pass variance: a shared offset must cancel."""
        rng = np.random.default_rng(4)
        _assert_matches_scipy(
            rng.normal(1e8, 1e3, size=(30, 100)),
            rng.normal(1e8, 1e3, size=(30, 100)),
            atol=1e-9,
        )

    def test_both_sides_constant_different_means(self):
        """Zero variance both sides — SciPy's df=1 branch. Expect ±inf, p=0."""
        a = np.full((5, 4), 3.0)
        b = np.full((5, 4), 7.0)
        _, _, stat, pval = _welch_ttest_columns(a, b)
        t_ref, p_ref = _scipy_per_column(a, b)
        np.testing.assert_array_equal(stat, t_ref)
        np.testing.assert_array_equal(pval, p_ref)
        assert np.isneginf(stat).all() and (pval == 0.0).all()

    def test_both_sides_constant_identical_means(self):
        """0/0 in the statistic itself — NaN, not a spurious 0."""
        a = np.full((5, 4), 2.0)
        _, _, stat, pval = _welch_ttest_columns(a, a.copy())
        t_ref, p_ref = _scipy_per_column(a, a.copy())
        assert np.isnan(stat).all() and np.isnan(t_ref).all()
        assert np.isnan(pval).all() and np.isnan(p_ref).all()

    def test_one_side_constant(self):
        rng = np.random.default_rng(5)
        _assert_matches_scipy(np.full((5, 4), 3.0), rng.normal(size=(7, 4)))

    def test_fuzz_random_shapes(self):
        rng = np.random.default_rng(6)
        worst_t = worst_p = 0.0
        for _ in range(200):
            m, k = int(rng.integers(2, 25)), int(rng.integers(2, 25))
            x = rng.normal(rng.normal(0, 3), abs(rng.normal(0, 2)) + 1e-3, (m, 1))
            y = rng.normal(rng.normal(0, 3), abs(rng.normal(0, 2)) + 1e-3, (k, 1))
            if rng.random() < 0.3:
                x[rng.random(x.shape) < 0.3] = np.nan
                y[rng.random(y.shape) < 0.3] = np.nan
            n_a, n_b, stat, pval = _welch_ttest_columns(x, y)
            if n_a[0] < 2 or n_b[0] < 2:
                continue
            t_ref, p_ref = _scipy_per_column(x, y)
            if np.isfinite(t_ref[0]):
                worst_t = max(worst_t, abs(stat[0] - t_ref[0]))
                worst_p = max(worst_p, abs(pval[0] - p_ref[0]))
        assert worst_t < 1e-10 and worst_p < 1e-11

    def test_under_two_finite_values_is_nan(self):
        """The caller's skip contract: n < 2 on a side yields NaN, not a value."""
        a = np.array([[1.0], [np.nan], [np.nan]])
        b = np.array([[2.0], [3.0], [4.0]])
        n_a, n_b, stat, pval = _welch_ttest_columns(a, b)
        assert n_a[0] == 1 and n_b[0] == 3
        assert np.isnan(stat[0]) and np.isnan(pval[0])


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
        """The masked path has no statsmodels analogue; it must equal
        statsmodels applied to the masked subset alone."""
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
