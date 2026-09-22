"""Moran's I and its KNN weights, against the canonical formula.

``morans_I`` reproduces ``esda.Moran`` — ``n/S0 · z'Wz / z'z`` on
mean-centred ``z`` — with a NaN policy esda does not have. The formula
is pinned here against a direct transcription of esda's ``__calc``, so
the two cannot drift; ``esda`` itself is not imported, since it is not a
declared dependency.

The duplicate-coordinate case is the one that bit: ``cKDTree`` breaks
distance ties arbitrarily, so cells sharing a spot are not guaranteed to
be their own nearest neighbour, and slicing self off by position left a
self-loop. A self-loop adds ``w_ii·z_i² ≥ 0`` to Moran's numerator and
inflates I unconditionally.
"""

from __future__ import annotations

import numpy as np
import pytest

from sclr._stats._spatial import (
    knn_spatial_weights,
    morans_I,
    morans_I_permutation_p,
)


def _esda_calc(x: np.ndarray, W) -> float:
    """Transcription of ``esda.moran.Moran.__calc`` + ``__moments``."""
    y = np.asarray(x, dtype=float)
    z = y - y.mean()
    z2ss = float((z * z).sum())
    inum = float((z * (W @ z)).sum())
    return len(y) / float(W.sum()) * inum / z2ss


class TestMoransI:
    @pytest.mark.parametrize("row_normalize", [True, False])
    def test_matches_canonical_formula(self, row_normalize):
        rng = np.random.default_rng(0)
        for trial in range(25):
            n = int(rng.integers(30, 200))
            coords = rng.normal(size=(n, 2))
            W = knn_spatial_weights(
                coords, k=int(rng.integers(3, 12)), row_normalize=row_normalize
            )
            x = (
                coords[:, 0] * 2.0 + rng.normal(0, 0.5, n)
                if trial % 2
                else rng.normal(size=n)
            )
            assert morans_I(x, W=W) == pytest.approx(
                _esda_calc(x, W), rel=0, abs=1e-10
            )

    def test_nan_is_the_induced_subgraph(self):
        """NaN cells are dropped from W's rows and columns, nothing else.

        Rows are deliberately not re-standardised afterwards, so this
        must equal the plain formula on the sub-matrix.
        """
        rng = np.random.default_rng(1)
        n = 120
        coords = rng.normal(size=(n, 2))
        W = knn_spatial_weights(coords, k=6)
        x = coords[:, 0] + rng.normal(0, 0.4, n)
        keep = rng.random(n) >= 0.25
        x_nan = x.copy()
        x_nan[~keep] = np.nan
        assert morans_I(x_nan, W=W) == pytest.approx(
            _esda_calc(x[keep], W[keep][:, keep]), rel=0, abs=1e-10
        )

    def test_uniform_missingness_cancels(self):
        """``n / S0`` scales up by exactly what the numerator loses."""
        rng = np.random.default_rng(2)
        coords = rng.normal(size=(150, 2))
        W = knn_spatial_weights(coords, k=5)
        x = coords[:, 0] + rng.normal(0, 0.3, 150)
        sub = np.zeros(150, dtype=bool)
        sub[:100] = True
        x_nan = np.where(sub, x, np.nan)
        assert morans_I(x_nan, W=W) == pytest.approx(
            _esda_calc(x[sub], W[sub][:, sub]), rel=0, abs=1e-10
        )

    def test_degenerate_inputs_are_nan(self):
        rng = np.random.default_rng(3)
        W = knn_spatial_weights(rng.normal(size=(50, 2)), k=4)
        assert np.isnan(morans_I(np.full(50, 2.0), W=W))          # zero variance
        x = np.full(50, np.nan)
        x[:2] = [1.0, 2.0]
        assert np.isnan(morans_I(x, W=W))                          # n < 3


class TestKnnWeights:
    def test_no_self_loops_distinct_coords(self):
        rng = np.random.default_rng(4)
        W = knn_spatial_weights(rng.normal(size=(200, 2)), k=5)
        assert W.diagonal().sum() == 0.0

    def test_no_self_loops_with_duplicate_coords(self):
        """Several cells on one spot: self is not necessarily neighbour 0."""
        rng = np.random.default_rng(5)
        coords = rng.normal(size=(60, 2))
        coords[10:16] = coords[10]
        coords[30:33] = coords[30]
        W = knn_spatial_weights(coords, k=4)
        assert W.diagonal().sum() == 0.0
        degrees = np.asarray((W > 0).sum(axis=1)).ravel()
        assert set(degrees.tolist()) == {4}

    def test_more_duplicates_than_k_plus_one(self):
        """Self may be absent from the candidate list entirely."""
        rng = np.random.default_rng(6)
        coords = rng.normal(size=(40, 2))
        coords[:12] = coords[0]
        W = knn_spatial_weights(coords, k=3)
        assert W.diagonal().sum() == 0.0
        assert set(np.asarray((W > 0).sum(axis=1)).ravel().tolist()) == {3}

    def test_row_normalized_rows_sum_to_one(self):
        rng = np.random.default_rng(7)
        W = knn_spatial_weights(rng.normal(size=(80, 2)), k=6)
        np.testing.assert_allclose(
            np.asarray(W.sum(axis=1)).ravel(), 1.0, rtol=0, atol=1e-12
        )

    def test_invalid_k_raises(self):
        coords = np.random.default_rng(8).normal(size=(10, 2))
        with pytest.raises(ValueError, match="invalid k"):
            knn_spatial_weights(coords, k=0)
        with pytest.raises(ValueError, match="invalid k"):
            knn_spatial_weights(coords, k=10)


class TestPermutationCalibration:
    def test_null_is_calibrated_under_clustered_missingness(self):
        """Values spatially random, coverage spatially clustered.

        The permutation keeps the NaN pattern fixed and shuffles the
        observed values among the observed cells, so this checks that
        structured missingness — not the signal — does not manufacture
        significance.
        """
        rng = np.random.default_rng(9)
        n = 300
        coords = rng.random((n, 2))
        W = knn_spatial_weights(coords, k=8)
        p_missing = np.where(coords[:, 0] < 0.5, 0.7, 0.05)
        hits = 0
        reps = 60
        for rep in range(reps):
            x = rng.normal(size=n)
            x[rng.random(n) < p_missing] = np.nan
            _, p = morans_I_permutation_p(
                x, W=W, n_permutations=99,
                rng=np.random.default_rng(100 + rep),
            )
            hits += p < 0.05
        # Generous band: 60 reps at alpha=0.05 has SE ~0.028.
        assert hits / reps < 0.20, f"{hits}/{reps} false positives"
