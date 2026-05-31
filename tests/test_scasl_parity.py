"""Parity tests for :func:`sclr.pp.knn_impute_psi` and
:func:`sclr.tl.cluster_by_splicing` against the SCASL canonical
algorithm (Xiang & Yang, *Nat Commun* 2024;
``github.com/xryanglab/SCASL``).

Like ``test_die_parity``, this file carries an *independent*
line-by-line Python port of the reference algorithm (here
SCASL's ``normalize.fill_na`` + ``normalize.knn_impute``) and
stresses production against it on random inputs.

Two checks are layered:

1. **Kernel-level** — compare the production
   ``_knn_impute_one_iter_scasl`` to a fresh translation of
   SCASL's R-style numpy loops on random matrices.
2. **End-to-end** — run :func:`pp.knn_impute_psi` on a small
   LongData and confirm the imputed values agree with the oracle
   when both are seeded identically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pp as pp
import sclr.tl as tl
from sclr import LongData
from sclr.pp.knn_impute_psi import (
    _knn_impute_one_iter_scasl,
    _row_mean_prefill,
)


# ---------------------------------------------------------------------------
# Oracle: deliberately literal port of SCASL's normalize.py
# ---------------------------------------------------------------------------


def _scasl_fill_na_oracle(
    psi: np.ndarray, *, rng: np.random.Generator, noise_std: float = 0.01,
) -> np.ndarray:
    """Line-by-line port of SCASL's ``normalize.fill_na`` operating
    in the scLR (cells × sites) layout.

    Reference R::

        def fill_na(df_prob):
            df_fillna = df_prob.copy()
            for i in trange(len(df_prob)):           # row = site
                mean = np.nanmean(df_prob.iloc[i, :].values)
                if np.isnan(mean):
                    mean = 0.5
                df_fillna.iloc[i, :] = df_fillna.iloc[i, :].fillna(mean)
                na_map = df_prob.iloc[i, :].isna().astype(int)
                random_noise = na_map * np.random.randn(len(df_prob.iloc[i, :])) * 0.01
                df_fillna.iloc[i, :] += random_noise
            df_fillna[df_fillna > 1.] = 1.
            df_fillna[df_fillna < 0] = 0
            return df_fillna

    We transpose to (cells × sites) for scLR's convention.
    """
    out = psi.copy()
    n_cells, n_sites = out.shape
    for j in range(n_sites):  # per site (per column in cells × sites)
        col = out[:, j]
        nan_mask = np.isnan(col)
        if (~nan_mask).any():
            mean = float(np.nanmean(col))
        else:
            mean = 0.5
        if np.isnan(mean):
            mean = 0.5
        new = np.where(nan_mask, mean, col)
        noise = nan_mask.astype(np.float64) * rng.standard_normal(n_cells) * noise_std
        out[:, j] = new + noise
    out = np.clip(out, 0.0, 1.0)
    return out


def _scasl_knn_impute_oracle(
    df_fillna: np.ndarray, original_nan_mask: np.ndarray, k: int,
) -> np.ndarray:
    """Line-by-line port of ``normalize.knn_impute`` operating in
    (cells × sites) layout (SCASL stores (sites × cells) and
    transposes inside the function).

    Reference R::

        array_fillna = df_fillna.values.T   # (m=cells, n=sites)
        d = pairwise_euclidean(array_fillna, array_fillna)
        knn[i]   = argsort(d[i])[1:k+1]   # exclude self
        knn_d[i] = sort(d[i])[1:k+1]
        knn_d_inv     = exp(-2 * knn_d / knn_d.std())
        knn_weights[i] = knn_d_inv[i] / sum(knn_d_inv[i])
        knn_val[i]    = average(array_fillna[knn[i]], weights=knn_weights[i])
        df_knn = df_prob.copy()
        for each cell column i:
            df_knn[:, i] = df_knn[:, i].fillna(0)
            df_knn[:, i] += knn_val[i] * na_map.values
        return df_knn
    """
    m = df_fillna.shape[0]
    d = np.zeros((m, m), dtype=np.float64)
    for i in range(m - 1):
        for j in range(i, m):
            d[i][j] = d[j][i] = float(
                np.sqrt(np.sum((df_fillna[i] - df_fillna[j]) ** 2))
            )
    knn = np.zeros((m, k), dtype=np.int64)
    knn_d = np.zeros((m, k), dtype=np.float64)
    for i in range(m):
        knn[i] = np.argsort(d[i])[1:k + 1]
        knn_d[i] = np.sort(d[i])[1:k + 1]
    sd = float(knn_d.std())
    if sd <= 0:
        # Degenerate: uniform weights.
        knn_d_inv = np.ones_like(knn_d)
    else:
        knn_d_inv = np.exp(-2 * knn_d / sd)
    knn_weights = knn_d_inv / knn_d_inv.sum(axis=1, keepdims=True)
    knn_val = np.zeros_like(df_fillna)
    for i in range(m):
        knn_val[i] = np.average(
            df_fillna[knn[i]], axis=0, weights=knn_weights[i],
        )
    out = df_fillna.copy()
    out[original_nan_mask] = knn_val[original_nan_mask]
    return out


def _scasl_full_oracle(
    psi: np.ndarray, *, k: int, n_iter: int, rng: np.random.Generator,
) -> np.ndarray:
    """Run the SCASL pipeline (fill_na + N iterations of knn_impute)."""
    original_nan_mask = np.isnan(psi)
    filled = _scasl_fill_na_oracle(psi, rng=rng)
    for _ in range(n_iter):
        filled = _scasl_knn_impute_oracle(filled, original_nan_mask, k)
    return filled


# ---------------------------------------------------------------------------
# Kernel-level parity
# ---------------------------------------------------------------------------


class TestKnnImputeOneIterParity:
    @pytest.mark.parametrize("seed", range(15))
    def test_random_matrix_matches_oracle(self, seed):
        rng = np.random.default_rng(seed)
        n_cells = int(rng.integers(20, 60))
        n_sites = int(rng.integers(10, 30))
        k = int(rng.integers(3, min(10, n_cells - 1)))
        psi = rng.uniform(0, 1, size=(n_cells, n_sites)).astype(np.float64)
        # Inject ~20% NaN
        mask = rng.random(psi.shape) < 0.2
        psi[mask] = np.nan
        # Use a deterministic prefill from the production helper so we
        # isolate the iteration kernel under test.
        rng_p = np.random.default_rng(seed + 100)
        filled = _row_mean_prefill(psi, rng=rng_p, noise_std=0.01)
        nan_mask = np.isnan(psi)
        prod = _knn_impute_one_iter_scasl(
            filled, original_nan_mask=nan_mask, k=k,
        )
        oracle = _scasl_knn_impute_oracle(filled, nan_mask, k)
        # The production kernel uses a vectorised Euclidean distance
        # (‖x‖² + ‖y‖² − 2⟨x, y⟩) while the oracle uses the pairwise
        # loop. They should agree to floating-point precision.
        np.testing.assert_allclose(prod, oracle, rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize("k", [3, 5, 8])
    def test_preserves_observed_values(self, k):
        """Iteration must not alter originally-observed positions
        (SCASL contract)."""
        rng = np.random.default_rng(7)
        n_cells, n_sites = 30, 20
        psi = rng.uniform(0, 1, (n_cells, n_sites))
        mask = rng.random(psi.shape) < 0.3
        psi[mask] = np.nan
        nan_mask = np.isnan(psi)
        filled = _row_mean_prefill(
            psi, rng=np.random.default_rng(1), noise_std=0.01,
        )
        prod = _knn_impute_one_iter_scasl(
            filled, original_nan_mask=nan_mask, k=k,
        )
        # All NON-NaN positions in psi must equal the prefilled values
        # (which themselves equal psi at observed positions: prefill
        # only modifies NaN positions).
        np.testing.assert_allclose(
            prod[~nan_mask], psi[~nan_mask], rtol=1e-12, atol=1e-12,
        )

    def test_imputed_values_lie_in_unit_interval_for_psi_input(self):
        """If the prefilled matrix is in [0, 1] (PSI-valued), the
        weighted-average step keeps imputed values inside [0, 1]."""
        rng = np.random.default_rng(0)
        n_cells, n_sites = 40, 15
        psi = rng.uniform(0, 1, (n_cells, n_sites))
        mask = rng.random(psi.shape) < 0.25
        psi[mask] = np.nan
        nan_mask = np.isnan(psi)
        filled = _row_mean_prefill(
            psi, rng=np.random.default_rng(2), noise_std=0.01,
        )
        prod = _knn_impute_one_iter_scasl(
            filled, original_nan_mask=nan_mask, k=5,
        )
        assert prod[nan_mask].min() >= 0.0
        assert prod[nan_mask].max() <= 1.0


# ---------------------------------------------------------------------------
# Prefill parity
# ---------------------------------------------------------------------------


class TestRowMeanPrefillParity:
    @pytest.mark.parametrize("seed", range(10))
    def test_matches_oracle(self, seed):
        rng_prod = np.random.default_rng(seed)
        rng_oracle = np.random.default_rng(seed)
        psi = np.random.default_rng(seed + 1).uniform(
            0, 1, size=(50, 18),
        ).astype(np.float64)
        psi[np.random.default_rng(seed + 2).random(psi.shape) < 0.3] = np.nan
        prod = _row_mean_prefill(psi, rng=rng_prod, noise_std=0.01)
        oracle = _scasl_fill_na_oracle(psi, rng=rng_oracle, noise_std=0.01)
        np.testing.assert_allclose(prod, oracle, rtol=1e-12, atol=1e-12)

    def test_observed_values_unchanged(self):
        rng = np.random.default_rng(0)
        psi = rng.uniform(0, 1, (40, 12))
        mask = rng.random(psi.shape) < 0.2
        psi[mask] = np.nan
        out = _row_mean_prefill(psi, rng=np.random.default_rng(1))
        np.testing.assert_array_equal(out[~mask], psi[~mask])

    def test_all_nan_row_defaults_to_half(self):
        psi = np.full((10, 3), np.nan)
        out = _row_mean_prefill(
            psi, rng=np.random.default_rng(0), noise_std=0.0,
        )
        # With noise_std=0, every cell in every column gets the column
        # mean = 0.5 fallback.
        np.testing.assert_array_equal(out, np.full_like(psi, 0.5))


# ---------------------------------------------------------------------------
# End-to-end parity
# ---------------------------------------------------------------------------


def _build_psi_longdata(
    *, n_cells: int = 60, n_events: int = 20, nan_frac: float = 0.25,
    seed: int = 0,
) -> LongData:
    rng = np.random.default_rng(seed)
    cells = [f"c{i}" for i in range(n_cells)]
    psi = rng.uniform(0, 1, (n_cells, n_events)).astype(np.float32)
    psi[rng.random(psi.shape) < nan_frac] = np.nan
    event = AnnData(
        X=psi,
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(
            {"event_type": ["SE"] * n_events,
             "gene_id": [f"G{i % 5}" for i in range(n_events)]},
            index=[f"ev{i}" for i in range(n_events)],
        ),
    )
    gene = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 5), dtype=np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=[f"G{i}" for i in range(5)]),
    )
    tx = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 5), dtype=np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": [f"G{i}" for i in range(5)]}, index=[f"t{i}" for i in range(5)]),
    )
    return LongData({"gene": gene, "transcript": tx, "event": event})


class TestKnnImputePsiEndToEndParity:
    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_full_pipeline_matches_oracle(self, seed):
        """Compare the production :func:`pp.knn_impute_psi` to a
        fresh full-pipeline oracle. Both consume the same seed so
        prefill noise is identical."""
        ld = _build_psi_longdata(seed=seed)
        psi_in = np.asarray(ld.mod["event"].X, dtype=np.float64)
        # Production
        pp.knn_impute_psi(
            ld, on="event", layer=None,
            init_fill="row_mean",
            n_neighbors=5, n_iter=3, noise_std=0.01,
            random_state=seed,
        )
        prod = np.asarray(ld.mod["event"].layers["psi_imputed"], dtype=np.float64)
        # Oracle
        oracle = _scasl_full_oracle(
            psi_in, k=5, n_iter=3, rng=np.random.default_rng(seed),
        )
        np.testing.assert_allclose(prod, oracle, rtol=1e-7, atol=1e-7)

    def test_init_fill_zero_skips_row_mean(self):
        ld = _build_psi_longdata(seed=0)
        pp.knn_impute_psi(
            ld, on="event", init_fill="zero",
            n_neighbors=5, n_iter=2, random_state=0,
        )
        # Implementation detail: zero-init produces different values
        # than row_mean — we just confirm the call works and the
        # imputed layer fills every originally-NaN cell.
        ind = np.asarray(ld.mod["event"].layers["psi_observed_mask"])
        imp = np.asarray(ld.mod["event"].layers["psi_imputed"])
        assert not np.isnan(imp[ind.astype(bool)]).any()

    def test_indicator_layer_optional(self):
        ld = _build_psi_longdata(seed=0)
        pp.knn_impute_psi(
            ld, on="event", indicator_layer_added=None,
            n_neighbors=5, n_iter=2, random_state=0,
        )
        assert "psi_imputed" in ld.mod["event"].layers
        assert "psi_observed_mask" not in ld.mod["event"].layers


# ---------------------------------------------------------------------------
# cluster_by_splicing — SCASL canonical constructors
# ---------------------------------------------------------------------------


class TestClusterBySplicingSCASLParity:
    def test_spectral_uses_affinity_nearest_neighbors(self, monkeypatch):
        """Production must instantiate ``SpectralClustering`` with
        ``affinity='nearest_neighbors'`` (the SCASL convention), not
        with a precomputed graph. We monkeypatch ``sklearn.cluster``
        at the module level — the production helper's call-time
        ``from sklearn.cluster import SpectralClustering`` resolves
        to the patched class."""
        from sklearn import cluster as sk_cluster
        captured: dict = {}
        real_cls = sk_cluster.SpectralClustering

        class _Spy(real_cls):
            def __init__(self, **kwargs):
                captured.update(kwargs)
                super().__init__(**kwargs)

        monkeypatch.setattr(sk_cluster, "SpectralClustering", _Spy)
        ld = _build_psi_longdata(n_cells=40, n_events=12, seed=0)
        tl.cluster_by_splicing(
            ld, on="event", cluster="spectral", k=2,
            n_pca=4, random_state=7,
        )
        assert captured.get("affinity") == "nearest_neighbors"
        assert captured.get("random_state") == 7

    def test_indicator_features_default_on(self):
        """SCASL feeds the indicator layer to PCA. Production must
        default to ``use_indicator_features=True``."""
        ld = _build_psi_longdata(n_cells=40, n_events=10, seed=0)
        pp.knn_impute_psi(
            ld, on="event", n_neighbors=5, n_iter=2, random_state=0,
        )
        n_pca_dim_default = 20

        tl.cluster_by_splicing(
            ld, on="event", cluster="kmeans", k=2,
            n_pca=n_pca_dim_default, kmeans_random_state=0,
        )
        # With indicator features, PCA input is (cells × 2·n_events).
        # Without it, PCA input is (cells × n_events). The PCA matrix
        # dimensions should reflect the wider input.
        pca = ld.mod["event"].obsm["X_splicing_pca"]
        # PCA dim is min(n_pca_dim_default, n_features-1, n_samples-1)
        # With indicator features: n_features = 2*10 = 20 → dim = min(20, 19, 39) = 19
        # Without: n_features = 10 → dim = min(20, 9, 39) = 9
        assert pca.shape[1] >= 10, (
            "PCA dim too small — likely the indicator features were not "
            f"concatenated. Got dim {pca.shape[1]}."
        )

    def test_indicator_features_off_uses_imputed_only(self):
        ld = _build_psi_longdata(n_cells=40, n_events=10, seed=0)
        pp.knn_impute_psi(
            ld, on="event", n_neighbors=5, n_iter=2, random_state=0,
        )
        tl.cluster_by_splicing(
            ld, on="event", cluster="kmeans", k=2,
            n_pca=20, kmeans_random_state=0,
            use_indicator_features=False,
        )
        pca = ld.mod["event"].obsm["X_splicing_pca"]
        # Without indicator, n_features = n_events = 10 → PCA dim = 9.
        assert pca.shape[1] == 9
