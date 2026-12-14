"""Primitive-level parity for ``tl.coordinated_splicing``.

No published algorithm defines this composition, so each primitive is
checked against its canonical reference (``scipy.stats.spearmanr``, the
Phipson-Smyth permutation p) and the whole is checked for recovering a
planted coordinated triangle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from sclr._stats._association import fisher_z_combine, pairwise_spearman_nan_aware
from sclr._stats._testing import perm_z_p

# ===========================================================================
# 1. pairwise_spearman_nan_aware parity vs scipy.stats.spearmanr
# ===========================================================================


class TestSpearmanParity:
    @pytest.mark.parametrize("seed", range(20))
    def test_matches_scipy_per_pair(self, seed):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(60, 200))
        n_cols = int(rng.integers(3, 7))
        # Sample with small NaN rate so the intersection still beats
        # the ``min_shared`` floor.
        df = pd.DataFrame(
            rng.normal(size=(n, n_cols)),
            columns=[f"f{i}" for i in range(n_cols)],
        )
        # Scatter ~10% NaN
        mask = rng.random((n, n_cols)) < 0.10
        df.values[mask] = np.nan
        scLR = pairwise_spearman_nan_aware(df, df.columns, min_shared=30)
        for _, row in scLR.iterrows():
            a = df[row["feature1"]].to_numpy()
            b = df[row["feature2"]].to_numpy()
            keep = ~np.isnan(a) & ~np.isnan(b)
            assert keep.sum() == row["n_shared_cells"]
            oracle_r, _ = spearmanr(a[keep], b[keep])
            assert abs(row["r_obs"] - oracle_r) < 1e-12

    def test_min_shared_filter(self):
        """Pairs with fewer than ``min_shared`` overlapping non-NaN rows are omitted.

        This is scipy's pairwise-complete behaviour.
        """
        n = 100
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
        })
        # Knock out >70% of column b so the intersection is < 30
        df.loc[: int(n * 0.75), "b"] = np.nan
        out = pairwise_spearman_nan_aware(df, ["a", "b"], min_shared=30)
        assert len(out) == 0

    def test_perfect_rank_correlation_recovered(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=200)
        df = pd.DataFrame({
            "a": x,
            "b": x ** 3,   # monotone increasing → Spearman = 1
            "c": -x,       # monotone decreasing → Spearman = -1
        })
        out = pairwise_spearman_nan_aware(df, df.columns, min_shared=30)
        r = {(row["feature1"], row["feature2"]): row["r_obs"]
             for _, row in out.iterrows()}
        assert abs(r[("a", "b")] - 1.0) < 1e-12
        assert abs(r[("a", "c")] - (-1.0)) < 1e-12


# ===========================================================================
# 2. fisher_z_combine parity
# ===========================================================================


class TestFisherZ:
    def test_fisher_z_combine_collapses_to_single_r(self):
        """With identical r across groups, the combined r equals that r."""
        r, _p, n = fisher_z_combine([0.4, 0.4, 0.4], [100, 100, 100])
        assert abs(r - 0.4) < 1e-9
        assert n == 3

    def test_fisher_z_combine_weights_by_n(self):
        """A very large n on one group pulls the combined r toward that group's r."""
        r, _, _ = fisher_z_combine([0.1, 0.9], [5000, 50])
        # The 5000-cell group at r=0.1 should dominate.
        assert r < 0.4


# ===========================================================================
# 3. Permutation p and z parity
# ===========================================================================


class TestPermP:
    def test_p_is_phipson_smyth(self):
        rng = np.random.default_rng(0)
        null = rng.normal(size=1000)
        _z, p, k, n_valid = perm_z_p(2.0, null)
        mu = float(null.mean())
        k_oracle = int(np.sum(np.abs(null - mu) >= abs(2.0 - mu) - 1e-12 * max(abs(2.0 - mu), 1.0)))
        assert k[0] == k_oracle
        assert n_valid[0] == 1000
        assert abs(p[0] - (k_oracle + 1) / 1001) < 1e-12

    def test_z_matches_standardized_distance(self):
        rng = np.random.default_rng(1)
        null = rng.normal(loc=0.0, scale=0.1, size=500)
        z, *_ = perm_z_p(0.5, null)
        assert abs(z[0] - (0.5 - null.mean()) / null.std()) < 1e-10

    def test_rows_are_independent(self):
        rng = np.random.default_rng(2)
        null = rng.normal(size=(3, 400))
        null[1, :50] = np.nan
        r_obs = np.array([0.1, -0.3, 2.5])
        z, p, k, n_valid = perm_z_p(r_obs, null)
        for i in range(3):
            zi, pi, ki, ni = perm_z_p(r_obs[i], null[i])
            assert z[i] == zi[0]
            assert p[i] == pi[0]
            assert k[i] == ki[0]
            assert n_valid[i] == ni[0]

    def test_small_null_returns_nan(self):
        """Fewer than 10 finite draws cannot support a permutation p."""
        z, p, k, n_valid = perm_z_p(0.5, np.array([0.1, 0.2, 0.3, np.nan, np.nan]))
        assert np.isnan(z[0])
        assert np.isnan(p[0])
        assert n_valid[0] == 3
        assert k[0] == 0


# ===========================================================================
# 4. End-to-end recovery on synthetic coordinated structure
# ===========================================================================


class TestEndToEndRecovery:
    def test_recovery_via_tl_coordinated_splicing(self):
        """Plant a triangle of coordinated features and confirm the pipeline recovers them.

        The pipeline is Spearman → multinomial perm null → z.
        """
        import scipy.sparse as sp
        from anndata import AnnData

        from sclr import LongData, tl

        rng = np.random.default_rng(7)
        n_cells = 240
        n_clusters = 3
        clusters = np.repeat(np.arange(n_clusters), n_cells // n_clusters)
        # 3 coordinated genes share a latent — assign a per-cell latent
        # signal driving their dominant-transcript fraction.
        latent_g123 = rng.normal(size=n_cells)
        # Build transcript-level counts: each gene has 4 transcripts.
        # For coordinated genes, transcript 0's share follows the latent.
        K = 4
        def gene_counts(latent: np.ndarray, signal: bool):
            # Map latent → p0 in (0, 1) via logistic; others share the rest.
            p0 = 1.0 / (1.0 + np.exp(-latent if signal else rng.normal(size=n_cells)))
            counts = np.zeros((n_cells, K), dtype=np.float32)
            n_reads = rng.poisson(40, size=n_cells)
            for c in range(n_cells):
                if n_reads[c] == 0:
                    continue
                p = np.array([p0[c], (1 - p0[c]) / 3, (1 - p0[c]) / 3, (1 - p0[c]) / 3])
                counts[c] = rng.multinomial(int(n_reads[c]), p)
            return counts
        coord = [gene_counts(latent_g123, signal=True) for _ in range(3)]
        noise = [gene_counts(latent_g123, signal=False) for _ in range(5)]
        all_tx = np.hstack(coord + noise)
        genes = (
            ["G_COORD_1"] * K + ["G_COORD_2"] * K + ["G_COORD_3"] * K
            + [f"G_NOISE_{i}" for i in range(5) for _ in range(K)]
        )
        tx_ids = [f"tx_{i}" for i in range(all_tx.shape[1])]
        cells = [f"c{i}" for i in range(n_cells)]
        tx_ad = AnnData(
            X=sp.csr_matrix(all_tx),
            obs=pd.DataFrame({"cluster": clusters.astype(str)}, index=cells),
            var=pd.DataFrame({"gene_id": genes}, index=tx_ids),
        )
        gene_X = sp.csr_matrix(
            np.column_stack([
                all_tx[:, i * K : (i + 1) * K].sum(axis=1)
                for i in range(8)
            ])
        )
        gene_ad = AnnData(
            X=gene_X,
            obs=pd.DataFrame({"cluster": clusters.astype(str)}, index=cells),
            var=pd.DataFrame(index=[
                "G_COORD_1", "G_COORD_2", "G_COORD_3",
                *[f"G_NOISE_{i}" for i in range(5)],
            ]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})

        tl.coordinated_splicing(
            ld,
            candidates=[
                "G_COORD_1", "G_COORD_2", "G_COORD_3",
                *[f"G_NOISE_{i}" for i in range(5)],
            ],
            n_perms=200, min_shared_cells=30,
            groupby="cluster",
            random_state=0,
            detect_modules=False,
        )
        res = ld.mod["gene"].uns["coordinated_splicing"]["tables"]["scores"]
        # All three planted G_COORD pairs must have the largest |z|.
        planted = {
            tuple(sorted([a, b])): True
            for a, b in [
                ("G_COORD_1", "G_COORD_2"),
                ("G_COORD_1", "G_COORD_3"),
                ("G_COORD_2", "G_COORD_3"),
            ]
        }
        res = res.copy()
        res["pair"] = res.apply(
            lambda r: tuple(sorted([r["feature1"], r["feature2"]])), axis=1,
        )
        top3 = (
            res.assign(abs_z=res["z_score"].abs())
            .sort_values("abs_z", ascending=False).head(3)["pair"].tolist()
        )
        recovered = sum(1 for p in top3 if p in planted)
        assert recovered == 3, (
            f"recovered {recovered}/3 planted coordinated pairs; "
            f"top3 = {top3}"
        )
