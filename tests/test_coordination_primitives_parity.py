"""Primitive-level parity tests for ``tl.coordinated_splicing``.

Unlike the SQANTI3 / FLAIR / SCOTCH / Longcell rounds, there is **no
canonical published algorithm** to oracle-test ``tl.coordinated_splicing``
against. The package historically cited Isosceles (``Genentech/Isosceles``)
as inspiration, but Isosceles' actual exported API
(``add_psi_counts``, ``transcript_to_psi``, ``find_isoswitch`` —
Wilcoxon-based — and ``calculate_psi_ratio_matrix`` — a heatmap
helper, not a test) does not include a Spearman / multinomial /
permutation coordination tool. scLR's
``method='spearman_multinomial_perm'`` is its own composition of
well-defined statistical primitives, so the right parity story is:

  1. Each primitive matches its canonical reference
     (``scipy.stats.spearmanr``, the exact Clopper-Pearson interval
     from ``scipy.stats.beta.ppf``, the multinomial sampler from
     ``numpy.random.Generator.multinomial``).
  2. End-to-end behaviour on synthetic data with known coordination
     structure recovers the planted truth markedly better than
     chance.

These tests therefore have **no oracle for the composition** — they
guarantee correctness of the parts plus a sanity floor on the whole.
This is honest about what we can prove given the upstream reference
state; do not interpret a passing run as "matches Isosceles".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta, norm, spearmanr

from sclr._stats._correlation import (
    fisher_z_combine,
    pairwise_spearman_nan_aware,
    spearman_per_group,
)
from sclr._stats._permutation import perm_p_with_clopper_pearson_upper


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
        """Pairs with fewer than ``min_shared`` overlapping non-NaN rows
        must be omitted (matches scipy's pairwise=complete behaviour)."""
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
# 2. spearman_per_group + fisher_z_combine parity
# ===========================================================================


class TestPerGroupSpearman:
    def test_per_group_matches_scipy(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=200)
        y = rng.normal(size=200)
        group = np.repeat(["A", "B"], 100)
        out = spearman_per_group(x, y, group, min_n=20)
        for g in ("A", "B"):
            r_oracle, _ = spearmanr(x[group == g], y[group == g])
            assert abs(out[g][0] - r_oracle) < 1e-12
            assert out[g][1] == 100

    def test_fisher_z_combine_collapses_to_single_r(self):
        """With identical r across groups, the combined r equals that r."""
        r, p, n = fisher_z_combine([0.4, 0.4, 0.4], [100, 100, 100])
        assert abs(r - 0.4) < 1e-9
        assert n == 3

    def test_fisher_z_combine_weights_by_n(self):
        """A very large n on one group should pull the combined r
        toward that group's r."""
        r, _, _ = fisher_z_combine([0.1, 0.9], [5000, 50])
        # The 5000-cell group at r=0.1 should dominate.
        assert r < 0.4


# ===========================================================================
# 3. Multinomial permutation null + Clopper-Pearson upper bound parity
# ===========================================================================


class TestPermPClopperPearson:
    def test_clopper_pearson_matches_scipy_beta_ppf(self):
        """The upper Clopper-Pearson bound at level 0.975 is
        ``Beta.ppf(0.975, k+1, n−k)``."""
        rng = np.random.default_rng(0)
        # Construct a null with a known fraction of extremes.
        n_null = 1000
        null = rng.normal(size=n_null)
        r_obs = 2.0  # chosen so a few null draws are at least as extreme
        z, p_point, p_upper, k, n_valid = perm_p_with_clopper_pearson_upper(
            r_obs, null, ci_quantile=0.975,
        )
        oracle_upper = float(beta.ppf(0.975, k + 1, n_valid - k)) if k < n_valid else 1.0
        assert abs(p_upper - oracle_upper) < 1e-12
        # p_point = (k+1)/(n_valid+1) (Phipson-Smyth)
        assert abs(p_point - (k + 1) / (n_valid + 1)) < 1e-12

    def test_z_matches_standardized_distance(self):
        rng = np.random.default_rng(1)
        null = rng.normal(loc=0.0, scale=0.1, size=500)
        r_obs = 0.5
        z, *_ = perm_p_with_clopper_pearson_upper(r_obs, null)
        z_oracle = (r_obs - null.mean()) / null.std()
        assert abs(z - z_oracle) < 1e-10

    def test_small_null_returns_nan(self):
        """Permutation null with < 10 valid draws must return NaN — the
        sample is too small to support the Clopper-Pearson assumption."""
        null = np.array([0.1, 0.2, 0.3, np.nan, np.nan])
        z, p_point, p_upper, k, n_valid = perm_p_with_clopper_pearson_upper(
            0.5, null,
        )
        assert np.isnan(z) and np.isnan(p_point) and np.isnan(p_upper)
        assert n_valid == 3


# ===========================================================================
# 4. End-to-end recovery on synthetic coordinated structure
# ===========================================================================


class TestEndToEndRecovery:
    def test_recovery_via_tl_coordinated_splicing(self):
        """Plant a triangle of coordinated features and confirm the
        pipeline (Spearman → multinomial perm null → CP-bounded p)
        recovers them. This is a behavioural ceiling, not an oracle."""
        from anndata import AnnData
        import scipy.sparse as sp
        from sclr import LongData
        import sclr.tl as tl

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
            ld, on="transcript", representation="dominant_fraction",
            method="spearman_multinomial_perm",
            candidate_source="list",
            candidates=[
                "G_COORD_1", "G_COORD_2", "G_COORD_3",
                *[f"G_NOISE_{i}" for i in range(5)],
            ],
            n_perms=200, min_shared_cells=30,
            groupby="cluster",
            random_state=0,
            detect_modules=False,
        )
        # Storage block: ldata.mod["gene"].uns['coordinated_splicing']['tables'].
        # The pair-level table is ``scores`` (per scLR convention) with
        # the Clopper-Pearson upper bound at ``p_value_perm_upper``.
        res = ld.mod["gene"].uns["coordinated_splicing"]["tables"]["scores"]
        # All three planted G_COORD pairs must be among the smallest p_upper.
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
        # Rank by p_value_perm_upper ascending; check planted pairs are in top 3.
        top3 = (
            res.sort_values("p_value_perm_upper").head(3)["pair"].tolist()
        )
        recovered = sum(1 for p in top3 if p in planted)
        assert recovered == 3, (
            f"recovered {recovered}/3 planted coordinated pairs; "
            f"top3 = {top3}"
        )
