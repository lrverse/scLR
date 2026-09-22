"""Integration tests for high-value scLR analysis extensions.

Covers:
  - tl.coordinated_features(on='event' | 'junction') — Task 22
  - tl.switch(contrasts='pairwise' | 'one_vs_rest' | list) — Task 23
  - pp.knn_impute_psi — Task 24
  - tl.cluster_by_splicing (SCASL) — Task 25
  - tl.spatial_isoform_test — Task 27
  (tl.integrate_short_long was removed in favour of tl.wnn.)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr
from sclr import LongData
from tests._fixtures.synthetic_longdata import make_synthetic_longdata


warnings.filterwarnings("ignore", message=r"var_names are not unique")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_event_longdata(
    *, n_cells: int = 200, n_genes: int = 8, n_events: int = 30,
    n_tx: int = 24, seed: int = 0, inject_coordination: bool = True,
) -> LongData:
    """Compact LongData with gene + transcript + event modalities.

    When ``inject_coordination=True`` the first four events follow a
    shared latent so coordinated_features(on='event') has a target.
    """
    rng = np.random.default_rng(seed)
    cells = [f"cell_{i:04d}" for i in range(n_cells)]
    gene = AnnData(
        X=sp.csr_matrix(rng.poisson(2, size=(n_cells, n_genes)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(
            {"gene_name": [f"G{i}" for i in range(n_genes)]},
            index=[f"ENSG{i:08d}" for i in range(n_genes)],
        ),
    )
    tx = AnnData(
        X=sp.csr_matrix(rng.poisson(1, size=(n_cells, n_tx)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(
            {"gene_id": [gene.var_names[i % n_genes] for i in range(n_tx)]},
            index=[f"t{i}" for i in range(n_tx)],
        ),
    )
    psi = rng.uniform(0, 1, size=(n_cells, n_events)).astype(np.float32)
    if inject_coordination:
        latent = rng.normal(0, 1, n_cells)
        psi[:, 0] = np.clip(0.5 + 0.4 * latent + 0.05 * rng.normal(0, 1, n_cells), 0, 1)
        psi[:, 1] = np.clip(0.5 - 0.4 * latent + 0.05 * rng.normal(0, 1, n_cells), 0, 1)
        psi[:, 2] = np.clip(0.5 + 0.4 * latent + 0.05 * rng.normal(0, 1, n_cells), 0, 1)
        psi[:, 3] = np.clip(0.5 - 0.4 * latent + 0.05 * rng.normal(0, 1, n_cells), 0, 1)
    mask = rng.random(psi.shape) < 0.1
    psi[mask] = np.nan
    event = AnnData(
        X=psi,
        obs=pd.DataFrame(
            {"cluster": rng.choice(["A", "B"], n_cells)}, index=cells,
        ),
        var=pd.DataFrame(
            {"event_type": ["SE"] * n_events,
             "gene_id": [gene.var_names[i % n_genes] for i in range(n_events)]},
            index=[f"ev{i}" for i in range(n_events)],
        ),
    )
    return LongData({"gene": gene, "transcript": tx, "event": event})


# ---------------------------------------------------------------------------
# Task 22 — coordinated_splicing on event / junction
# ---------------------------------------------------------------------------


class TestCoordinatedSplicingEventMode:
    def test_event_mode_recovers_coordinated_pairs(self):
        ld = _build_event_longdata(n_cells=200, n_events=30, seed=0)
        sclr.tl.coordinated_features(
            ld, on="event", method="spearman",
            groupby="cluster",
            n_perms=200, min_shared_cells=20, random_state=0,
            detect_modules=False,
        )
        scores = ld.mod["event"].uns["coordinated_splicing"]["tables"]["scores"]
        top = scores.copy()
        top["abs_z"] = top["z_score"].abs()
        top = top.sort_values("abs_z", ascending=False).head(6)
        # The four injected pairs (0-1, 2-3, 0-2, 0-3, 1-2, 1-3) should
        # dominate the |z| ranking.
        coord = {("ev0", "ev1"), ("ev2", "ev3"), ("ev0", "ev2"),
                 ("ev0", "ev3"), ("ev1", "ev2"), ("ev1", "ev3")}
        seen = {tuple(sorted([a, b])) for a, b in zip(top["feature1"], top["feature2"])}
        coord_sorted = {tuple(sorted(p)) for p in coord}
        assert len(seen & coord_sorted) >= 3

    def test_event_payload_lives_on_event_modality(self):
        ld = _build_event_longdata(n_cells=120, n_events=12, seed=0)
        sclr.tl.coordinated_features(
            ld, on="event", method="pearson",
            n_perms=100, random_state=0,
            detect_modules=False,
        )
        p = ld.mod["event"].uns["coordinated_splicing"]
        assert p["source_modality"] == "event"
        assert p["feature_axis"] == "event"
        assert "scores" in p["tables"]


# ---------------------------------------------------------------------------
# Task 23 — switch multi-contrast
# ---------------------------------------------------------------------------


class TestSwitchMultiContrast:
    @pytest.fixture(scope="class")
    def ld_sw(self):
        ld = make_synthetic_longdata(n_cells=400, n_genes=20, seed=42)
        sclr.pp.normalize_proportion(ld, modality="transcript")
        return ld

    def test_pairwise_runs_every_pair(self, ld_sw):
        sclr.tl.switch(
            ld_sw, along="cell_type", method="jsd_chi2",
            contrasts="pairwise", key_added="sw_pw",
        )
        df = ld_sw.mod["gene"].uns["sw_pw"]["tables"]["results"]
        pair_counts = (
            df.reset_index().groupby(["group_a", "group_b"]).size()
        )
        # 4 cell types ⇒ 6 unordered pairs
        assert len(pair_counts) == 6

    def test_one_vs_rest_runs_K_minus_1(self, ld_sw):
        ref = ld_sw.mod["gene"].obs["cell_type"].unique()[0]
        sclr.tl.switch(
            ld_sw, along="cell_type", method="delta_pi_ttest",
            contrasts="one_vs_rest", ref_state=ref,
            min_delta_pi=0.0, key_added="sw_ovr",
        )
        df = ld_sw.mod["gene"].uns["sw_ovr"]["tables"]["results"]
        pair_counts = df.reset_index().groupby(["group_a", "group_b"]).size()
        # K-1 contrasts from a single reference
        assert len(pair_counts) == 3
        # Every contrast has group_a == ref
        for (a, _b) in pair_counts.index:
            assert a == ref

    def test_explicit_pair_list(self, ld_sw):
        states = list(ld_sw.mod["gene"].obs["cell_type"].unique())[:3]
        pairs = [(states[0], states[1]), (states[1], states[2])]
        sclr.tl.switch(
            ld_sw, along="cell_type", method="jsd_chi2",
            contrasts=pairs, key_added="sw_explicit",
        )
        df = ld_sw.mod["gene"].uns["sw_explicit"]["tables"]["results"]
        pair_counts = df.reset_index().groupby(["group_a", "group_b"]).size()
        assert len(pair_counts) == 2

    def test_invalid_pair_rejected(self, ld_sw):
        with pytest.raises(Exception):
            sclr.tl.switch(
                ld_sw, along="cell_type", method="jsd_chi2",
                contrasts=[("not_a_state", "another_bad")],
            )


# ---------------------------------------------------------------------------
# Task 24 — knn_impute_psi
# ---------------------------------------------------------------------------


class TestKnnImputePsi:
    def test_fills_nans(self):
        ld = _build_event_longdata(n_cells=120, n_events=20, seed=0)
        n_nan_before = int(np.isnan(ld.mod["event"].X).sum())
        assert n_nan_before > 0
        sclr.pp.knn_impute_psi(ld, on="event", n_neighbors=10, n_iter=3)
        imputed = ld.mod["event"].layers["psi_imputed"]
        assert np.isnan(imputed).sum() < n_nan_before
        assert ld.mod["event"].uns["psi_imputation"]["n_originally_nan"] == n_nan_before

    def test_writes_indicator_layer(self):
        """SCASL canonical layout: an originally-NaN indicator layer
        sits next to the imputed values so cluster_by_splicing can
        feed both to PCA. The previous draft wrote a similarity graph
        to obsp — that was a scLR extension SCASL doesn't make and
        we no longer carry forward."""
        ld = _build_event_longdata(n_cells=80, n_events=15, seed=0)
        sclr.pp.knn_impute_psi(ld, on="event", n_neighbors=5, n_iter=2)
        assert "psi_observed_mask" in ld.mod["event"].layers
        ind = np.asarray(ld.mod["event"].layers["psi_observed_mask"])
        assert ind.shape == ld.mod["event"].X.shape
        # Indicator is 1 where the original X was NaN, else 0
        orig_nan = np.isnan(np.asarray(ld.mod["event"].X))
        np.testing.assert_array_equal(ind.astype(bool), orig_nan)

    def test_no_dense_x_mutation(self):
        ld = _build_event_longdata(n_cells=80, n_events=15, seed=0)
        X_before = ld.mod["event"].X.copy()
        sclr.pp.knn_impute_psi(ld, on="event", n_neighbors=8, n_iter=2)
        # Original .X must remain untouched (NaN coverage preserved)
        np.testing.assert_array_equal(
            np.isnan(X_before), np.isnan(ld.mod["event"].X),
        )


# ---------------------------------------------------------------------------
# Task 25 — cluster_by_splicing
# ---------------------------------------------------------------------------


class TestClusterBySplicing:
    def test_recovers_two_programs(self):
        # Build a dataset with a clean 2-program structure on events
        rng = np.random.default_rng(0)
        n_cells = 80
        psi = rng.uniform(0.3, 0.7, size=(n_cells, 30)).astype(np.float32)
        psi[:40, :10] = np.clip(0.85 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[40:, :10] = np.clip(0.15 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[:40, 10:20] = np.clip(0.15 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[40:, 10:20] = np.clip(0.85 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        # 15% NaN
        mask = rng.random(psi.shape) < 0.15
        psi[mask] = np.nan
        true_prog = np.array(["A"] * 40 + ["B"] * 40)
        cells = [f"cell_{i:04d}" for i in range(n_cells)]
        gene = AnnData(
            X=sp.csr_matrix(rng.poisson(2, size=(n_cells, 4)).astype(np.float32)),
            obs=pd.DataFrame({"true_prog": true_prog}, index=cells),
            var=pd.DataFrame(
                {"gene_name": [f"G{i}" for i in range(4)]},
                index=[f"ENSG{i:08d}" for i in range(4)],
            ),
        )
        tx = AnnData(
            X=sp.csr_matrix(rng.poisson(1, size=(n_cells, 8)).astype(np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(
                {"gene_id": [gene.var_names[0]] * 8},
                index=[f"t{i}" for i in range(8)],
            ),
        )
        event = AnnData(
            X=psi, obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(
                {"event_type": ["SE"] * 30, "gene_id": [gene.var_names[0]] * 30},
                index=[f"ev{i}" for i in range(30)],
            ),
        )
        ld = LongData({"gene": gene, "transcript": tx, "event": event})
        # SCASL-faithful: spectral uses sklearn's internal KNN graph
        # (affinity='nearest_neighbors'); n_neighbors is not a user
        # parameter anymore — it lives inside SpectralClustering.
        sclr.tl.cluster_by_splicing(
            ld, on="event", cluster="spectral", k=2,
            random_state=0,
        )
        from sklearn.metrics import adjusted_rand_score
        ari = adjusted_rand_score(
            true_prog, ld.mod["event"].obs["splicing_cluster"].astype(str).to_numpy(),
        )
        assert ari > 0.5

    def test_auto_impute_when_layer_missing(self):
        ld = _build_event_longdata(n_cells=60, n_events=12, seed=0)
        assert "psi_imputed" not in ld.mod["event"].layers
        sclr.tl.cluster_by_splicing(
            ld, on="event", cluster="kmeans", k=2,
            n_pca=4, random_state=0,
        )
        assert "psi_imputed" in ld.mod["event"].layers
        assert "splicing_cluster" in ld.mod["event"].obs.columns


# ---------------------------------------------------------------------------
# Task 27 — spatial_isoform_test
# ---------------------------------------------------------------------------


class TestSpatialIsoformTest:
    def test_moran_flags_spatial_gene(self):
        # Build a Visium-like grid where Gene0 has a strict y-axis
        # dominant-tx pattern (top half: tx0; bottom: tx2). Moran's I
        # should crush that gene.
        rng = np.random.default_rng(0)
        n_cells = 200
        xs = np.tile(np.arange(20), 10)
        ys = np.repeat(np.arange(10), 20)
        coords = np.column_stack([xs, ys]).astype(np.float64)
        cells = [f"cell_{i:04d}" for i in range(n_cells)]
        tx_counts = rng.poisson(2, size=(n_cells, 30)).astype(np.int32)
        for i in range(n_cells):
            if ys[i] < 5:
                tx_counts[i, :3] = [12, 1, 1]
            else:
                tx_counts[i, :3] = [1, 1, 12]
        gene_var = pd.DataFrame(
            {"gene_name": [f"G{i}" for i in range(10)]},
            index=[f"ENSG{i:08d}" for i in range(10)],
        )
        tx_var = pd.DataFrame(
            {"gene_id": sum([[gene_var.index[i]] * 3 for i in range(10)], [])},
            index=[f"t{i}" for i in range(30)],
        )
        gene = AnnData(
            X=sp.csr_matrix(rng.poisson(2, size=(n_cells, 10)).astype(np.float32)),
            obs=pd.DataFrame(index=cells), var=gene_var,
        )
        gene.obsm["spatial"] = coords
        tx = AnnData(
            X=sp.csr_matrix(tx_counts.astype(np.float32)),
            obs=pd.DataFrame(index=cells), var=tx_var,
        )
        tx.obsm["spatial"] = coords
        ld = LongData({"gene": gene, "transcript": tx})
        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="moran",
            n_neighbors=6, n_permutations=150, random_state=0,
            fdr_threshold=0.1,
        )
        res = ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        # Gene0 should be top by Moran's I
        gene0 = res.loc["ENSG00000000"]
        assert gene0["statistic"] > 0.5
        assert gene0["p_value"] < 0.05

    @staticmethod
    def _sparse_pattern_ld(seed=0, frac_measured=0.15):
        """Grid where Gene0's dominant-tx pattern is measured in only a
        small fraction of cells (NaN elsewhere) — the single-cell
        long-read regime where the global KNN sub-graph is nearly
        edgeless."""
        rng = np.random.default_rng(seed)
        n_cells = 900
        xs = np.tile(np.arange(30), 30)
        ys = np.repeat(np.arange(30), 30)
        coords = np.column_stack([xs, ys]).astype(np.float64)
        cells = [f"cell_{i:04d}" for i in range(n_cells)]
        tx_counts = np.zeros((n_cells, 6), dtype=np.int32)
        measured = rng.random(n_cells) < frac_measured
        for i in np.where(measured)[0]:
            tx_counts[i, :3] = [12, 1, 1] if ys[i] < 15 else [1, 1, 12]
            tx_counts[i, 3:] = rng.poisson(3, size=3)  # Gene1: no pattern
        gene_var = pd.DataFrame({"gene_name": ["G0", "G1"]},
                                index=["ENSG00000000", "ENSG00000001"])
        tx_var = pd.DataFrame(
            {"gene_id": ["ENSG00000000"] * 3 + ["ENSG00000001"] * 3},
            index=[f"ENST{i:08d}" for i in range(6)],
        )
        gene = AnnData(X=sp.csr_matrix(np.column_stack(
            [tx_counts[:, :3].sum(1), tx_counts[:, 3:].sum(1)]).astype(np.float32)),
            obs=pd.DataFrame(index=cells), var=gene_var)
        tx = AnnData(X=sp.csr_matrix(tx_counts.astype(np.float32)),
                     obs=pd.DataFrame(index=cells), var=tx_var)
        tx.obsm["spatial"] = coords
        return LongData({"gene": gene, "transcript": tx}), int(measured.sum())

    def test_moran_valid_neighbors_recovers_sparse_pattern(self):
        ld, n_measured = self._sparse_pattern_ld()
        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="moran", neighbors="valid",
            n_neighbors=6, n_permutations=200, random_state=0,
            min_total_count=3,
        )
        res = ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        assert ld.mod["gene"].uns["spatial_isoform_test"]["params"]["neighbors"] == "valid"
        g0 = res.loc["ENSG00000000"]
        assert g0["n_valid"] == n_measured
        assert g0["statistic"] > 0.5 and g0["p_value"] < 0.05
        assert res.loc["ENSG00000001", "p_value"] > 0.05

    def test_moran_min_valid_cells_skips_feature(self):
        ld, n_measured = self._sparse_pattern_ld()
        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="moran", neighbors="valid",
            n_neighbors=6, n_permutations=50, random_state=0,
            min_valid_cells=n_measured + 1,
        )
        res = ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        assert res["p_value"].isna().all()
        assert not res["significant"].any()

    def test_moran_n_jobs_is_reproducible(self):
        ld, _ = self._sparse_pattern_ld()
        out = []
        for n_jobs in (1, 2):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="moran", neighbors="valid",
                n_neighbors=6, n_permutations=100, random_state=0, n_jobs=n_jobs,
            )
            out.append(ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
                       [["statistic", "p_value", "n_valid"]].copy())
        pd.testing.assert_frame_equal(out[0], out[1])

    def test_moran_alternative_greater(self):
        ld, _ = self._sparse_pattern_ld()
        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="moran", neighbors="valid",
            n_neighbors=6, n_permutations=200, random_state=0, alternative="greater",
        )
        res = ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        assert ld.mod["gene"].uns["spatial_isoform_test"]["params"]["alternative"] == "greater"
        assert res.loc["ENSG00000000", "p_value"] < 0.05
        # a feature with I <= 0 is p = 1 under the one-sided alternative
        neg = res[res["statistic"] <= 0]
        assert (neg["p_value"] == 1.0).all()
        with pytest.raises(ValueError, match="alternative"):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="moran", alternative="less",
                n_permutations=10,
            )

    def test_moran_rejects_bad_neighbors(self):
        ld, _ = self._sparse_pattern_ld()
        with pytest.raises(ValueError, match="neighbors"):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="moran", neighbors="all",
                n_permutations=10,
            )

    def test_hsic_path_requires_splisosm(self):
        ld = make_synthetic_longdata(
            n_cells=60, n_genes=8, seed=0, add_gene_sr=False,
        )
        ld.mod["gene"].obsm["spatial"] = np.random.RandomState(0).rand(ld.n_obs, 2)
        with pytest.raises(ImportError, match="splisosm"):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="hsic-ir",
                n_permutations=10, random_state=0,
            )

    def test_missing_spatial_coords_raises(self):
        ld = make_synthetic_longdata(n_cells=60, n_genes=8, seed=0)
        with pytest.raises(Exception, match="spatial_key"):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="moran",
                n_permutations=10, random_state=0,
            )
