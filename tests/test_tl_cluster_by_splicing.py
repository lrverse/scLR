"""Tests for ``sclr.tl.cluster_by_splicing`` recovering planted programs."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from scipy.sparse.csgraph import connected_components
from sklearn import cluster as sk_cluster
from sklearn.metrics import adjusted_rand_score

import sclr
from sclr import LongData


class TestClusterBySplicing:
    def test_recovers_two_disconnected_programs(self, monkeypatch):
        # two splicing programs: events 0-9 high in A / low in B, events
        # 10-19 the reverse, 15 % of psi unmeasured
        rng = np.random.default_rng(0)
        n_cells = 80
        psi = rng.uniform(0.3, 0.7, size=(n_cells, 30)).astype(np.float32)
        psi[:40, :10] = np.clip(0.85 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[40:, :10] = np.clip(0.15 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[:40, 10:20] = np.clip(0.15 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[40:, 10:20] = np.clip(0.85 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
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
        sclr.pp.knn_impute_psi(ld, on="event", random_state=0)
        captured = {}
        real_cls = sk_cluster.SpectralClustering

        class InspectGraph(real_cls):
            def fit_predict(self, X, y=None):
                labels = super().fit_predict(X, y)
                captured["graph"] = self.affinity_matrix_
                return labels

        monkeypatch.setattr(sk_cluster, "SpectralClustering", InspectGraph)
        with pytest.warns(UserWarning, match="Graph is not fully connected"):
            sclr.tl.cluster_by_splicing(ld, on="event", cluster="spectral", k=2, random_state=0)
        n_components, component_labels = connected_components(captured["graph"], directed=False)
        assert n_components == 2
        np.testing.assert_array_equal(np.bincount(component_labels), [40, 40])
        assert adjusted_rand_score(true_prog, component_labels) == 1.0
        ari = adjusted_rand_score(
            true_prog, ld.mod["event"].obs["splicing_cluster"].astype(str).to_numpy(),
        )
        assert ari == 1.0

    def test_small_sample_uses_requested_neighbors(self):
        # Six cells are fewer than the default ten neighbors. Three neighbors
        # (including self) form two complete triplets with a known partition.
        from tests._fixtures.builders import make_ldata

        ld = make_ldata(6, {"G1": 1})
        psi = np.array([
            [0.1, 0.9, 0.1], [0.11, 0.89, 0.12], [0.09, 0.91, 0.08],
            [0.9, 0.1, 0.9], [0.89, 0.11, 0.88], [0.91, 0.09, 0.92],
        ], dtype=np.float32)
        event = AnnData(X=psi, obs=ld.obs.copy(), var=pd.DataFrame(index=["e0", "e1", "e2"]))
        event.layers["psi_imputed"] = psi.copy()
        ld.mod["event"] = event
        ld.update()
        with pytest.warns(UserWarning, match="Graph is not fully connected"):
            sclr.tl.cluster_by_splicing(
                ld, k=2, n_neighbors=3, n_pca=2, indicator_layer=None, random_state=0,
            )
        assert adjusted_rand_score([0, 0, 0, 1, 1, 1], event.obs["splicing_cluster"]) == 1.0

    def test_connected_graph_does_not_warn(self, monkeypatch):
        from tests._fixtures.builders import make_ldata

        ld = make_ldata(6, {"G1": 1})
        # Points on a line: three neighbors connect adjacent points all along
        # the chain. No warning is expected and two clusters must be returned.
        psi = np.column_stack([np.linspace(0, 1, 6), np.linspace(1, 0, 6)])
        event = AnnData(X=psi, obs=ld.obs.copy(), var=pd.DataFrame(index=["e0", "e1"]))
        event.layers["psi_imputed"] = psi.copy()
        ld.mod["event"] = event
        ld.update()
        captured = {}
        real_cls = sk_cluster.SpectralClustering

        class InspectGraph(real_cls):
            def fit_predict(self, X, y=None):
                labels = super().fit_predict(X, y)
                captured["graph"] = self.affinity_matrix_
                return labels

        monkeypatch.setattr(sk_cluster, "SpectralClustering", InspectGraph)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            sclr.tl.cluster_by_splicing(
                ld, k=2, n_neighbors=3, n_pca=2, indicator_layer=None, random_state=0,
            )
        assert connected_components(captured["graph"], directed=False, return_labels=False) == 1
        assert event.obs["splicing_cluster"].nunique() == 2
        assert event.obs["splicing_cluster"].notna().all()
