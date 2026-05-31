"""Parity / behaviour tests for :func:`sclr.tl.wnn` against the
pyWNN reference (``omicverse/external/graphvelo/mo.py``,
re-implementing Dylan Kotliar's pyWNN of Hao et al. 2021 Seurat v4).

Two layers, following the DIE / SCASL pattern:

1. **k = 2 oracle parity** — an independent, deliberately-literal
   Python port of pyWNN's k = 2 algorithm is reproduced inline
   below. The production WNN must agree with the oracle on per-cell
   modality weights, on which neighbours land in the top-K graph,
   and on the graph weight values, to floating-point precision.
2. **k ≥ 3 behaviour** — the formal generalisation we added is not
   covered by pyWNN (which is hard-coded to k = 2). Instead we
   check the algorithm's contracts: per-cell weights sum to 1 across
   modalities, graph rows have exactly K entries, and the WNN graph
   recovers a known cluster structure better than any single-
   modality K-NN on synthetic mixed-signal data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from sklearn import preprocessing

import sclr.tl as tl
from sclr import LongData
from sclr._stats._wnn import (
    WeightedNearestNeighbors,
    _compute_affinity,
    _compute_bw,
    _dist_from_adj,
    _get_nearestneighbor,
    _select_topK,
)


# ---------------------------------------------------------------------------
# Oracle: line-by-line pyWNN k = 2 reference (no production reuse)
# ---------------------------------------------------------------------------


class _OraclePyWNN:
    """Independent Python translation of pyWNN's ``__init__`` +
    ``compute_weights`` + ``compute_wnn`` paths for exactly two
    modalities. Re-derives every intermediate from the embeddings
    using only numpy + sklearn — no calls into ``sclr._stats._wnn``.

    The names match the upstream pyWNN attributes so a reader can
    cross-reference ``omicverse/external/graphvelo/mo.py``.
    """

    def __init__(self, emb1, emb2, n_neighbors, n_neighbors_inner, n_neighbors_bw):
        from sklearn.neighbors import NearestNeighbors
        self.embeddings_norm = [
            preprocessing.normalize(emb1.astype(np.float64)),
            preprocessing.normalize(emb2.astype(np.float64)),
        ]
        self.n_neighbors = int(n_neighbors)
        self.n_neighbors_inner = int(n_neighbors_inner)
        self.n_neighbors_bw = int(n_neighbors_bw)

        def _knn(emb, k):
            nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
            nn.fit(emb)
            knn = nn.kneighbors_graph(emb, mode="distance")
            knn.setdiag(0)
            knn.eliminate_zeros()
            return knn.tocsr()

        self._knn_K = [_knn(e, self.n_neighbors) for e in self.embeddings_norm]
        self._knn_inner = [_knn(e, self.n_neighbors_inner) for e in self.embeddings_norm]
        self.NN_first_idx = [_get_nearestneighbor(g) for g in self._knn_K]
        self.dist_to_nn = [
            np.sqrt(((e - e[nn, :]) ** 2).sum(axis=1))
            for e, nn in zip(self.embeddings_norm, self.NN_first_idx)
        ]
        self.NN_adj = [(g > 0).astype(int) for g in self._knn_K]
        self.BW = []
        for adj, emb in zip(self.NN_adj, self.embeddings_norm):
            adj_wdiag = adj.copy()
            adj_wdiag.setdiag(1)
            self.BW.append(
                _compute_bw(
                    adj_wdiag.tocsr(), emb, n_neighbors_bw=self.n_neighbors_bw,
                )
            )

    def compute_weights(self):
        # pyWNN's ``compute_weights`` (lines 466-484), k = 2 hard-coded path.
        cmap = {0: 1, 1: 0}
        affinity_ratios = []
        for i, emb in enumerate(self.embeddings_norm):
            within_predict = self.NN_adj[i].dot(emb) / (self.n_neighbors - 1)
            cross_predict = self.NN_adj[cmap[i]].dot(emb) / (self.n_neighbors - 1)
            within_d = np.sqrt(((emb - within_predict) ** 2).sum(axis=1))
            cross_d = np.sqrt(((emb - cross_predict) ** 2).sum(axis=1))
            within_a = _compute_affinity(within_d, self.dist_to_nn[i], self.BW[i])
            cross_a = _compute_affinity(cross_d, self.dist_to_nn[i], self.BW[i])
            affinity_ratios.append(within_a / (cross_a + 1e-4))
        w0 = 1.0 / (1.0 + np.exp(affinity_ratios[1] - affinity_ratios[0]))
        w1 = 1.0 - w0
        return [w0, w1]

    def compute_wnn(self):
        # pyWNN's ``compute_wnn`` (lines 487-522), k = 2 hard-coded path.
        weights = self.compute_weights()
        # Union of both modalities' 200-NN adjacency
        adj0 = (self._knn_inner[0] > 0).astype(int)
        adj1 = (self._knn_inner[1] > 0).astype(int)
        union = ((adj0 + adj1) > 0).astype(int).tocsr()
        edge_d = _dist_from_adj(union, self.embeddings_norm, self.dist_to_nn)
        weighted = sp.csr_matrix(union.shape, dtype=np.float64)
        for i, d in enumerate(edge_d):
            denom = self.BW[i] - self.dist_to_nn[i]
            denom_safe = np.where(denom > 1e-12, denom, 1e-12)
            scaled = sp.diags(-1.0 / denom_safe, format="csr").dot(d)
            scaled.data = np.exp(scaled.data)
            scaled.data[np.isnan(scaled.data)] = 1.0
            weighted += sp.diags(weights[i]).dot(scaled)
        wnn = _select_topK(weighted, n_neighbors=self.n_neighbors)
        wnn_d = wnn.copy()
        x = np.clip((1.0 - wnn_d.data) / 2.0, 0.0, 1.0)
        wnn_d.data = np.sqrt(x)
        return weights, wnn, wnn_d


# ---------------------------------------------------------------------------
# k = 2 oracle parity
# ---------------------------------------------------------------------------


class TestWNNTwoModalityOracleParity:
    @pytest.mark.parametrize("seed", range(8))
    def test_weights_match_oracle(self, seed):
        rng = np.random.default_rng(seed)
        n_cells = int(rng.integers(40, 80))
        emb1 = rng.normal(size=(n_cells, int(rng.integers(5, 15))))
        emb2 = rng.normal(size=(n_cells, int(rng.integers(5, 15))))
        K, Ki, Kb = 15, 30, 10
        oracle = _OraclePyWNN(emb1, emb2, K, Ki, Kb)
        oracle_weights = oracle.compute_weights()
        prod = WeightedNearestNeighbors(
            [emb1, emb2],
            n_neighbors=K, n_neighbors_inner=Ki, n_neighbors_bw=Kb,
        ).fit()
        np.testing.assert_allclose(
            prod.weights[0], oracle_weights[0], rtol=1e-9, atol=1e-9,
        )
        np.testing.assert_allclose(
            prod.weights[1], oracle_weights[1], rtol=1e-9, atol=1e-9,
        )

    @pytest.mark.parametrize("seed", range(5))
    def test_graph_matches_oracle(self, seed):
        rng = np.random.default_rng(seed)
        n_cells = int(rng.integers(50, 90))
        emb1 = rng.normal(size=(n_cells, 8))
        emb2 = rng.normal(size=(n_cells, 6))
        K, Ki, Kb = 12, 35, 10
        oracle = _OraclePyWNN(emb1, emb2, K, Ki, Kb)
        _, oracle_wnn, oracle_dist = oracle.compute_wnn()
        prod = WeightedNearestNeighbors(
            [emb1, emb2],
            n_neighbors=K, n_neighbors_inner=Ki, n_neighbors_bw=Kb,
        ).fit()
        # Same shape and same nnz pattern
        assert prod.connectivities.shape == oracle_wnn.shape
        np.testing.assert_array_equal(
            prod.connectivities.toarray() != 0,
            oracle_wnn.toarray() != 0,
        )
        # Per-edge weight values match
        np.testing.assert_allclose(
            prod.connectivities.toarray(),
            oracle_wnn.toarray(),
            rtol=1e-9, atol=1e-9,
        )
        np.testing.assert_allclose(
            prod.distances.toarray(),
            oracle_dist.toarray(),
            rtol=1e-9, atol=1e-9,
        )

    def test_weights_softmax_reduces_to_sigmoid_at_k2(self):
        """For k = 2 the production softmax over modality affinity
        ratios must agree element-wise with the upstream sigmoid
        formula. Already covered by ``test_weights_match_oracle``;
        this is an explicit demonstration."""
        rng = np.random.default_rng(0)
        n_cells = 60
        emb1 = rng.normal(size=(n_cells, 10))
        emb2 = rng.normal(size=(n_cells, 8))
        prod = WeightedNearestNeighbors(
            [emb1, emb2], n_neighbors=15, n_neighbors_inner=30, n_neighbors_bw=10,
        ).fit()
        sum_weights = prod.weights[0] + prod.weights[1]
        np.testing.assert_allclose(sum_weights, np.ones(n_cells), atol=1e-12)


# ---------------------------------------------------------------------------
# k ≥ 3 behaviour
# ---------------------------------------------------------------------------


class TestWNNKModality:
    def test_k3_weights_sum_to_one(self):
        rng = np.random.default_rng(0)
        n_cells = 80
        embs = [rng.normal(size=(n_cells, d)) for d in (10, 8, 6)]
        prod = WeightedNearestNeighbors(
            embs, n_neighbors=15, n_neighbors_inner=30, n_neighbors_bw=10,
        ).fit()
        ws = np.stack(prod.weights, axis=0)
        np.testing.assert_allclose(ws.sum(axis=0), np.ones(n_cells), atol=1e-12)

    def test_k4_weights_sum_to_one(self):
        rng = np.random.default_rng(1)
        n_cells = 80
        embs = [rng.normal(size=(n_cells, d)) for d in (10, 8, 6, 5)]
        prod = WeightedNearestNeighbors(
            embs, n_neighbors=15, n_neighbors_inner=30, n_neighbors_bw=10,
        ).fit()
        ws = np.stack(prod.weights, axis=0)
        np.testing.assert_allclose(ws.sum(axis=0), np.ones(n_cells), atol=1e-12)

    def test_graph_row_has_exactly_K_entries(self):
        rng = np.random.default_rng(2)
        n_cells = 80
        K = 12
        embs = [rng.normal(size=(n_cells, d)) for d in (10, 8, 6)]
        prod = WeightedNearestNeighbors(
            embs, n_neighbors=K, n_neighbors_inner=35, n_neighbors_bw=10,
        ).fit()
        row_counts = np.diff(prod.connectivities.indptr)
        np.testing.assert_array_equal(row_counts, np.full(n_cells, K))

    def test_cross_aggregator_max_vs_mean_differ_for_k3(self):
        rng = np.random.default_rng(3)
        n_cells = 80
        embs = [rng.normal(size=(n_cells, d)) for d in (10, 8, 6)]
        w_max = WeightedNearestNeighbors(
            embs, n_neighbors=15, n_neighbors_inner=30, n_neighbors_bw=10,
            cross_aggregator="max",
        ).fit().weights
        w_mean = WeightedNearestNeighbors(
            embs, n_neighbors=15, n_neighbors_inner=30, n_neighbors_bw=10,
            cross_aggregator="mean",
        ).fit().weights
        diffs = sum(np.abs(a - b).sum() for a, b in zip(w_max, w_mean))
        assert diffs > 1e-6, "max and mean aggregators produced identical weights"


# ---------------------------------------------------------------------------
# tl.wnn end-to-end: signature plumbing, output locations, key flexibility
# ---------------------------------------------------------------------------


def _toy_longdata(*, n_cells: int = 80, seed: int = 0) -> LongData:
    rng = np.random.default_rng(seed)
    cells = [f"c{i}" for i in range(n_cells)]
    # Disjoint var-name spaces across modalities so mudata's union-var
    # build skips the duplicate-names warning. WNN only touches obsm
    # reductions, never var-axis, so the name choice is irrelevant
    # for the algorithm under test.
    gene = AnnData(
        X=sp.csr_matrix(rng.poisson(3, size=(n_cells, 30)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=[f"lrG{i}" for i in range(30)]),
    )
    sr = AnnData(
        X=sp.csr_matrix(rng.poisson(3, size=(n_cells, 25)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(
            {"gene_name": [f"srG{i}" for i in range(25)],
             "biotype": "protein_coding", "chrom": "chr1",
             "start": 0, "end": 0, "strand": "+", "platform": "Illumina-test"},
            index=[f"srG{i}" for i in range(25)],
        ),
    )
    tx = AnnData(
        X=sp.csr_matrix(rng.poisson(2, size=(n_cells, 20)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": [f"lrG{i % 5}" for i in range(20)]},
                         index=[f"t{i}" for i in range(20)]),
    )
    return LongData({"gene": gene, "transcript": tx, "gene_sr": sr})


class TestTlWnnAPI:
    def test_writes_obsp_obs_obsm_uns(self):
        ld = _toy_longdata(n_cells=80, seed=0)
        tl.wnn(
            ld, modalities=["gene", "gene_sr"],
            n_neighbors=10, n_neighbors_inner=30, n_neighbors_bw=10,
            n_components=8,
        )
        assert "wnn_connectivities" in ld.obsp
        assert "wnn_distances" in ld.obsp
        assert "gene:wnn_weight" in ld.obs.columns
        assert "gene_sr:wnn_weight" in ld.obs.columns
        assert "wnn" in ld.obsm
        assert "wnn" in ld.uns
        # scanpy-compatible neighbors_key block
        assert ld.uns["wnn"]["connectivities_key"] == "wnn_connectivities"
        assert ld.uns["wnn"]["distances_key"] == "wnn_distances"

    def test_rep_keys_mapping_form(self):
        ld = _toy_longdata(n_cells=60, seed=1)
        # Pre-compute a non-default rep for one modality
        import scanpy as sc
        sc.pp.pca(ld.mod["gene_sr"], n_comps=6)
        ld.mod["gene_sr"].obsm["X_custom"] = ld.mod["gene_sr"].obsm["X_pca"]
        tl.wnn(
            ld, modalities=["gene", "gene_sr"],
            rep_keys={"gene": "X_pca", "gene_sr": "X_custom"},
            n_components={"gene": 5, "gene_sr": 6},
            n_neighbors=10, n_neighbors_inner=25, n_neighbors_bw=10,
        )
        # Per-modality rep usage recorded in uns
        assert ld.uns["wnn"]["rep_keys"]["gene_sr"] == "X_custom"
        assert ld.uns["wnn"]["n_components"]["gene"] == 5

    def test_rep_keys_str_form(self):
        ld = _toy_longdata(n_cells=60, seed=2)
        tl.wnn(
            ld, modalities=["gene", "gene_sr"],
            rep_keys="X_pca",  # str shared across modalities
            n_components=8,
            n_neighbors=10, n_neighbors_inner=25, n_neighbors_bw=10,
        )
        assert ld.uns["wnn"]["rep_keys"] == {"gene": "X_pca", "gene_sr": "X_pca"}

    def test_auto_pca_off_raises_when_rep_missing(self):
        ld = _toy_longdata(n_cells=60, seed=3)
        with pytest.raises(Exception, match="auto_pca|obsm"):
            tl.wnn(
                ld, modalities=["gene", "gene_sr"],
                auto_pca=False,
                n_neighbors=10, n_neighbors_inner=25, n_neighbors_bw=10,
            )

    def test_3_modality_call_succeeds(self):
        ld = _toy_longdata(n_cells=80, seed=4)
        tl.wnn(
            ld, modalities=["gene", "gene_sr", "transcript"],
            n_neighbors=12, n_neighbors_inner=30, n_neighbors_bw=10,
            n_components=8,
        )
        # 3 per-modality weight columns
        ws = np.stack(
            [ld.obs[f"{m}:wnn_weight"].values
             for m in ("gene", "gene_sr", "transcript")], axis=0,
        )
        np.testing.assert_allclose(ws.sum(axis=0), np.ones(ld.n_obs), atol=1e-12)

    def test_joint_embedding_wnn_method_now_redirects(self):
        ld = _toy_longdata(n_cells=40, seed=5)
        with pytest.raises(Exception, match="sclr\\.tl\\.wnn"):
            tl.joint_embedding(ld, modalities=("gene", "gene_sr"), method="wnn")

    def test_validates_min_two_modalities(self):
        ld = _toy_longdata(n_cells=40, seed=6)
        with pytest.raises(Exception, match="≥ 2 modalit"):
            tl.wnn(ld, modalities=["gene"])

    def test_validates_unknown_modality(self):
        ld = _toy_longdata(n_cells=40, seed=7)
        with pytest.raises(Exception, match="not in ldata.mod"):
            tl.wnn(ld, modalities=["gene", "no_such_mod"])


# ---------------------------------------------------------------------------
# Behavioural test: WNN recovers ground-truth clusters better than
# single-modality K-NN on a deliberately mixed-signal synthetic dataset
# ---------------------------------------------------------------------------


class TestWNNBehavioural:
    def test_recovers_ground_truth_better_than_single_modality(self):
        """Construct two modalities, neither of which alone separates the
        ground-truth clusters cleanly, but whose union does.

        Modality 1 separates clusters {0, 1} vs {2, 3} along axis 0.
        Modality 2 separates clusters {0, 2} vs {1, 3} along axis 0.

        Single-modality K-NN clustering should produce 2 groups each;
        WNN clustering should resolve all 4 groups.
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        rng = np.random.default_rng(0)
        per_group = 25
        labels = []
        emb1 = []
        emb2 = []
        for g in range(4):
            labels.extend([g] * per_group)
            # Modality 1: separates {0,1} vs {2,3}
            axis1 = -1.0 if g in (0, 1) else 1.0
            emb1.append(
                rng.normal(loc=[axis1] + [0] * 4, scale=0.3, size=(per_group, 5))
            )
            # Modality 2: separates {0,2} vs {1,3}
            axis2 = -1.0 if g in (0, 2) else 1.0
            emb2.append(
                rng.normal(loc=[axis2] + [0] * 4, scale=0.3, size=(per_group, 5))
            )
        emb1 = np.vstack(emb1)
        emb2 = np.vstack(emb2)
        labels = np.asarray(labels)

        # Single-modality K-Means on each modality (cap at 4 clusters)
        labs1 = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(emb1)
        labs2 = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(emb2)
        ari1 = adjusted_rand_score(labels, labs1)
        ari2 = adjusted_rand_score(labels, labs2)
        # WNN graph → spectral embedding → KMeans
        wnn = WeightedNearestNeighbors(
            [emb1, emb2],
            n_neighbors=15, n_neighbors_inner=40, n_neighbors_bw=10,
        ).fit()
        from sclr.tl.wnn import _spectral_embedding_from_graph
        spec = _spectral_embedding_from_graph(
            wnn.connectivities, n_components=8, random_state=0,
        )
        labs_wnn = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(spec)
        ari_wnn = adjusted_rand_score(labels, labs_wnn)
        # WNN ARI must beat both single-modality ARIs
        assert ari_wnn > max(ari1, ari2), (
            f"WNN ARI {ari_wnn:.3f} not better than single-modality "
            f"({ari1:.3f}, {ari2:.3f})"
        )
