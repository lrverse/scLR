"""Parity tests for :func:`sclr.tl.wnn` against a line-by-line port of pyWNN.

pyWNN is Dylan Kotliar's ``github.com/dylkot/pyWNN`` (Hao et al. 2021).

The oracle below reproduces pyWNN's k = 2 ``__init__`` + ``compute_weights``
+ ``compute_wnn`` with its own loop-based helpers; it imports nothing from
``sclr._stats``. Production must agree on the per-cell modality weights, on
the top-K edge set and on the edge values to floating-point precision. The
k >= 3 generalisation has no upstream reference, so it is checked on its
contracts (weights sum to 1, K entries per row, recovers planted clusters).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from sklearn import preprocessing
from sklearn.neighbors import NearestNeighbors

from sclr import LongData, tl
from sclr._stats._wnn import WeightedNearestNeighbors

# ---------------------------------------------------------------------------
# Oracle: pyWNN helpers (mo.py) transcribed with their loops
# ---------------------------------------------------------------------------


def _oracle_get_nearestneighbor(knn, neighbor=1):
    indices, indptr, data = knn.indices, knn.indptr, knn.data
    nn_idx = []
    for i in range(knn.shape[0]):
        cols = indices[indptr[i]:indptr[i + 1]]
        rowvals = data[indptr[i]:indptr[i + 1]]
        idx = np.argsort(rowvals)
        nn_idx.append(cols[idx[neighbor - 1]])
    return np.array(nn_idx)


def _oracle_compute_bw(knn_adj, embedding, n_neighbors):
    intersect = knn_adj.dot(knn_adj.T)
    indices, indptr, data = intersect.indices, intersect.indptr, intersect.data
    data = data / ((n_neighbors * 2) - data)
    bandwidth = []
    for i in range(intersect.shape[0]):
        cols = indices[indptr[i]:indptr[i + 1]]
        rowvals = data[indptr[i]:indptr[i + 1]]
        idx = np.argsort(rowvals)
        valssort = rowvals[idx]
        numinset = len(cols)
        assert numinset > n_neighbors
        curval = valssort[n_neighbors]
        num = n_neighbors
        while num < numinset and valssort[num] == curval:
            num += 1
        minjacinset = cols[idx][:num]
        euc_dist = ((embedding[minjacinset, :] - embedding[i, :]) ** 2).sum(axis=1) ** 0.5
        euc_dist_sorted = np.sort(euc_dist)[::-1]
        bandwidth.append(np.mean(euc_dist_sorted[:n_neighbors]))
    return np.array(bandwidth)


def _oracle_compute_affinity(dist_to_predict, dist_to_nn, bw):
    affinity = dist_to_predict - dist_to_nn
    affinity = np.where(affinity < 0, 0.0, affinity)
    affinity = -affinity
    denom = bw - dist_to_nn
    denom_safe = np.where(denom > 1e-12, denom, 1e-12)
    return np.exp(affinity / denom_safe)


def _oracle_dist_from_adj(adjacency, embeddings, dist_to_nn_per_modality):
    coo = adjacency.tocoo()
    rows, cols = coo.row, coo.col
    out = []
    for emb, dist_to_nn in zip(embeddings, dist_to_nn_per_modality, strict=False):
        a = np.sqrt(((emb[rows] - emb[cols]) ** 2).sum(axis=1)) - dist_to_nn[rows]
        a = np.where(a == 0.0, np.nan, a)
        out.append(sp.csr_matrix((a, (rows, cols)), shape=adjacency.shape))
    return out


def _oracle_select_topK(dist, n_neighbors):
    indices, indptr, data = dist.indices, dist.indptr, dist.data
    nrows = dist.shape[0]
    final_data, final_col_ind = [], []
    for i in range(nrows):
        cols = indices[indptr[i]:indptr[i + 1]]
        rowvals = data[indptr[i]:indptr[i + 1]]
        idx = np.argsort(rowvals)
        final_data.append(rowvals[idx[(-1 * n_neighbors):]])
        final_col_ind.append(cols[idx[(-1 * n_neighbors):]])
    final_data = np.concatenate(final_data)
    final_col_ind = np.concatenate(final_col_ind)
    final_row_ind = np.tile(np.arange(nrows), (n_neighbors, 1)).reshape(-1, order="F")
    return sp.csr_matrix(
        (final_data, (final_row_ind, final_col_ind)), shape=(nrows, dist.shape[1]),
    )


class _OraclePyWNN:
    def __init__(self, emb1, emb2, n_neighbors, n_neighbors_inner, n_neighbors_bw):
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
        self.NN_first_idx = [_oracle_get_nearestneighbor(g) for g in self._knn_K]
        self.dist_to_nn = [
            np.sqrt(((e - e[nn, :]) ** 2).sum(axis=1))
            for e, nn in zip(self.embeddings_norm, self.NN_first_idx, strict=False)
        ]
        self.NN_adj = [(g > 0).astype(int) for g in self._knn_K]
        self.BW = []
        for adj, emb in zip(self.NN_adj, self.embeddings_norm, strict=False):
            adj_wdiag = adj.copy()
            adj_wdiag.setdiag(1)
            self.BW.append(_oracle_compute_bw(adj_wdiag.tocsr(), emb, self.n_neighbors_bw))

    def compute_weights(self):
        cmap = {0: 1, 1: 0}
        affinity_ratios = []
        for i, emb in enumerate(self.embeddings_norm):
            within_predict = self.NN_adj[i].dot(emb) / (self.n_neighbors - 1)
            cross_predict = self.NN_adj[cmap[i]].dot(emb) / (self.n_neighbors - 1)
            within_d = np.sqrt(((emb - within_predict) ** 2).sum(axis=1))
            cross_d = np.sqrt(((emb - cross_predict) ** 2).sum(axis=1))
            within_a = _oracle_compute_affinity(within_d, self.dist_to_nn[i], self.BW[i])
            cross_a = _oracle_compute_affinity(cross_d, self.dist_to_nn[i], self.BW[i])
            affinity_ratios.append(within_a / (cross_a + 1e-4))
        w0 = 1.0 / (1.0 + np.exp(affinity_ratios[1] - affinity_ratios[0]))
        return [w0, 1.0 - w0]

    def compute_wnn(self):
        weights = self.compute_weights()
        adj0 = (self._knn_inner[0] > 0).astype(int)
        adj1 = (self._knn_inner[1] > 0).astype(int)
        union = ((adj0 + adj1) > 0).astype(int).tocsr()
        edge_d = _oracle_dist_from_adj(union, self.embeddings_norm, self.dist_to_nn)
        weighted = sp.csr_matrix(union.shape, dtype=np.float64)
        for i, d in enumerate(edge_d):
            denom = self.BW[i] - self.dist_to_nn[i]
            denom_safe = np.where(denom > 1e-12, denom, 1e-12)
            scaled = sp.diags(-1.0 / denom_safe, format="csr").dot(d)
            scaled.data = np.exp(scaled.data)
            scaled.data[np.isnan(scaled.data)] = 1.0
            weighted += sp.diags(weights[i]).dot(scaled)
        wnn = _oracle_select_topK(weighted, n_neighbors=self.n_neighbors)
        wnn_d = wnn.copy()
        wnn_d.data = np.sqrt(np.clip((1.0 - wnn_d.data) / 2.0, 0.0, 1.0))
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
        oracle_weights = _OraclePyWNN(emb1, emb2, K, Ki, Kb).compute_weights()
        prod = WeightedNearestNeighbors(
            [emb1, emb2], n_neighbors=K, n_neighbors_inner=Ki, n_neighbors_bw=Kb,
        ).fit()
        for i in range(2):
            np.testing.assert_allclose(prod.weights[i], oracle_weights[i], rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize("seed", range(5))
    def test_graph_matches_oracle(self, seed):
        rng = np.random.default_rng(seed)
        n_cells = int(rng.integers(50, 90))
        emb1 = rng.normal(size=(n_cells, 8))
        emb2 = rng.normal(size=(n_cells, 6))
        K, Ki, Kb = 12, 35, 10
        _, oracle_wnn, oracle_dist = _OraclePyWNN(emb1, emb2, K, Ki, Kb).compute_wnn()
        prod = WeightedNearestNeighbors(
            [emb1, emb2], n_neighbors=K, n_neighbors_inner=Ki, n_neighbors_bw=Kb,
        ).fit()
        np.testing.assert_array_equal(
            prod.connectivities.toarray() != 0, oracle_wnn.toarray() != 0,
        )
        np.testing.assert_allclose(
            prod.connectivities.toarray(), oracle_wnn.toarray(), rtol=1e-9, atol=1e-9,
        )
        np.testing.assert_allclose(
            prod.distances.toarray(), oracle_dist.toarray(), rtol=1e-9, atol=1e-9,
        )


# ---------------------------------------------------------------------------
# k >= 3 contracts
# ---------------------------------------------------------------------------


class TestWNNKModality:
    @pytest.mark.parametrize("dims", [(10, 8, 6), (10, 8, 6, 5)])
    def test_weights_sum_to_one(self, dims):
        rng = np.random.default_rng(len(dims))
        n_cells = 80
        embs = [rng.normal(size=(n_cells, d)) for d in dims]
        prod = WeightedNearestNeighbors(
            embs, n_neighbors=15, n_neighbors_inner=30, n_neighbors_bw=10,
        ).fit()
        np.testing.assert_allclose(np.stack(prod.weights).sum(axis=0), np.ones(n_cells), atol=1e-12)

    def test_graph_row_has_exactly_K_entries(self):
        rng = np.random.default_rng(2)
        n_cells, K = 80, 12
        embs = [rng.normal(size=(n_cells, d)) for d in (10, 8, 6)]
        prod = WeightedNearestNeighbors(
            embs, n_neighbors=K, n_neighbors_inner=35, n_neighbors_bw=10,
        ).fit()
        np.testing.assert_array_equal(np.diff(prod.connectivities.indptr), np.full(n_cells, K))

    def test_invalid_neighbour_counts_raise(self):
        rng = np.random.default_rng(0)
        embs = [rng.normal(size=(40, 5)) for _ in range(2)]
        with pytest.raises(ValueError, match="n_neighbors"):
            WeightedNearestNeighbors(embs, n_neighbors=20, n_neighbors_inner=10)


# ---------------------------------------------------------------------------
# tl.wnn on a LongData
# ---------------------------------------------------------------------------


def _toy_longdata(*, n_cells: int = 80, seed: int = 0) -> LongData:
    rng = np.random.default_rng(seed)
    cells = [f"c{i}" for i in range(n_cells)]
    gene = AnnData(
        X=sp.csr_matrix(rng.poisson(3, size=(n_cells, 30)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=[f"lrG{i}" for i in range(30)]),
    )
    sr = AnnData(
        X=sp.csr_matrix(rng.poisson(3, size=(n_cells, 25)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=[f"srG{i}" for i in range(25)]),
    )
    tx = AnnData(
        X=sp.csr_matrix(rng.poisson(2, size=(n_cells, 20)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": [f"lrG{i % 5}" for i in range(20)]},
                         index=[f"t{i}" for i in range(20)]),
    )
    return LongData({"gene": gene, "transcript": tx, "gene_sr": sr})


def _with_pca(ld: LongData, *, n_comps: int = 10) -> LongData:
    import scanpy as sc

    for ad in ld.mod.values():
        sc.pp.pca(ad, n_comps=min(n_comps, ad.n_vars - 1, ad.n_obs - 1), random_state=0)
    return ld


class TestTlWnnAPI:
    def test_writes_obsp_obs_obsm_uns(self):
        ld = _with_pca(_toy_longdata(n_cells=80, seed=0))
        tl.wnn(
            ld, modalities=["gene", "gene_sr"],
            n_neighbors=10, n_neighbors_inner=30, n_neighbors_bw=10, n_components=8,
        )
        assert "wnn_connectivities" in ld.obsp
        assert "wnn_distances" in ld.obsp
        assert "gene:wnn_weight" in ld.obs.columns
        assert "gene_sr:wnn_weight" in ld.obs.columns
        assert ld.obsm["wnn"].shape == (80, 8)
        assert ld.uns["wnn"]["connectivities_key"] == "wnn_connectivities"
        assert ld.uns["wnn"]["distances_key"] == "wnn_distances"

    def test_rep_keys_mapping_form(self):
        ld = _toy_longdata(n_cells=60, seed=1)
        import scanpy as sc
        sc.pp.pca(ld.mod["gene"], n_comps=6)
        sc.pp.pca(ld.mod["gene_sr"], n_comps=6)
        ld.mod["gene_sr"].obsm["X_custom"] = ld.mod["gene_sr"].obsm["X_pca"]
        tl.wnn(
            ld, modalities=["gene", "gene_sr"],
            rep_keys={"gene": "X_pca", "gene_sr": "X_custom"}, n_components=5,
            n_neighbors=10, n_neighbors_inner=25, n_neighbors_bw=10,
        )
        assert ld.uns["wnn"]["params"]["use_rep"]["gene_sr"] == "X_custom"
        assert "X_pca" in ld.mod["gene"].obsm

    def test_missing_custom_rep_raises(self):
        ld = _toy_longdata(n_cells=60, seed=3)
        with pytest.raises(ValueError, match="X_custom"):
            tl.wnn(
                ld, modalities=["gene", "gene_sr"], rep_keys="X_custom",
                n_neighbors=10, n_neighbors_inner=25, n_neighbors_bw=10,
            )

    def test_missing_default_pca_raises_without_mutating(self):
        ld = _toy_longdata(n_cells=60, seed=3)
        with pytest.raises(ValueError, match="X_pca"):
            tl.wnn(
                ld, modalities=["gene", "gene_sr"],
                n_neighbors=10, n_neighbors_inner=25, n_neighbors_bw=10,
            )
        assert "X_pca" not in ld.mod["gene"].obsm
        assert "X_pca" not in ld.mod["gene_sr"].obsm

    def test_3_modality_call_succeeds(self):
        ld = _with_pca(_toy_longdata(n_cells=80, seed=4))
        tl.wnn(
            ld, modalities=["gene", "gene_sr", "transcript"],
            n_neighbors=12, n_neighbors_inner=30, n_neighbors_bw=10, n_components=8,
        )
        ws = np.stack(
            [ld.obs[f"{m}:wnn_weight"].values for m in ("gene", "gene_sr", "transcript")],
        )
        np.testing.assert_allclose(ws.sum(axis=0), np.ones(ld.n_obs), atol=1e-6)

    def test_validates_min_two_modalities(self):
        ld = _toy_longdata(n_cells=40, seed=6)
        with pytest.raises(ValueError, match="two modalities"):
            tl.wnn(ld, modalities=["gene"])

    def test_unknown_modality_raises(self):
        ld = _toy_longdata(n_cells=40, seed=7)
        with pytest.raises((KeyError, ValueError)):
            tl.wnn(ld, modalities=["gene", "no_such_mod"])


# ---------------------------------------------------------------------------
# Behaviour: WNN resolves clusters that neither modality separates alone
# ---------------------------------------------------------------------------


class TestWNNBehavioural:
    def test_recovers_ground_truth_better_than_single_modality(self):
        """Only the combination of two half-separating modalities resolves all four clusters.

        Modality 1 separates {0, 1} from {2, 3}; modality 2 separates
        {0, 2} from {1, 3}.
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score

        from sclr.tl.wnn import _spectral_embedding

        rng = np.random.default_rng(0)
        per_group = 25
        labels, emb1, emb2 = [], [], []
        for g in range(4):
            labels.extend([g] * per_group)
            axis1 = -1.0 if g in (0, 1) else 1.0
            emb1.append(rng.normal(loc=[axis1] + [0] * 4, scale=0.3, size=(per_group, 5)))
            axis2 = -1.0 if g in (0, 2) else 1.0
            emb2.append(rng.normal(loc=[axis2] + [0] * 4, scale=0.3, size=(per_group, 5)))
        emb1, emb2, labels = np.vstack(emb1), np.vstack(emb2), np.asarray(labels)

        ari1 = adjusted_rand_score(labels, KMeans(4, n_init=10, random_state=0).fit_predict(emb1))
        ari2 = adjusted_rand_score(labels, KMeans(4, n_init=10, random_state=0).fit_predict(emb2))
        wnn = WeightedNearestNeighbors(
            [emb1, emb2], n_neighbors=15, n_neighbors_inner=40, n_neighbors_bw=10,
        ).fit()
        spec = _spectral_embedding(wnn.connectivities, n_components=8, random_state=0)
        ari_wnn = adjusted_rand_score(labels, KMeans(4, n_init=10, random_state=0).fit_predict(spec))
        assert ari_wnn > max(ari1, ari2)
