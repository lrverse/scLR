"""Tests for ``sclr.tl.spatial_isoform_test``."""

from __future__ import annotations

import functools
import operator
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr
from sclr import LongData
from tests._fixtures.synthetic_longdata import make_synthetic_longdata


class TestSpatialIsoformTest:
    @staticmethod
    def _grid_ld():
        """Visium-like grid where Gene0's dominant transcript flips between the top and bottom halves."""
        rng = np.random.default_rng(0)
        n_cells = 200
        xs = np.tile(np.arange(20), 10)
        ys = np.repeat(np.arange(10), 20)
        coords = np.column_stack([xs, ys]).astype(np.float64)
        cells = [f"cell_{i:04d}" for i in range(n_cells)]
        tx_counts = rng.poisson(2, size=(n_cells, 30)).astype(np.int32)
        for i in range(n_cells):
            tx_counts[i, :3] = [12, 1, 1] if ys[i] < 5 else [1, 1, 12]
        gene_var = pd.DataFrame(
            {"gene_name": [f"G{i}" for i in range(10)]},
            index=[f"ENSG{i:08d}" for i in range(10)],
        )
        tx_var = pd.DataFrame(
            {"gene_id": functools.reduce(operator.iadd, [[gene_var.index[i]] * 3 for i in range(10)], [])},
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
        return LongData({"gene": gene, "transcript": tx})

    def test_moran_flags_spatial_gene(self):
        ld = self._grid_ld()
        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="moran",
            n_neighbors=6, n_permutations=150, random_state=0,
            fdr_threshold=0.1,
        )
        payload = ld.mod["gene"].uns["spatial_isoform_test"]
        assert payload["params"]["neighbors"] == "valid"
        gene0 = payload["tables"]["per_feature"].loc["ENSG00000000"]
        assert gene0["statistic"] > 0.5
        assert gene0["p_value"] < 0.05

    def test_valid_and_global_agree_when_every_cell_is_measured(self):
        out = {}
        for neighbors in ("valid", "global"):
            ld = self._grid_ld()
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="moran", neighbors=neighbors,
                n_neighbors=6, n_permutations=150, random_state=0,
            )
            out[neighbors] = (ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
                              [["statistic", "p_value", "n_valid"]])
        full = out["valid"].index[out["valid"]["n_valid"] == 200]
        assert "ENSG00000000" in full
        pd.testing.assert_frame_equal(out["valid"].loc[full], out["global"].loc[full])

    @staticmethod
    def _sparse_pattern_ld(seed=0, frac_measured=0.15, n_side=30):
        """Build a grid where Gene0's dominant-tx pattern is measured in few cells (NaN elsewhere).

        This is the single-cell long-read regime where the global KNN
        sub-graph is nearly edgeless.
        """
        rng = np.random.default_rng(seed)
        n_cells = n_side * n_side
        xs = np.tile(np.arange(n_side), n_side)
        ys = np.repeat(np.arange(n_side), n_side)
        coords = np.column_stack([xs, ys]).astype(np.float64)
        cells = [f"cell_{i:04d}" for i in range(n_cells)]
        tx_counts = np.zeros((n_cells, 6), dtype=np.int32)
        measured = rng.random(n_cells) < frac_measured
        for i in np.where(measured)[0]:
            tx_counts[i, :3] = [12, 1, 1] if ys[i] < n_side // 2 else [1, 1, 12]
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
        assert g0["statistic"] > 0.5
        assert g0["p_value"] < 0.05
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
        ld, _ = self._sparse_pattern_ld(n_side=17, frac_measured=0.5)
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

    def test_hsic_path_requires_splisosm_and_validates_args(self, monkeypatch):
        ld = make_synthetic_longdata(
            n_cells=60, n_genes=8, seed=0, add_gene_sr=False,
        )
        ld.mod["gene"].obsm["spatial"] = np.random.RandomState(0).rand(ld.n_obs, 2)
        ld.mod["gene"].obs["ct"] = ["A"] * 30 + ["B"] * 30
        with pytest.raises(ValueError, match="modality='transcript'"):
            sclr.tl.spatial_isoform_test(ld, modality="event", method="hsic-ir")
        with pytest.raises(ValueError, match="cluster_constrain"):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="hsic-ir", cluster_constrain="ct",
            )
        monkeypatch.setitem(sys.modules, "splisosm", None)
        with pytest.raises(ImportError, match="splisosm"):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="hsic-ir",
                n_permutations=10, random_state=0,
            )

    def test_hsic_end_to_end_real_splisosm(self):
        pytest.importorskip("splisosm")
        ld = self._grid_ld()
        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="hsic-ir", n_neighbors=4, n_jobs=1, random_state=0,
        )
        res_ir = ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        assert res_ir.loc["ENSG00000000", "p_adj"] < 1e-10
        assert bool(res_ir.loc["ENSG00000000", "significant"])

        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="hsic-ic", n_neighbors=4, n_jobs=1, random_state=0,
        )
        res_ic = ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        assert res_ic.loc["ENSG00000000", "p_adj"] < 1e-10

        sclr.tl.spatial_isoform_test(
            ld, modality="transcript", method="hsic-gc", n_neighbors=4, n_jobs=1, random_state=0,
        )
        res_gc = ld.mod["gene"].uns["spatial_isoform_test"]["tables"]["per_feature"]
        # ENSG00000000 has constant total count 14 across all spots -> not spatially variable in gene count.
        assert res_gc.loc["ENSG00000000", "p_value"] == pytest.approx(1.0)

    def test_missing_spatial_coords_raises(self):
        ld = make_synthetic_longdata(n_cells=60, n_genes=8, seed=0)
        with pytest.raises(ValueError, match="spatial_key"):
            sclr.tl.spatial_isoform_test(
                ld, modality="transcript", method="moran",
                n_permutations=10, random_state=0,
            )
