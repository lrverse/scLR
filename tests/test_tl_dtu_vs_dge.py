"""Tests for ``sclr.tl.classify_dtu_vs_dge`` on hand-built DTU / DGE tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, tl


def _make_ld(genes=("G_both", "G_both_down", "G_usage", "G_dge_only", "G_neither")):
    cells = ["c1", "c2", "c3"]
    obs = pd.DataFrame(index=cells)
    gene = AnnData(
        X=sp.csr_matrix(np.ones((3, len(genes)), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=list(genes)),
    )
    tx_ids = [f"{g}_t{i}" for g in genes for i in range(2)]
    tx = AnnData(
        X=sp.csr_matrix(np.ones((3, len(tx_ids)), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame({"gene_id": [g for g in genes for _ in range(2)]}, index=tx_ids),
    )
    return LongData({"gene": gene, "transcript": tx})


def _stuff_dtu(ld, rows, key="dtu"):
    df = pd.DataFrame(rows).set_index(["gene_id", "group_a", "group_b"])
    ld.mod["gene"].uns[key] = {"params": {}, "tables": {"results": df}}


def _row(gene, p_adj, eff, col="delta_pi"):
    return {"gene_id": gene, "group_a": "A", "group_b": "B", "p_adj": p_adj, col: eff}


def _dge_row(gene, logfc, p_adj):
    return {"gene_id": gene, "group_a": "A", "group_b": "B", "logfc": logfc, "p_adj": p_adj}


class TestFourLabels:
    def _setup_full(self):
        ld = _make_ld()
        _stuff_dtu(ld, [
            _row("G_both", 1e-6, 0.5),
            _row("G_both_down", 1e-6, 0.5),
            _row("G_usage", 1e-6, 0.5),
            _row("G_dge_only", 0.9, 0.0),
            _row("G_neither", 0.9, 0.0),
        ])
        dge_df = pd.DataFrame([
            _dge_row("G_both", 2.0, 1e-6),
            _dge_row("G_both_down", -2.0, 1e-6),
            _dge_row("G_usage", 0.05, 0.8),
            _dge_row("G_dge_only", 2.0, 1e-6),
            _dge_row("G_neither", 0.05, 0.8),
        ])
        return ld, dge_df

    def test_all_labels(self):
        ld, dge_df = self._setup_full()
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        labels = res["label"].astype(str).droplevel(["group_a", "group_b"])
        assert labels.to_dict() == {
            "G_both": "both", "G_both_down": "both",
            "G_usage": "usage_only", "G_dge_only": "dge_only",
        }

    def test_include_nonsignificant(self):
        ld, dge_df = self._setup_full()
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df, include_nonsignificant=True)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.xs("G_neither", level="gene_id")["label"].iloc[0]) == ""


class TestEffectSizeGuardrails:
    def test_min_abs_delta_pi(self):
        ld = _make_ld(genes=("G_small",))
        _stuff_dtu(ld, [_row("G_small", 1e-6, 0.05)])
        dge_df = pd.DataFrame([_dge_row("G_small", 2.0, 1e-6)])
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df, min_abs_delta_pi=0.10)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "dge_only"

    def test_min_abs_logfc(self):
        ld = _make_ld(genes=("G_tiny",))
        _stuff_dtu(ld, [_row("G_tiny", 1e-6, 0.5)])
        dge_df = pd.DataFrame([_dge_row("G_tiny", 0.05, 1e-6)])
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df, min_abs_logfc=0.5)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "usage_only"


class TestScanpyDgePath:
    def test_via_scanpy_rank_genes_groups(self):
        import scanpy as sc

        rng = np.random.default_rng(0)
        n_per = 30
        cells = [f"c{i}" for i in range(n_per * 2)]
        groups = ["A"] * n_per + ["B"] * n_per
        X = np.zeros((n_per * 2, 2), dtype=np.float32)
        X[:n_per, 0] = rng.poisson(2, n_per)
        X[:n_per, 1] = rng.poisson(20, n_per)
        X[n_per:, 0] = rng.poisson(20, n_per)
        X[n_per:, 1] = rng.poisson(2, n_per)
        obs = pd.DataFrame({"cluster": groups}, index=cells)
        gene_ad = AnnData(X=sp.csr_matrix(X), obs=obs.copy(),
                          var=pd.DataFrame(index=["GENE_HIGH", "GENE_LOW"]))
        tx_ad = AnnData(
            X=sp.csr_matrix(np.ones((n_per * 2, 4), dtype=np.float32)), obs=obs.copy(),
            var=pd.DataFrame({"gene_id": ["GENE_HIGH"] * 2 + ["GENE_LOW"] * 2},
                             index=["TH1", "TH2", "TL1", "TL2"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        _stuff_dtu(ld, [_row("GENE_HIGH", 1e-6, 0.5), _row("GENE_LOW", 1e-6, 0.5)])
        sc.tl.rank_genes_groups(
            ld.mod["gene"], "cluster", method="wilcoxon", key_added="markers", n_genes=2,
        )
        tl.classify_dtu_vs_dge(ld, dge_key="markers", dge_modality="gene")
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.xs("GENE_HIGH", level="gene_id")["label"].iloc[0]) == "both"
        assert str(res.xs("GENE_LOW", level="gene_id")["label"].iloc[0]) == "both"


class TestErrors:
    def test_missing_dtu_raises(self):
        with pytest.raises(ValueError, match="dtu"):
            tl.classify_dtu_vs_dge(_make_ld())

    def test_bad_alpha_raises(self):
        ld = _make_ld()
        _stuff_dtu(ld, [_row("G_both", 1e-6, 0.5)])
        with pytest.raises(ValueError, match="alpha"):
            tl.classify_dtu_vs_dge(ld, dge_df=pd.DataFrame(), alpha=1.5)

    def test_bad_dge_df_raises(self):
        ld = _make_ld()
        _stuff_dtu(ld, [_row("G_both", 1e-6, 0.5)])
        with pytest.raises(ValueError, match="columns"):
            tl.classify_dtu_vs_dge(ld, dge_df=pd.DataFrame({"gene_id": ["G_both"], "logfc": [1.0]}))

    def test_nothing_tested_on_both_sides_raises(self):
        ld = _make_ld()
        _stuff_dtu(ld, [_row("G_both", 1e-6, 0.5)])
        dge_df = pd.DataFrame([_dge_row("UNRELATED", 1.0, 1e-6)])
        with pytest.raises(ValueError, match="tested in both"):
            tl.classify_dtu_vs_dge(ld, dge_df=dge_df)


class TestUntestedSide:
    def _classify(self, dtu_rows, dge_rows):
        ld = _make_ld()
        _stuff_dtu(ld, dtu_rows)
        tl.classify_dtu_vs_dge(ld, dge_df=pd.DataFrame(dge_rows), include_nonsignificant=True)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        return res["label"].astype(str).droplevel(["group_a", "group_b"]).to_dict()

    def test_gene_without_dge_record_is_not_classified(self):
        with pytest.warns(UserWarning, match="2 DTU-tested .* 1 of them DTU-significant"):
            labels = self._classify(
                [_row("G_both", 1e-6, 0.5), _row("G_usage", 1e-6, 0.5), _row("G_neither", 0.9, 0.0)],
                [_dge_row("G_both", 2.0, 1e-6)],
            )
        assert labels == {"G_both": "both"}

    def test_nan_dge_p_is_not_classified(self):
        with pytest.warns(UserWarning, match="1 DTU-tested"):
            labels = self._classify(
                [_row("G_both", 1e-6, 0.5), _row("G_usage", 1e-6, 0.5)],
                [_dge_row("G_both", 2.0, 1e-6), _dge_row("G_usage", 0.0, np.nan)],
            )
        assert labels == {"G_both": "both"}

    def test_nan_dtu_p_is_not_classified(self):
        labels = self._classify(
            [_row("G_both", 1e-6, 0.5), _row("G_dge_only", np.nan, np.nan)],
            [_dge_row("G_both", 2.0, 1e-6), _dge_row("G_dge_only", 2.0, 1e-6)],
        )
        assert labels == {"G_both": "both"}


class TestAcceptsDieInput:
    def test_die_has_delta_pi(self):
        ld = _make_ld(genes=("G_both",))
        _stuff_dtu(ld, [_row("G_both", 1e-6, 0.5)], key="die")
        tl.classify_dtu_vs_dge(ld, dtu_key="die", dge_df=pd.DataFrame([_dge_row("G_both", 2.0, 1e-6)]))
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "both"

    def test_dtu_with_effect_size_renamed(self):
        ld = _make_ld(genes=("G_both",))
        _stuff_dtu(ld, [_row("G_both", 1e-6, 0.5, col="effect_size")])
        tl.classify_dtu_vs_dge(ld, dge_df=pd.DataFrame([_dge_row("G_both", 2.0, 1e-6)]))
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "both"
