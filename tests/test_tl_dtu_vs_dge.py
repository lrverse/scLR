"""Tests for ``sclr.tl.classify_dtu_vs_dge`` (MARVEL-inspired 4-class).

We hand-roll DTU + DGE result blocks rather than running the full
upstream tests in every test — it keeps the test fast and isolates
the classify logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.tl as tl
from sclr import LongData


# ---------------------------------------------------------------------------
# Fixture: 3 cells, dummy modalities + hand-built DTU / DGE results
# ---------------------------------------------------------------------------


def _make_ld(genes=("G_coord", "G_oppose", "G_switch", "G_dge_only", "G_neither")):
    """LongData with 3 cells, gene/tx modalities."""
    n_genes = len(genes)
    cells = ["c1", "c2", "c3"]
    obs = pd.DataFrame(index=cells)
    gene = AnnData(
        X=sp.csr_matrix(np.ones((3, n_genes), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=list(genes)),
    )
    # 2 transcripts per gene
    tx_ids = [f"{g}_t{i}" for g in genes for i in range(2)]
    gene_id_col = [g for g in genes for _ in range(2)]
    tx = AnnData(
        X=sp.csr_matrix(np.ones((3, len(tx_ids)), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame({"gene_id": gene_id_col}, index=tx_ids),
    )
    return LongData({"gene": gene, "transcript": tx})


def _stuff_dtu(ld, rows):
    """Inject a DTU results table at gene.uns["dtu"]."""
    df = pd.DataFrame(rows).set_index(["gene_id", "group_a", "group_b"])
    ld.mod["gene"].uns["dtu"] = {"params": {}, "tables": {"results": df}}


def _stuff_dge(ld, rows):
    """Inject a pair-relative DGE long-form df."""
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# All four labels
# ---------------------------------------------------------------------------


class TestFourLabels:
    def _setup_full(self):
        ld = _make_ld()
        # DTU table: one row per gene for pair (A, B).
        # delta_pi > 0 means winning isoform in B; < 0 means in A.
        _stuff_dtu(ld, [
            # coordinated: DTU sig (delta>0), DGE sig same sign
            {"gene_id": "G_coord", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
            # opposing: DTU sig (delta>0), DGE sig OPPOSITE sign
            {"gene_id": "G_oppose", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
            # switch_only: DTU sig, DGE not sig
            {"gene_id": "G_switch", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
            # dge_only: DTU NOT sig, DGE sig
            {"gene_id": "G_dge_only", "group_a": "A", "group_b": "B",
             "p_adj": 0.9, "delta_pi": 0.0},
            # neither: DTU not sig, DGE not sig → not in output
            {"gene_id": "G_neither", "group_a": "A", "group_b": "B",
             "p_adj": 0.9, "delta_pi": 0.0},
        ])
        dge_df = _stuff_dge(ld, [
            {"gene_id": "G_coord", "group_a": "A", "group_b": "B",
             "logfc": 2.0, "p_adj": 1e-6},  # gene up in B, matches DTU
            {"gene_id": "G_oppose", "group_a": "A", "group_b": "B",
             "logfc": -2.0, "p_adj": 1e-6},  # gene up in A, DTU says B
            {"gene_id": "G_switch", "group_a": "A", "group_b": "B",
             "logfc": 0.05, "p_adj": 0.8},  # not sig
            {"gene_id": "G_dge_only", "group_a": "A", "group_b": "B",
             "logfc": 2.0, "p_adj": 1e-6},  # DGE sig, DTU not
            {"gene_id": "G_neither", "group_a": "A", "group_b": "B",
             "logfc": 0.05, "p_adj": 0.8},
        ])
        return ld, dge_df

    def test_all_four_labels(self):
        ld, dge_df = self._setup_full()
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.xs("G_coord", level="gene_id")["label"].iloc[0]) == "coordinated"
        assert str(res.xs("G_oppose", level="gene_id")["label"].iloc[0]) == "opposing"
        assert str(res.xs("G_switch", level="gene_id")["label"].iloc[0]) == "switch_only"
        assert str(res.xs("G_dge_only", level="gene_id")["label"].iloc[0]) == "dge_only"
        # G_neither is dropped by default.
        assert "G_neither" not in res.index.get_level_values("gene_id")

    def test_include_nonsignificant(self):
        ld, dge_df = self._setup_full()
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df, include_nonsignificant=True)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        # All 5 genes in result, with G_neither having empty label.
        assert "G_neither" in res.index.get_level_values("gene_id")
        assert str(res.xs("G_neither", level="gene_id")["label"].iloc[0]) == ""

    def test_direction_match_recorded(self):
        ld, dge_df = self._setup_full()
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        coord_row = res.xs("G_coord", level="gene_id").iloc[0]
        assert coord_row["direction_match"] is True or coord_row["direction_match"] == True  # noqa: E712
        opp_row = res.xs("G_oppose", level="gene_id").iloc[0]
        assert opp_row["direction_match"] is False or opp_row["direction_match"] == False  # noqa: E712


# ---------------------------------------------------------------------------
# Effect-size guardrails
# ---------------------------------------------------------------------------


class TestEffectSizeGuardrails:
    def test_min_abs_delta_pi(self):
        ld = _make_ld(genes=("G_small",))
        _stuff_dtu(ld, [
            {"gene_id": "G_small", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.05},
        ])
        dge_df = _stuff_dge(ld, [
            {"gene_id": "G_small", "group_a": "A", "group_b": "B",
             "logfc": 2.0, "p_adj": 1e-6},
        ])
        # p-value sig BUT |delta_pi|=0.05 < 0.10 → DTU not "sig"
        # → DGE sig only → dge_only
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df, min_abs_delta_pi=0.10)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "dge_only"

    def test_min_abs_logfc(self):
        ld = _make_ld(genes=("G_tiny",))
        _stuff_dtu(ld, [
            {"gene_id": "G_tiny", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
        ])
        dge_df = _stuff_dge(ld, [
            {"gene_id": "G_tiny", "group_a": "A", "group_b": "B",
             "logfc": 0.05, "p_adj": 1e-6},
        ])
        # DGE p sig but |logfc|=0.05 < 0.5 → DGE not "sig" → switch_only
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df, min_abs_logfc=0.5)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "switch_only"


# ---------------------------------------------------------------------------
# Scanpy DGE struct path
# ---------------------------------------------------------------------------


class TestScanpyDgePath:
    def test_via_scanpy_rank_genes_groups(self):
        import scanpy as sc

        # Build a tiny gene-level fixture where group B has a clear
        # over-expression of GENE_HIGH and under-expression of GENE_LOW.
        rng = np.random.default_rng(0)
        n_per = 30
        cells = [f"c{i}" for i in range(n_per * 2)]
        groups = ["A"] * n_per + ["B"] * n_per
        X = np.zeros((n_per * 2, 2), dtype=np.float32)
        for i in range(n_per):
            X[i, 0] = rng.poisson(2)   # GENE_HIGH in A
            X[i, 1] = rng.poisson(20)  # GENE_LOW in A (high there)
        for i in range(n_per, n_per * 2):
            X[i, 0] = rng.poisson(20)  # GENE_HIGH in B
            X[i, 1] = rng.poisson(2)   # GENE_LOW in B
        gene_ad = AnnData(
            X=sp.csr_matrix(X),
            obs=pd.DataFrame({"cluster": groups}, index=cells),
            var=pd.DataFrame(index=["GENE_HIGH", "GENE_LOW"]),
        )
        tx_ad = AnnData(
            X=sp.csr_matrix(np.ones((n_per * 2, 4), dtype=np.float32)),
            obs=pd.DataFrame({"cluster": groups}, index=cells),
            var=pd.DataFrame({"gene_id": ["GENE_HIGH"] * 2 + ["GENE_LOW"] * 2},
                             index=["TH1", "TH2", "TL1", "TL2"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        # Inject DTU results.
        _stuff_dtu(ld, [
            # GENE_HIGH: DTU sig, delta_pi > 0 (winning iso in B)
            {"gene_id": "GENE_HIGH", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
            # GENE_LOW: DTU sig, delta_pi > 0 (winning iso in B)
            {"gene_id": "GENE_LOW", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
        ])
        # Run scanpy DGE on gene.
        sc.tl.rank_genes_groups(
            ld.mod["gene"], "cluster", method="wilcoxon",
            key_added="markers", n_genes=2,
        )
        tl.classify_dtu_vs_dge(
            ld, dge_key="markers", dge_modality="gene",
        )
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        # GENE_HIGH: gene up in B + DTU says iso up in B → coordinated
        # GENE_LOW: gene up in A + DTU says iso up in B → opposing
        assert str(res.xs("GENE_HIGH", level="gene_id")["label"].iloc[0]) == "coordinated"
        assert str(res.xs("GENE_LOW", level="gene_id")["label"].iloc[0]) == "opposing"


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestErrors:
    def test_missing_dtu_raises(self):
        ld = _make_ld()
        # No dtu in uns
        with pytest.raises(ValueError, match="dtu"):
            tl.classify_dtu_vs_dge(ld)

    def test_bad_alpha_raises(self):
        ld = _make_ld()
        _stuff_dtu(ld, [
            {"gene_id": "G_coord", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
        ])
        with pytest.raises(ValueError, match="alpha"):
            tl.classify_dtu_vs_dge(ld, dge_df=pd.DataFrame(), alpha=1.5)

    def test_bad_dge_df_raises(self):
        ld = _make_ld()
        _stuff_dtu(ld, [
            {"gene_id": "G_coord", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
        ])
        bad_dge = pd.DataFrame({"gene_id": ["G_coord"], "logfc": [1.0]})
        with pytest.raises(ValueError, match="missing columns"):
            tl.classify_dtu_vs_dge(ld, dge_df=bad_dge)

    def test_dge_missing_gene_treated_as_not_observable(self):
        ld = _make_ld()
        _stuff_dtu(ld, [
            {"gene_id": "G_coord", "group_a": "A", "group_b": "B",
             "p_adj": 1e-6, "delta_pi": 0.5},
        ])
        # dge_df has zero rows for this gene → switch_only (DTU sig, DGE
        # not observable → not sig)
        dge_df = pd.DataFrame({
            "gene_id": ["UNRELATED"], "group_a": ["A"], "group_b": ["B"],
            "logfc": [1.0], "p_adj": [1e-6],
        })
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "switch_only"


# ---------------------------------------------------------------------------
# Accepts both DTU and DIE input
# ---------------------------------------------------------------------------


class TestAcceptsDieInput:
    def test_die_has_delta_pi(self):
        ld = _make_ld(genes=("G_coord",))
        # tl.die uses 'delta_pi' (already in our extraction normalizer).
        df = pd.DataFrame([{
            "gene_id": "G_coord", "group_a": "A", "group_b": "B",
            "p_adj": 1e-6, "delta_pi": 0.5,
        }]).set_index(["gene_id", "group_a", "group_b"])
        ld.mod["gene"].uns["die"] = {"params": {}, "tables": {"results": df}}
        dge_df = pd.DataFrame([{
            "gene_id": "G_coord", "group_a": "A", "group_b": "B",
            "logfc": 2.0, "p_adj": 1e-6,
        }])
        tl.classify_dtu_vs_dge(ld, dtu_key="die", dge_df=dge_df)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "coordinated"

    def test_dtu_with_effect_size_renamed(self):
        # tl.dtu uses 'effect_size' rather than 'delta_pi'; classifier
        # should normalize.
        ld = _make_ld(genes=("G_coord",))
        df = pd.DataFrame([{
            "gene_id": "G_coord", "group_a": "A", "group_b": "B",
            "p_adj": 1e-6, "effect_size": 0.5,
        }]).set_index(["gene_id", "group_a", "group_b"])
        ld.mod["gene"].uns["dtu"] = {"params": {}, "tables": {"results": df}}
        dge_df = pd.DataFrame([{
            "gene_id": "G_coord", "group_a": "A", "group_b": "B",
            "logfc": 2.0, "p_adj": 1e-6,
        }])
        tl.classify_dtu_vs_dge(ld, dge_df=dge_df)
        res = ld.mod["gene"].uns["dtu_vs_dge"]["tables"]["classification"]
        assert str(res.iloc[0]["label"]) == "coordinated"
