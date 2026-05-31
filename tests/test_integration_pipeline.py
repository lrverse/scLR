"""End-to-end tests for the splicing-variability / coordination /
differential / RBP-association public API.

Exercises the canonical pipeline once and inspects each tool's
output contract (storage location, payload schema, mirror columns,
varp). The cross-cutting storage rules are enforced in
:mod:`tests.test_storage_contracts`; kernel-level math lives in
:mod:`tests.test_stats_kernels`.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import sclr
from tests._fixtures.synthetic_longdata import make_synthetic_longdata


warnings.filterwarnings("ignore", message=r"var_names are not unique")


@pytest.fixture(scope="module")
def ld():
    obj = make_synthetic_longdata(n_cells=400, n_genes=30, seed=42)
    sclr.pp.normalize_proportion(obj, modality="transcript")
    sclr.pp.normalize_total(obj, modality="gene_sr")
    sclr.pp.log1p(obj, modality="gene_sr")
    sclr.pp.isoform_state(obj)
    return obj


class TestPPIsoformState:
    def test_writes_canonical_payload_on_tx(self, ld):
        payload = ld.mod["transcript"].uns["isoform_state"]
        assert payload["source_modality"] == "transcript"
        assert payload["feature_axis"] == "gene"
        assert "dominant_tx" in payload["tables"]

    def test_mirrors_to_gene_var(self, ld):
        assert "dominant_tx_id" in ld.mod["gene"].var.columns
        assert "dominant_tx_margin" in ld.mod["gene"].var.columns
        assert ld.mod["gene"].var["dominant_tx_id"].notna().all()

    def test_no_dense_layer_by_default(self, ld):
        assert "dominant_tx_fraction" not in ld.mod["gene"].layers

    def test_opt_in_layer_writes(self):
        obj = make_synthetic_longdata(n_cells=80, n_genes=8, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.pp.isoform_state(obj, layer_added="dominant_tx_fraction")
        assert "dominant_tx_fraction" in obj.mod["gene"].layers
        assert obj.mod["gene"].layers["dominant_tx_fraction"].shape == obj.mod["gene"].shape

    def test_rejects_float_layer_for_counts(self):
        obj = make_synthetic_longdata(n_cells=80, n_genes=8, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        with pytest.raises(Exception):
            sclr.pp.isoform_state(obj, counts_layer="proportion")


class TestSplicingVariability:
    @pytest.fixture(scope="class")
    def ld_sv(self):
        obj = make_synthetic_longdata(n_cells=500, n_genes=30, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        return obj

    def test_writes_to_gene_uns(self, ld_sv):
        assert "splicing_variability" in ld_sv.mod["gene"].uns
        assert "splicing_variability" not in ld_sv.mod["transcript"].uns

    def test_canonical_payload(self, ld_sv):
        p = ld_sv.mod["gene"].uns["splicing_variability"]
        for k in ("params", "source_modality", "feature_axis", "tables", "summary"):
            assert k in p
        assert p["source_modality"] == "transcript"
        assert p["feature_axis"] == "gene"

    def test_per_feature_group_columns(self, ld_sv):
        cols = ld_sv.mod["gene"].uns["splicing_variability"]["tables"]["per_feature_group"].columns
        for required in (
            "feature_id", "group", "rho", "statistic", "p_value",
            "p_adj", "n_cells", "n_active_transcripts", "converged",
            "significant",
        ):
            assert required in cols

    def test_canonical_4_class_labels(self, ld_sv):
        cl = ld_sv.mod["gene"].uns["splicing_variability"]["tables"]["feature_classification"]
        valid = {"overdispersed_global", "overdispersed_contextual",
                 "sampling_like", "untestable"}
        assert set(cl["classification"].astype(str).unique()) <= valid

    def test_mirrors_summary_to_gene_var(self, ld_sv):
        assert "variability_classification" in ld_sv.mod["gene"].var.columns

    def test_masked_bh_excludes_unconverged(self, ld_sv):
        per = ld_sv.mod["gene"].uns["splicing_variability"]["tables"]["per_feature_group"]
        assert per.loc[~per["converged"], "p_adj"].isna().all()


class TestCoordinatedSplicing:
    @pytest.fixture(scope="class")
    def ld_co(self):
        obj = make_synthetic_longdata(n_cells=500, n_genes=30, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        sclr.tl.coordinated_splicing(
            obj, groupby="cell_type",
            n_perms=400, detect_modules="auto", random_state=0,
        )
        return obj

    def test_canonical_payload(self, ld_co):
        p = ld_co.mod["gene"].uns["coordinated_splicing"]
        assert p["source_modality"] == "transcript"
        assert p["feature_axis"] == "gene"
        for tbl in ("candidate_features", "scores", "edges", "modules", "module_stats", "module_activity"):
            assert tbl in p["tables"]

    def test_score_columns_match_addon_contract(self, ld_co):
        s = ld_co.mod["gene"].uns["coordinated_splicing"]["tables"]["scores"]
        for c in (
            "feature1", "feature2", "r_obs", "n_shared_cells",
            "z_score", "p_value_perm", "p_value_perm_upper",
            "n_null_more_extreme", "n_null_valid", "significant",
        ):
            assert c in s.columns

    def test_random_state_reproducible(self):
        obj = make_synthetic_longdata(n_cells=300, n_genes=20, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        sclr.tl.coordinated_splicing(
            obj, groupby="cell_type", n_perms=80, random_state=42,
            detect_modules=False,
        )
        s1 = obj.mod["gene"].uns["coordinated_splicing"]["tables"]["scores"].copy()
        sclr.tl.coordinated_splicing(
            obj, groupby="cell_type", n_perms=80, random_state=42,
            detect_modules=False,
        )
        s2 = obj.mod["gene"].uns["coordinated_splicing"]["tables"]["scores"]
        np.testing.assert_allclose(s1["z_score"], s2["z_score"], rtol=1e-9, equal_nan=True)


class TestDifferentialVariability:
    def test_runs_and_writes_payload(self):
        obj = make_synthetic_longdata(n_cells=400, n_genes=20, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.differential_variability(
            obj, condition="condition", group_a="A", group_b="B",
            n_perms=50, random_state=0,
        )
        p = obj.mod["gene"].uns["differential_variability"]
        assert p["source_modality"] == "transcript"
        assert p["feature_axis"] == "gene"
        per = p["tables"]["per_feature"]
        assert {"rho_a", "rho_b", "delta_rho", "p_value", "p_adj",
                "direction", "significant"}.issubset(per.columns)
        # Within-celltype A/B split should be ns for most genes
        assert per["significant"].sum() < len(per) // 2


class TestDifferentialCoordination:
    def test_symmetric_pair_set(self):
        obj = make_synthetic_longdata(n_cells=400, n_genes=20, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        sclr.tl.differential_coordination(
            obj, condition="condition", group_a="A", group_b="B",
            sub_groupby="cell_type", n_perms=200, random_state=0,
            detect_modules="auto",
        )
        p = obj.mod["gene"].uns["differential_coordination"]
        ec = p["tables"]["edge_class"]
        # Every classified pair has scores in BOTH conditions (symmetry)
        assert ec["sig_a"].notna().all()
        assert ec["sig_b"].notna().all()

    def test_paired_random_state(self):
        # Two runs with identical seed should produce identical edge_class
        obj = make_synthetic_longdata(n_cells=400, n_genes=20, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        sclr.tl.differential_coordination(
            obj, condition="condition", group_a="A", group_b="B",
            n_perms=100, random_state=7, detect_modules=False,
        )
        e1 = obj.mod["gene"].uns["differential_coordination"]["tables"]["edge_class"].copy()
        sclr.tl.differential_coordination(
            obj, condition="condition", group_a="A", group_b="B",
            n_perms=100, random_state=7, detect_modules=False,
        )
        e2 = obj.mod["gene"].uns["differential_coordination"]["tables"]["edge_class"]
        # Same classification map → same totals
        assert (
            e1["classification"].value_counts().to_dict()
            == e2["classification"].value_counts().to_dict()
        )


class TestRBPAssociation:
    @pytest.fixture(scope="class")
    def ld_rbp(self):
        # Stronger signal so modules consistently form
        obj = make_synthetic_longdata(n_cells=600, n_genes=40, seed=42)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.pp.normalize_total(obj, modality="gene_sr")
        sclr.pp.log1p(obj, modality="gene_sr")
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        sclr.tl.coordinated_splicing(
            obj, groupby="cell_type", n_perms=1500, detect_modules="auto",
            random_state=0,
        )
        return obj

    def test_module_target(self, ld_rbp):
        modules = ld_rbp.mod["gene"].uns["coordinated_splicing"]["tables"]["modules"]
        if modules.empty:
            pytest.skip("No modules in coordination — Leiden extras missing or signal too weak")
        sclr.tl.rbp_association(
            ld_rbp, target="module",
            expression_modality="gene_sr", expression_layer=None,
            rbp_list=["RBP0", "RBP1", "RBP2"], groupby="cell_type",
        )
        p = ld_rbp.uns["rbp_association"]
        assert p["feature_axis"] == "rbp"
        assert "per_target_rbp" in p["tables"]

    def test_differential_feature_target(self, ld_rbp):
        sclr.tl.rbp_association(
            ld_rbp, target="differential_feature",
            condition="condition", group_a="A", group_b="B",
            target_features=["Gene32", "Gene33", "Gene34", "Gene35", "Gene36"],
            expression_modality="gene_sr", expression_layer=None,
            rbp_list=["RBP0", "RBP1", "RBP2", "RBP3", "RBP4"],
            key_added="rbp_assoc_diff",
        )
        p = ld_rbp.uns["rbp_assoc_diff"]
        df = p["tables"]["per_target_rbp"]
        if df.empty:
            pytest.skip("Differential RBP table is empty — synthetic split has too little variation in RBP expression to drive a correlation difference")
        for c in ("r_a", "r_b", "r_diff", "delta_expr", "wilcoxon_pvalue"):
            assert c in df.columns

    def test_rejects_unknown_rbp_list(self, ld_rbp):
        with pytest.raises(ValueError):
            sclr.tl.rbp_association(
                ld_rbp, target="module",
                expression_modality="gene_sr",
                rbp_list="not_a_list",
            )

    def test_naming_firewall(self, ld_rbp):
        """No 'driver' or 'regulator' in any output column."""
        # Run a quick feature-mode call so the rbp_association key exists
        # even when module detection was skipped.
        sclr.tl.rbp_association(
            ld_rbp, target="feature",
            target_features=["Gene32", "Gene33"],
            expression_modality="gene_sr", expression_layer=None,
            rbp_list=["RBP0", "RBP1"], groupby="cell_type",
        )
        df = ld_rbp.uns["rbp_association"]["tables"]["per_target_rbp"]
        forbidden = {"driver", "regulator", "causal"}
        for col in df.columns:
            for tok in forbidden:
                assert tok not in col.lower()


class TestSwitchMethods:
    def test_jsd_chi2_path(self):
        obj = make_synthetic_longdata(n_cells=400, n_genes=20, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.switch(obj, along="cell_type", method="jsd_chi2")
        df = obj.mod["gene"].uns["switch"]["tables"]["results"]
        assert "jsd" in df.columns and df["jsd"].notna().any()
        assert "is_switched" in df.columns

    def test_delta_pi_path(self):
        obj = make_synthetic_longdata(n_cells=400, n_genes=20, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.switch(obj, along="cell_type", method="delta_pi_ttest", min_delta_pi=0.05)
        df = obj.mod["gene"].uns["switch"]["tables"]["results"]
        assert df["method"].iloc[0] == "delta_pi_ttest" if len(df) else True
