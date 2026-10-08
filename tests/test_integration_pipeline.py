"""End-to-end contract of the variability, coordination, differential and RBP tools.

All of them run once on the shared ``coordination_ldata`` fixture.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

import sclr
from tests._fixtures.synthetic_longdata import make_synthetic_longdata


class TestPayloadSchema:
    @pytest.mark.parametrize(
        "key",
        [
            "dtu", "die", "switch", "splicing_variability",
            "coordinated_splicing", "differential_variability",
            "differential_coordination",
        ],
    )
    def test_canonical_payload_keys(self, coordination_ldata, key):
        payload = coordination_ldata.mod["gene"].uns[key]
        for k in ("params", "tables", "summary"):
            assert k in payload, f"{key!r} payload lacks {k!r}"

    def test_rbp_association_payload_on_uns_top_level(self, coordination_ldata):
        p = coordination_ldata.uns["rbp_association"]
        for k in ("params", "tables", "summary"):
            assert k in p

    @pytest.mark.parametrize("key", ["dtu", "die", "switch", "splicing_variability"])
    def test_gene_axis_results_live_on_gene(self, coordination_ldata, key):
        assert key in coordination_ldata.mod["gene"].uns
        assert key not in coordination_ldata.mod["transcript"].uns


class TestPPIsoformState:
    def test_writes_payload_on_tx(self, coordination_ldata):
        payload = coordination_ldata.mod["transcript"].uns["isoform_state"]
        assert "params" in payload
        assert "dominant_tx" in payload["tables"]

    def test_mirrors_to_gene_var(self, coordination_ldata):
        var = coordination_ldata.mod["gene"].var
        assert "dominant_tx_id" in var.columns
        assert "dominant_tx_margin" in var.columns
        assert var["dominant_tx_id"].notna().all()

    def test_rejects_float_layer_for_counts(self):
        obj = make_synthetic_longdata(n_cells=80, n_genes=8, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        with pytest.raises(ValueError, match="non-integer value"):
            sclr.pp.isoform_state(obj, counts_layer="proportion")


class TestSplicingVariability:
    def test_per_feature_group_columns(self, coordination_ldata):
        tables = coordination_ldata.mod["gene"].uns["splicing_variability"]["tables"]
        cols = tables["per_feature_group"].columns
        for required in (
            "feature_id", "group", "rho", "statistic", "p_value",
            "p_adj", "n_cells", "n_active_transcripts", "converged",
            "significant",
        ):
            assert required in cols

    def test_canonical_4_class_labels(self, coordination_ldata):
        tables = coordination_ldata.mod["gene"].uns["splicing_variability"]["tables"]
        cl = tables["feature_classification"]
        valid = {"overdispersed_global", "overdispersed_contextual",
                 "sampling_like", "untestable"}
        assert set(cl["classification"].astype(str).unique()) <= valid

    def test_masked_bh_excludes_unconverged(self, coordination_ldata):
        tables = coordination_ldata.mod["gene"].uns["splicing_variability"]["tables"]
        per = tables["per_feature_group"]
        assert per.loc[~per["converged"], "p_adj"].isna().all()


class TestCoordinatedSplicing:
    def test_tables(self, coordination_ldata):
        p = coordination_ldata.mod["gene"].uns["coordinated_splicing"]
        for tbl in ("scores", "edges", "modules", "module_activity"):
            assert tbl in p["tables"]

    def test_score_columns(self, coordination_ldata):
        s = coordination_ldata.mod["gene"].uns["coordinated_splicing"]["tables"]["scores"]
        for c in (
            "feature1", "feature2", "r_obs", "n_shared_cells",
            "z_score", "p_value_perm",
            "n_null_more_extreme", "n_null_valid", "significant",
        ):
            assert c in s.columns

    def test_edges_write_varp_not_obsp(self, coordination_ldata):
        gene = coordination_ldata.mod["gene"]
        edges = gene.uns["coordinated_splicing"]["tables"]["edges"]
        assert len(edges) > 0
        M = gene.varp["coordinated_splicing_connectivities"]
        assert M.shape == (gene.n_vars, gene.n_vars)
        assert "coordinated_splicing_connectivities" not in gene.obsp
        assert "differential_coordination_connectivities" not in gene.obsp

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
    def test_per_feature_table(self, coordination_ldata):
        per = coordination_ldata.mod["gene"].uns["differential_variability"]["tables"]["per_feature"]
        assert {"rho_a", "rho_b", "delta_rho", "p_value", "p_adj",
                "direction", "significant"}.issubset(per.columns)
        # the within-cell-type A/B split is a null design
        assert per["significant"].sum() < len(per) // 2


class TestDifferentialCoordination:
    def test_symmetric_pair_set(self, coordination_ldata):
        ec = coordination_ldata.mod["gene"].uns["differential_coordination"]["tables"]["edge_class"]
        assert ec["sig_a"].notna().all()
        assert ec["sig_b"].notna().all()

    def test_paired_random_state(self):
        obj = make_synthetic_longdata(n_cells=400, n_genes=20, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        kw = {"condition": "condition", "group_a": "A", "group_b": "B",
                  "n_perms": 100, "random_state": 7, "detect_modules": False}
        sclr.tl.differential_coordination(obj, **kw)
        e1 = obj.mod["gene"].uns["differential_coordination"]["tables"]["edge_class"].copy()
        sclr.tl.differential_coordination(obj, **kw)
        e2 = obj.mod["gene"].uns["differential_coordination"]["tables"]["edge_class"]
        assert (
            e1["classification"].value_counts().to_dict()
            == e2["classification"].value_counts().to_dict()
        )


class TestRBPAssociation:
    def test_feature_target(self, coordination_ldata):
        p = coordination_ldata.uns["rbp_association"]
        assert "per_target_rbp" in p["tables"]
        assert len(p["tables"]["per_target_rbp"]) > 0

    def test_module_target(self, coordination_ldata):
        modules = coordination_ldata.mod["gene"].uns["coordinated_splicing"]["tables"]["modules"]
        assert not modules.empty
        sclr.tl.rbp_association(
            coordination_ldata, target="module",
            expression_modality="gene_sr", expression_layer=None,
            rbp_list=["RBP0", "RBP1", "RBP2"], groupby="cell_type",
            key_added="rbp_assoc_module",
        )
        assert "per_target_rbp" in coordination_ldata.uns["rbp_assoc_module"]["tables"]

    def test_rejects_unknown_rbp_list(self, coordination_ldata):
        with pytest.raises(ValueError, match="Unknown RBP list"):
            sclr.tl.rbp_association(
                coordination_ldata, target="module",
                expression_modality="gene_sr", rbp_list="not_a_list",
                key_added="rbp_assoc_bad",
            )


class TestSwitch:
    def test_delta_pi_ttest(self, coordination_ldata):
        p = coordination_ldata.mod["gene"].uns["switch"]
        df = p["tables"]["results"]
        assert len(df) > 0
        assert "is_switched" in df.columns


class TestResources:
    def test_load_curated(self):
        lst = sclr.resources.load_rbp_list("curated_splicing_human")
        assert isinstance(lst, list)
        assert len(lst) > 10
        assert all(isinstance(g, str) for g in lst)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown RBP list"):
            sclr.resources.load_rbp_list("not_a_list")


class TestH5LRRoundTripWithPayloads:
    def test_round_trip_preserves_payload(self):
        obj = make_synthetic_longdata(n_cells=200, n_genes=15, seed=0)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.pp.isoform_state(obj)
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        sclr.tl.differential_variability(
            obj, condition="condition", group_a="A", group_b="B",
            n_perms=30, random_state=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "roundtrip.h5lr")
            sclr.write_h5lr(path, obj)
            obj2 = sclr.read_h5lr(path)
        for mod, key in (("gene", "splicing_variability"),
                         ("gene", "differential_variability"),
                         ("transcript", "isoform_state")):
            payload = obj2.mod[mod].uns[key]
            assert "tables" in payload
            assert "params" in payload
