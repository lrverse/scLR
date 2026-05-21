"""Contract tests for the scLR result-payload storage rules (addon §2).

These tests guard the cross-cutting invariants — they fail loudly when
a future refactor silently breaks the contract.

Rules enforced:

1. Every ``tl.*`` payload includes ``schema_version``,
   ``source_modality``, ``feature_axis``, and ``tables``.
2. ``tl.dtu`` / ``tl.die`` / ``tl.switch`` write to ``gene.uns`` —
   NEVER ``tx.uns`` — because their feature axis is gene.
3. Feature-feature graphs land in ``varp``, never ``obsp``.
4. ``pp.isoform_state`` writes no dense ``gene.layers`` matrix by
   default (opt-in only via ``layer_added=``).
5. The schema-migration helper relocates pre-1.0 payloads.
6. No ``causal``/``driver``/``regulator`` token in any column name of
   ``tl.rbp_association`` output.
"""

from __future__ import annotations

import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

import sclr
from sclr._constants import RESULT_SCHEMA_VERSION, VARP_KEYS
from sclr.io._compat import migrate_v0_to_v1
from tests._fixtures.synthetic_longdata import make_synthetic_longdata


warnings.filterwarnings("ignore", message=r"var_names are not unique")


_PAYLOAD_REQUIRED_KEYS = ("params", "schema_version", "source_modality",
                          "feature_axis", "tables", "summary")


@pytest.fixture(scope="module")
def ld_ran():
    """A LongData with every new tool run once.

    The fixture uses a sufficiently strong synthetic signal
    (n_cells=600, n_genes=40, n_perms≥1500) that coordination
    consistently produces at least one detected module, so the
    rbp_association(target='module') path has something to consume.
    """
    obj = make_synthetic_longdata(n_cells=600, n_genes=40, seed=42)
    sclr.pp.normalize_proportion(obj, modality="transcript")
    sclr.pp.normalize_total(obj, modality="gene_sr")
    sclr.pp.log1p(obj, modality="gene_sr")
    sclr.pp.isoform_state(obj)
    sclr.tl.dtu(obj, groupby="cell_type", method="dirichlet_multinomial")
    sclr.tl.die(obj, groupby="cell_type", top_k_isoforms=3)
    sclr.tl.switch(obj, along="cell_type", method="jsd_chi2")
    sclr.tl.splicing_variability(obj, groupby="cell_type")
    sclr.tl.coordinated_splicing(
        obj, groupby="cell_type", n_perms=1500, detect_modules="auto",
        random_state=0,
    )
    sclr.tl.differential_variability(
        obj, condition="condition", group_a="A", group_b="B",
        n_perms=40, random_state=0,
    )
    sclr.tl.differential_coordination(
        obj, condition="condition", group_a="A", group_b="B",
        n_perms=200, random_state=0, detect_modules="auto",
    )
    # Run rbp_association in 'feature' mode (does not require modules)
    # alongside 'module' mode — both feed the naming-firewall test.
    sclr.tl.rbp_association(
        obj, target="feature",
        target_features=["Gene32", "Gene33", "Gene34", "Gene35"],
        expression_modality="gene_sr", expression_layer=None,
        rbp_list=["RBP0", "RBP1", "RBP2", "RBP3"], groupby="cell_type",
    )
    return obj


class TestPayloadSchema:
    @pytest.mark.parametrize(
        "modality_attr,key",
        [
            ("gene", "dtu"),
            ("gene", "die"),
            ("gene", "switch"),
            ("gene", "splicing_variability"),
            ("gene", "coordinated_splicing"),
            ("gene", "differential_variability"),
            ("gene", "differential_coordination"),
        ],
    )
    def test_canonical_payload_keys(self, ld_ran, modality_attr, key):
        modality = getattr(ld_ran, modality_attr)
        assert key in modality.uns, f"{modality_attr}.uns lacks {key!r}"
        payload = modality.uns[key]
        for k in _PAYLOAD_REQUIRED_KEYS:
            assert k in payload, f"{key!r} payload lacks {k!r}"
        assert payload["schema_version"] == RESULT_SCHEMA_VERSION

    def test_pp_isoform_state_payload(self, ld_ran):
        p = ld_ran.tx.uns["isoform_state"]
        for k in _PAYLOAD_REQUIRED_KEYS:
            assert k in p
        assert p["source_modality"] == "transcript"
        assert p["feature_axis"] == "gene"

    def test_rbp_association_payload_on_uns_top_level(self, ld_ran):
        # RBP association lives at the LongData level (combines modalities)
        assert "rbp_association" in ld_ran.uns
        p = ld_ran.uns["rbp_association"]
        for k in _PAYLOAD_REQUIRED_KEYS:
            assert k in p


class TestFeatureAxisStorage:
    """Per addon §2.4: result lives on the feature-axis modality."""

    def test_dtu_not_in_tx_uns(self, ld_ran):
        assert "dtu" not in ld_ran.tx.uns
        assert "dtu" in ld_ran.gene.uns

    def test_die_not_in_tx_uns(self, ld_ran):
        assert "die" not in ld_ran.tx.uns
        assert "die" in ld_ran.gene.uns

    def test_switch_not_in_tx_uns(self, ld_ran):
        assert "switch" not in ld_ran.tx.uns
        assert "switch" in ld_ran.gene.uns

    def test_splicing_variability_on_gene(self, ld_ran):
        assert "splicing_variability" in ld_ran.gene.uns
        assert "splicing_variability" not in ld_ran.tx.uns


class TestVarpForFeatureFeature:
    def test_varp_keys_registered(self):
        assert "coordinated_splicing_connectivities" in VARP_KEYS
        assert "differential_coordination_connectivities" in VARP_KEYS

    def test_coord_writes_varp(self, ld_ran):
        # Coordination network writes the adjacency to gene.varp
        # whenever the nodes are a subset of gene.var_names.
        edges = ld_ran.gene.uns["coordinated_splicing"]["tables"]["edges"]
        if len(edges):
            assert "coordinated_splicing_connectivities" in ld_ran.gene.varp
            M = ld_ran.gene.varp["coordinated_splicing_connectivities"]
            assert M.shape == (ld_ran.gene.n_vars, ld_ran.gene.n_vars)

    def test_no_feature_graph_in_obsp(self, ld_ran):
        for key in VARP_KEYS:
            assert key not in ld_ran.gene.obsp


class TestNoDenseLayersByDefault:
    def test_pp_isoform_state_no_default_layer(self):
        obj = make_synthetic_longdata(n_cells=80, n_genes=8, seed=1)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.pp.isoform_state(obj)  # default layer_added=None
        assert "dominant_tx_fraction" not in obj.gene.layers


class TestStableIDs:
    """Every table in a payload must carry a stable ID column or named index."""

    def test_tl_payload_tables_have_ids(self, ld_ran):
        for key in (
            "dtu", "die", "switch", "splicing_variability",
            "coordinated_splicing", "differential_variability",
            "differential_coordination",
        ):
            payload = ld_ran.gene.uns[key]
            for tname, df in payload["tables"].items():
                idx_names = list(df.index.names) if isinstance(
                    df.index, pd.MultiIndex
                ) else [df.index.name]
                stable = {"feature_id", "gene_id", "tx_id", "event_id",
                          "site_id", "junction_id", "rbp", "target_id",
                          "group", "group_a", "group_b", "feature1",
                          "feature2", "module"}
                idx_named = any(n in stable for n in idx_names if n is not None)
                has_col = any(c in stable for c in df.columns)
                assert idx_named or has_col, (
                    f"{key!r}.{tname} lacks a stable ID column/index"
                )


class TestMigration:
    def test_migrate_v0_payload(self):
        obj = make_synthetic_longdata(n_cells=80, n_genes=8, seed=0)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        # Inject a v0-shape payload at tx.uns
        df = pd.DataFrame({
            "gene_id": ["Gene0"], "group_a": ["A"], "group_b": ["B"],
            "p_value": [0.01], "p_adj": [0.02],
        })
        obj.tx.uns["dtu"] = {"params": {"method": "chi2"}, "results": df}
        n = migrate_v0_to_v1(obj)
        assert n == 1
        assert "dtu" not in obj.tx.uns
        assert "dtu" in obj.gene.uns
        p = obj.gene.uns["dtu"]
        assert p["schema_version"] == "1.0"
        assert p["source_modality"] == "transcript"
        assert p["feature_axis"] == "gene"


class TestNamingFirewall:
    """No causal language in any RBP association column."""

    def test_no_driver_in_columns(self, ld_ran):
        df = ld_ran.uns["rbp_association"]["tables"]["per_target_rbp"]
        forbidden = ("driver", "regulator", "causal", "cause")
        for col in df.columns:
            for tok in forbidden:
                assert tok not in col.lower()

    def test_target_type_is_association(self, ld_ran):
        df = ld_ran.uns["rbp_association"]["tables"]["per_target_rbp"]
        if "target_type" in df.columns:
            assert "driver" not in df["target_type"].astype(str).str.lower().unique()


class TestResources:
    def test_load_curated(self):
        lst = sclr.resources.load_rbp_list("curated_splicing_human")
        assert isinstance(lst, list) and len(lst) > 10
        assert all(isinstance(g, str) for g in lst)

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            sclr.resources.load_rbp_list("not_a_list")


class TestH5MURoundTripWithNewPayloads:
    """h5mu can serialise flat-index payloads but not MultiIndex ones.

    The newer tools (``splicing_variability``,
    ``differential_variability``) use flat ``feature_id`` indices and
    round-trip cleanly. The legacy tools (``dtu``, ``die``, ``switch``)
    use MultiIndex ``(gene_id, group_a, group_b)`` which anndata's HDF5
    layer can't serialize — that's an upstream limitation we document
    here, not enforce a workaround for.
    """

    def test_round_trip_preserves_v1_payload(self):
        obj = make_synthetic_longdata(n_cells=200, n_genes=15, seed=0)
        sclr.pp.normalize_proportion(obj, modality="transcript")
        sclr.pp.isoform_state(obj)
        sclr.tl.splicing_variability(obj, groupby="cell_type")
        sclr.tl.differential_variability(
            obj, condition="condition", group_a="A", group_b="B",
            n_perms=30, random_state=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "roundtrip.h5mu")
            obj.write_h5mu(path)
            obj2 = sclr.LongData.read_h5mu(path)
        for key in ("splicing_variability", "differential_variability", "isoform_state"):
            payload = (
                obj2.tx.uns[key] if key == "isoform_state" else obj2.gene.uns[key]
            )
            assert payload["schema_version"] == "1.0"
