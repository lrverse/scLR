"""End-to-end recovery test for :func:`sclr.tl.isoform_coexpression`.

Plants three modules of correlated isoforms across different genes in
synthetic count data, runs the co-expression pipeline, and asserts that
the planted modules are recovered.
"""

from __future__ import annotations

from sclr.tl.isoform_coexpression import isoform_coexpression
from tests._fixtures.planted import coexpression_longdata


class TestIsoformCoexpressionRecovery:
    """End-to-end recovery: planted isoform modules."""

    def test_recovers_planted_modules(self):
        ld = coexpression_longdata(n_cells=120, seed=42)
        isoform_coexpression(
            ld,
            modality="transcript",
            min_cells=5,
            min_shared_cells=30,
            max_isoforms=2500,
            soft_power=6,
            min_module_size=3,
            key_added="isoform_coexpression",
        )

        payload = ld.mod["transcript"].uns["isoform_coexpression"]
        modules_df = payload["tables"]["modules"]
        edges = payload["tables"]["edges"]
        summary = payload["summary"]

        assert summary["n_edges"] > 0, "Expected non-zero edges"
        assert summary["n_modules"] >= 1, "Expected at least 1 module"

        # The planted module genes
        mod1_genes = {"G_MOD1_A_sig", "G_MOD1_B_sig", "G_MOD1_C_sig"}
        mod2_genes = {"G_MOD2_D_sig", "G_MOD2_E_sig", "G_MOD2_F_sig"}
        mod3_genes = {"G_MOD3_G_sig", "G_MOD3_H_sig", "G_MOD3_I_sig"}
        all_planted = mod1_genes | mod2_genes | mod3_genes

        # Check that at least 2 of the 3 planted modules are recovered
        # (the third has negative correlation which may be harder)
        module_members = modules_df.groupby("module")["feature_id"].apply(set).to_dict()
        recovered = 0
        for _mod_id, members in module_members.items():
            if len(mod1_genes & members) >= 2 or len(mod2_genes & members) >= 2 or len(mod3_genes & members) >= 2:
                recovered += 1

        assert recovered >= 2, (
            f"Expected >= 2 modules recovered; got {recovered}. "
            f"Modules: {module_members}"
        )

        # Check edges exist among planted members
        planted_edges = edges[
            edges["feature1"].isin(all_planted)
            & edges["feature2"].isin(all_planted)
        ]
        assert len(planted_edges) >= 3, (
            f"Expected >= 3 edges among planted isoforms; "
            f"got {len(planted_edges)}"
        )

    def test_empty_result_on_too_few_cells(self):
        """With min_cells > total cells, expect an empty result."""
        ld = coexpression_longdata(n_cells=60, seed=1)
        isoform_coexpression(
            ld,
            modality="transcript",
            min_cells=100,  # impossible to satisfy
            key_added="test_empty",
        )
        payload = ld.mod["transcript"].uns["test_empty"]
        assert payload["summary"]["n_edges"] == 0
        assert payload["summary"]["n_modules"] == 0

    def test_copy_mode(self):
        """copy=True returns a LongData; the original is untouched."""
        ld = coexpression_longdata(n_cells=80, seed=7)
        ld2 = isoform_coexpression(
            ld, modality="transcript", copy=True,
            key_added="test_copy",
        )
        assert ld2 is not None
        assert "test_copy" not in ld.mod["transcript"].uns
        assert "test_copy" in ld2.mod["transcript"].uns

    def test_eigengene_table(self):
        """Module eigengenes table has the right shape."""
        ld = coexpression_longdata(n_cells=100, seed=3)
        isoform_coexpression(ld, modality="transcript", key_added="test_me")
        me_df = ld.mod["transcript"].uns["test_me"]["tables"]["module_eigengenes"]
        n_mod = ld.mod["transcript"].uns["test_me"]["summary"]["n_modules"]
        if n_mod > 0:
            assert me_df.shape[1] == n_mod
            assert me_df.shape[0] == ld.mod["transcript"].n_obs
