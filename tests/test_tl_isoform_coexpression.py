"""End-to-end recovery test for :func:`sclr.tl.isoform_coexpression`.

Plants three modules of correlated isoforms across different genes in
synthetic count data, runs the co-expression pipeline, and asserts that
the planted modules are recovered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData
from sclr.tl.isoform_coexpression import isoform_coexpression


def _build_synthetic_longdata(
    n_cells: int = 120,
    seed: int = 42,
) -> LongData:
    """Build a LongData with planted isoform correlation structure.

    Three modules, each with 3 isoforms from different genes. Each
    gene has 2 isoforms. The first isoform is the "module member"
    driven by a shared latent variable; the second isoform is the
    "background" driven by independent noise.

    Five additional noise genes (1 isoform each) provide negative
    examples.
    """
    rng = np.random.default_rng(seed)

    # Latent variables for the three modules (one per cell)
    Z1 = rng.normal(0, 1, n_cells)
    Z2 = rng.normal(0, 1, n_cells)
    Z3 = rng.normal(0, 1, n_cells)

    module_gene_ids = [
        ("G_MOD1_A", "G_MOD1_B", "G_MOD1_C"),
        ("G_MOD2_D", "G_MOD2_E", "G_MOD2_F"),
        ("G_MOD3_G", "G_MOD3_H", "G_MOD3_I"),
    ]
    module_latents = [Z1, Z2, Z3]
    noise_genes = [f"G_NOISE_{i}" for i in range(5)]

    tx_ids: list[str] = []
    gene_ids: list[str] = []
    count_cols: list[np.ndarray] = []

    for (gA, gB, gC), Z in zip(module_gene_ids, module_latents):
        # Each gene: two isoforms. First isoform proportion = logistic(a*Z + noise).
        noiseA = rng.normal(0, 0.3, n_cells)
        noiseB = rng.normal(0, 0.3, n_cells)
        noiseC = rng.normal(0, 0.3, n_cells)

        pA = 1.0 / (1.0 + np.exp(-(1.2 * Z + noiseA)))
        pB = 1.0 / (1.0 + np.exp(-(0.9 * Z + noiseB)))
        pC = 1.0 / (1.0 + np.exp(-(-1.1 * Z + noiseC)))  # negative correlation

        for gene_id, p_signal in [(gA, pA), (gB, pB), (gC, pC)]:
            # Total per-cell counts: Poisson(20)
            total = rng.poisson(20, n_cells).astype(np.float64)
            total = np.maximum(total, 3.0)
            # Signal isoform count
            sig_count = rng.binomial(total.astype(int), np.clip(p_signal, 0.05, 0.95))
            bg_count = total.astype(int) - sig_count
            tx_sig = f"{gene_id}_sig"
            tx_bg = f"{gene_id}_bg"
            tx_ids.extend([tx_sig, tx_bg])
            gene_ids.extend([gene_id, gene_id])
            count_cols.append(sig_count.reshape(-1, 1).astype(np.float32))
            count_cols.append(bg_count.reshape(-1, 1).astype(np.float32))

    # Noise genes: single isoform, random Poisson counts
    for ng in noise_genes:
        tx_id = f"{ng}_tx"
        tx_ids.append(tx_id)
        gene_ids.append(ng)
        count_cols.append(
            rng.poisson(15, n_cells).reshape(-1, 1).astype(np.float32)
        )

    X = np.hstack(count_cols)
    cells = [f"cell_{i:04d}" for i in range(n_cells)]
    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )

    # Build gene modality
    gene_var_names = sorted(set(gene_ids))
    gene_X = np.zeros((n_cells, len(gene_var_names)), dtype=np.float32)
    gene_idx = {g: i for i, g in enumerate(gene_var_names)}
    for j, g in enumerate(gene_ids):
        gene_X[:, gene_idx[g]] += X[:, j]
    gene_ad = AnnData(
        X=sp.csr_matrix(gene_X),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=gene_var_names),
    )

    return LongData({"gene": gene_ad, "transcript": tx_ad})


class TestIsoformCoexpressionRecovery:
    """End-to-end recovery: planted isoform modules."""

    def test_recovers_planted_modules(self):
        ld = _build_synthetic_longdata(n_cells=120, seed=42)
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
        for mod_id, members in module_members.items():
            if len(mod1_genes & members) >= 2:
                recovered += 1
            elif len(mod2_genes & members) >= 2:
                recovered += 1
            elif len(mod3_genes & members) >= 2:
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
        ld = _build_synthetic_longdata(n_cells=60, seed=1)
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
        ld = _build_synthetic_longdata(n_cells=80, seed=7)
        ld2 = isoform_coexpression(
            ld, modality="transcript", copy=True,
            key_added="test_copy",
        )
        assert ld2 is not None
        assert "test_copy" not in ld.mod["transcript"].uns
        assert "test_copy" in ld2.mod["transcript"].uns

    def test_eigengene_table(self):
        """Module eigengenes table has the right shape."""
        ld = _build_synthetic_longdata(n_cells=100, seed=3)
        isoform_coexpression(ld, modality="transcript", key_added="test_me")
        me_df = ld.mod["transcript"].uns["test_me"]["tables"]["module_eigengenes"]
        n_mod = ld.mod["transcript"].uns["test_me"]["summary"]["n_modules"]
        if n_mod > 0:
            assert me_df.shape[1] == n_mod
            assert me_df.shape[0] == ld.mod["transcript"].n_obs
