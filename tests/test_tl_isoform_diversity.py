"""Tests for ``sclr.tl.isoform_diversity`` + ``pl.isoform_diversity_*``."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, pl, tl

CELLS = [f"c_{i:04d}-1" for i in range(8)]


@pytest.fixture
def ld_known_props():
    """Build two clusters with known isoform entropies.

    Cluster A: G1 uses TX1a only (H = 0), G2 50/50 (H = 1 bit).
    Cluster B: G1 uniform over three (H = log2 3), G2 TX2a only (H = 0).
    """
    obs = pd.DataFrame({"cluster": ["A"] * 4 + ["B"] * 4}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((8, 2), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G1", "G2"]),
    )
    counts = np.array([
        [10, 0, 0, 5, 5],
        [12, 0, 0, 6, 6],
        [8, 0, 0, 4, 4],
        [10, 0, 0, 5, 5],
        [4, 4, 4, 10, 0],
        [3, 3, 3, 12, 0],
        [5, 5, 5, 8, 0],
        [4, 4, 4, 10, 0],
    ], dtype=np.float32)
    tx_ad = AnnData(
        X=sp.csr_matrix(counts), obs=obs,
        var=pd.DataFrame(
            {"gene_id": ["G1", "G1", "G1", "G2", "G2"]},
            index=["TX1a", "TX1b", "TX1c", "TX2a", "TX2b"],
        ),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


class TestEntropy:
    def test_single_isoform_gene_is_skipped(self):
        obs = pd.DataFrame(index=CELLS[:2])
        gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)), obs=obs,
                          var=pd.DataFrame(index=["G1", "G2"]))
        tx_ad = AnnData(
            X=sp.csr_matrix(np.array([[5, 5, 9], [10, 0, 7]], dtype=np.float32)), obs=obs,
            var=pd.DataFrame({"gene_id": ["G1", "G1", "G2"]}, index=["TX1a", "TX1b", "TX2a"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        tl.isoform_diversity(ld, base=2.0)
        layer = ld.mod["gene"].layers["isoform_entropy"]
        np.testing.assert_allclose(layer[:, 0], [1.0, 0.0], atol=1e-6)
        assert np.isnan(layer[:, 1]).all()

    def test_permuted_compositions_tie_exactly(self):
        import itertools

        from sclr._stats._usage import isoform_entropy_per_cell_gene

        counts = np.array(list(itertools.permutations([1, 2, 5, 9])), dtype=float)
        ad = AnnData(X=counts, var=pd.DataFrame({"gene_id": ["G"] * 4}, index=list("abcd")))
        H = isoform_entropy_per_cell_gene(ad, counts_layer=None, gene_groups={"G": np.arange(4)})
        assert H["G"].nunique() == 1

    def test_entropy_matches_hand_values(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, base=2.0)
        layer = ld_known_props.mod["gene"].layers["isoform_entropy"]
        np.testing.assert_allclose(layer[:4, 0], 0.0, atol=1e-6)
        np.testing.assert_allclose(layer[:4, 1], 1.0, atol=1e-6)
        np.testing.assert_allclose(layer[4:, 0], math.log2(3.0), atol=1e-5)
        np.testing.assert_allclose(layer[4:, 1], 0.0, atol=1e-6)
        per_cell = ld_known_props.mod["gene"].obs["isoform_entropy_mean"].to_numpy()
        np.testing.assert_allclose(per_cell[:4], 0.5, atol=1e-5)
        np.testing.assert_allclose(per_cell[4:], math.log2(3.0) / 2, atol=1e-5)

    def test_base_argument(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, base=math.e)
        layer = ld_known_props.mod["gene"].layers["isoform_entropy"]
        assert layer[0, 1] == pytest.approx(math.log(2.0), abs=1e-5)

    def test_min_total_marks_nan(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, min_total_per_cell_gene=100)
        assert np.isnan(ld_known_props.mod["gene"].layers["isoform_entropy"]).all()
        assert np.isnan(ld_known_props.mod["gene"].obs["isoform_entropy_mean"]).all()


class TestDifferential:
    def test_group_test(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster", base=2.0)
        payload = ld_known_props.mod["gene"].uns["isoform_diversity"]
        df = payload["tables"]["results"]
        assert len(df) == 2
        g1 = df.xs("G1", level="gene_id").iloc[0]
        g2 = df.xs("G2", level="gene_id").iloc[0]
        assert g1["delta_entropy"] > 1.0
        assert g1["p_adj"] < 0.1
        assert g2["delta_entropy"] < -0.9
        assert g2["p_adj"] < 0.1
        assert payload["summary"]["n_genes_tested"] == 2


class TestValidation:
    def test_no_transcript_modality_raises(self, ld_known_props):
        del ld_known_props.mod["transcript"]
        with pytest.raises(ValueError, match="modality 'transcript' not present"):
            tl.isoform_diversity(ld_known_props)

    def test_bad_base_raises(self, ld_known_props):
        with pytest.raises(ValueError, match="base"):
            tl.isoform_diversity(ld_known_props, base=1.0)

    def test_unknown_groupby_raises(self, ld_known_props):
        with pytest.raises(KeyError, match="not_a_col"):
            tl.isoform_diversity(ld_known_props, groupby="not_a_col")

    def test_unknown_layer_raises(self, ld_known_props):
        with pytest.raises(ValueError, match="bogus"):
            tl.isoform_diversity(ld_known_props, layer="bogus")


class TestPlots:
    def test_violin_summary_renders(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        ax = pl.isoform_diversity_violin(ld_known_props, groupby="cluster", show=False)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B"]
        assert ax.collections or ax.patches

    def test_violin_for_specific_gene(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        ax = pl.isoform_diversity_violin(
            ld_known_props, groupby="cluster", gene="G1", show=False,
        )
        assert "G1" in ax.get_title()
        assert ax.collections or ax.patches

    def test_volcano_renders(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        ax = pl.isoform_diversity_volcano(ld_known_props, show=False)
        assert len(ax.collections) >= 1
        assert sum(len(c.get_offsets()) for c in ax.collections) == 2

    def test_violin_unknown_gene_raises(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        with pytest.raises(ValueError, match="gene"):
            pl.isoform_diversity_violin(
                ld_known_props, groupby="cluster", gene="BOGUS_GENE", show=False,
            )

    def test_volcano_no_payload_raises(self, ld_known_props):
        with pytest.raises(ValueError, match="not found"):
            pl.isoform_diversity_volcano(ld_known_props, show=False)
