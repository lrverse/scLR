"""Tests for ``sclr.tl.isoform_diversity`` + ``pl.isoform_diversity_*``.

We construct a tiny LongData with **hand-engineered** transcript
proportions, hand-compute the expected Shannon entropy with
:func:`scipy.stats.entropy`, and check the layer / obs / uns outputs
match.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import math

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from scipy.stats import entropy as scipy_entropy

from sclr import LongData, TranscriptCatalog
from sclr._exceptions import ModalityMissingError, ValidationError
import sclr.tl as tl
import sclr.pl as pl


CELLS = [f"c_{i:04d}-1" for i in range(8)]


@pytest.fixture
def cat_2genes_5tx():
    """G1 has 3 transcripts (TX1a/b/c); G2 has 2 transcripts (TX2a/b)."""
    genes = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "start": [100, 2000], "end": [1000, 3000],
        "strand": ["+", "+"], "biotype": ["pc", "pc"],
        "name": ["G1", "G2"],
    }, index=pd.Index(["G1", "G2"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["G1", "G1", "G1", "G2", "G2"],
        "chrom": ["chr1"] * 5,
        "start": [100, 100, 100, 2000, 2000],
        "end": [1000, 1000, 1000, 3000, 3000],
        "strand": ["+"] * 5,
        "length": [900] * 5,
        "biotype": ["pc"] * 5, "novel": [False] * 5,
    }, index=pd.Index(["TX1a", "TX1b", "TX1c", "TX2a", "TX2b"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": t, "exon_number": 1, "chrom": "chr1",
         "start": s, "end": e, "strand": "+"}
        for t, s, e in zip(
            ["TX1a", "TX1b", "TX1c", "TX2a", "TX2b"],
            [100, 100, 100, 2000, 2000],
            [1000, 1000, 1000, 3000, 3000],
        )
    ])
    junctions = pd.DataFrame(
        {
            "chrom": pd.Series([], dtype=str),
            "start": pd.Series([], dtype=int),
            "end":   pd.Series([], dtype=int),
            "strand": pd.Series([], dtype=str),
            "motif": pd.Series([], dtype=str),
            "canonical": pd.Series([], dtype=bool),
            "novel": pd.Series([], dtype=bool),
            "gene_id": pd.Series([], dtype=str),
            "gene_ids_all": pd.Series([], dtype=str),
            "donor_site": pd.Series([], dtype=int),
            "acceptor_site": pd.Series([], dtype=int),
        },
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions,
        tx2junctions=sp.csr_matrix((5, 0), dtype=bool),
    )


@pytest.fixture
def ld_known_props(cat_2genes_5tx):
    """Hand-engineered transcript counts per cell:

    Cells c0..c3 (cluster A): G1 uses TX1a only (entropy = 0);
                              G2 uses TX2a / TX2b equally (entropy = 1 bit).
    Cells c4..c7 (cluster B): G1 uses TX1a, b, c equally (entropy = log2(3));
                              G2 uses TX2a only (entropy = 0).
    """
    obs = pd.DataFrame(
        {"cluster": ["A"] * 4 + ["B"] * 4},
        index=CELLS,
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((8, 2), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G1", "G2"]),
    )
    counts = np.array([
        # TX1a TX1b TX1c TX2a TX2b
        # Cluster A: only TX1a; G2 split evenly
        [10, 0,  0,  5, 5],
        [12, 0,  0,  6, 6],
        [8,  0,  0,  4, 4],
        [10, 0,  0,  5, 5],
        # Cluster B: G1 uniform across 3; G2 only TX2a
        [4,  4,  4,  10, 0],
        [3,  3,  3,  12, 0],
        [5,  5,  5,  8,  0],
        [4,  4,  4,  10, 0],
    ], dtype=np.float32)
    tx_ad = AnnData(
        X=sp.csr_matrix(counts),
        obs=obs,
        var=pd.DataFrame(
            {"gene_id": ["G1", "G1", "G1", "G2", "G2"]},
            index=["TX1a", "TX1b", "TX1c", "TX2a", "TX2b"],
        ),
    )
    return LongData(
        {"gene": gene_ad, "transcript": tx_ad}, catalog=cat_2genes_5tx,
    )


# ===========================================================================
# Entropy computation
# ===========================================================================


class TestEntropy:
    def test_layer_and_obs_written(self, ld_known_props):
        tl.isoform_diversity(ld_known_props)
        assert "isoform_entropy" in ld_known_props.gene.layers
        assert "isoform_entropy_mean" in ld_known_props.gene.obs.columns

    def test_entropy_matches_scipy(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, base=2.0)
        layer = ld_known_props.gene.layers["isoform_entropy"]

        # Cells c0..c3 (G1, all-TX1a): entropy = 0
        for i in range(4):
            assert layer[i, 0] == pytest.approx(0.0, abs=1e-6)
        # Cells c0..c3 (G2, 50/50): entropy = 1.0 bit
        for i in range(4):
            assert layer[i, 1] == pytest.approx(1.0, abs=1e-6)
        # Cells c4..c7 (G1, uniform over 3 tx): entropy = log2(3) ≈ 1.585
        for i in range(4, 8):
            assert layer[i, 0] == pytest.approx(math.log2(3.0), abs=1e-5)
        # Cells c4..c7 (G2, all-TX2a): entropy = 0
        for i in range(4, 8):
            assert layer[i, 1] == pytest.approx(0.0, abs=1e-6)

    def test_base_argument(self, ld_known_props):
        # base=e → entropy in nats; cluster A G2 (50/50) → ln(2) ≈ 0.693
        tl.isoform_diversity(ld_known_props, base=math.e)
        layer = ld_known_props.gene.layers["isoform_entropy"]
        assert layer[0, 1] == pytest.approx(math.log(2.0), abs=1e-5)

    def test_per_cell_mean_obs(self, ld_known_props):
        tl.isoform_diversity(ld_known_props)
        per_cell = ld_known_props.gene.obs["isoform_entropy_mean"].to_numpy()
        # Cluster A cells have entropy (G1=0, G2=1) → mean = 0.5
        np.testing.assert_allclose(per_cell[:4], 0.5, atol=1e-5)
        # Cluster B cells have entropy (G1=log2(3), G2=0) → mean = log2(3)/2
        np.testing.assert_allclose(
            per_cell[4:], math.log2(3.0) / 2, atol=1e-5,
        )


# ===========================================================================
# Differential test (Mann-Whitney)
# ===========================================================================


class TestDifferential:
    def test_runs_and_writes_uns(self, ld_known_props):
        tl.isoform_diversity(
            ld_known_props, groupby="cluster", base=2.0,
        )
        assert "isoform_diversity" in ld_known_props.gene.uns
        payload = ld_known_props.gene.uns["isoform_diversity"]
        assert payload["schema_version"] == "1.0"
        df = payload["results"]
        # 2 genes × 1 pair (A vs B) = 2 rows
        assert len(df) == 2

    def test_g1_significantly_higher_in_B(self, ld_known_props):
        # G1 entropy: A=0; B=log2(3)≈1.585. Should be highly significant
        # under MWU.
        tl.isoform_diversity(ld_known_props, groupby="cluster", base=2.0)
        df = ld_known_props.gene.uns["isoform_diversity"]["results"]
        g1 = df.xs("G1", level="gene_id").iloc[0]
        assert g1["delta_entropy"] > 1.0
        assert g1["p_adj"] < 0.1     # 4-vs-4 MWU on perfect separation

    def test_g2_significantly_lower_in_B(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster", base=2.0)
        df = ld_known_props.gene.uns["isoform_diversity"]["results"]
        g2 = df.xs("G2", level="gene_id").iloc[0]
        assert g2["delta_entropy"] < -0.9
        assert g2["p_adj"] < 0.1


# ===========================================================================
# Validation paths
# ===========================================================================


class TestValidation:
    def test_no_transcript_modality_raises(self, ld_known_props):
        del ld_known_props.mod["transcript"]
        with pytest.raises(ModalityMissingError):
            tl.isoform_diversity(ld_known_props)

    def test_bad_base_raises(self, ld_known_props):
        with pytest.raises(ValidationError, match="base="):
            tl.isoform_diversity(ld_known_props, base=1.0)

    def test_min_tx_per_gene_below_2_raises(self, ld_known_props):
        with pytest.raises(ValidationError, match="min_tx_per_gene"):
            tl.isoform_diversity(ld_known_props, min_tx_per_gene=1)

    def test_unknown_groupby_raises(self, ld_known_props):
        with pytest.raises(ValidationError, match="groupby"):
            tl.isoform_diversity(ld_known_props, groupby="not_a_col")

    def test_unknown_layer_raises(self, ld_known_props):
        with pytest.raises(ValidationError, match="layer"):
            tl.isoform_diversity(ld_known_props, layer="bogus")


# ===========================================================================
# Companion plots
# ===========================================================================


class TestPlots:
    def test_violin_summary_renders(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        ax = pl.isoform_diversity_violin(
            ld_known_props, groupby="cluster", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_violin_for_specific_gene(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        ax = pl.isoform_diversity_violin(
            ld_known_props, groupby="cluster",
            gene="G1", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_volcano_renders(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        ax = pl.isoform_diversity_volcano(ld_known_props, show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_violin_unknown_gene_raises(self, ld_known_props):
        tl.isoform_diversity(ld_known_props, groupby="cluster")
        with pytest.raises(ValidationError, match="gene="):
            pl.isoform_diversity_violin(
                ld_known_props, groupby="cluster",
                gene="BOGUS_GENE", show=False,
            )

    def test_volcano_no_payload_raises(self, ld_known_props):
        # tl.isoform_diversity not yet called
        with pytest.raises(ValidationError, match="not found"):
            pl.isoform_diversity_volcano(ld_known_props, show=False)
