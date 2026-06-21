"""End-to-end test for 3' UTR length quantification and differential analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData, TranscriptCatalog
from sclr.pp.utr3 import utr3_length_matrix, utr3_lengths
from sclr.tl.utr3 import differential_utr3_length


def _build_test_longdata(
    n_cells: int = 80,
    seed: int = 42,
) -> LongData:
    """LongData with a minimal catalog and synthetic counts.

    Two genes with known UTR3 lengths: gene_A on + strand (long UTR ~500nt
    in group A, short ~100nt in group B), gene_B on - strand.
    """
    rng = np.random.default_rng(seed)

    # Build mini catalog
    genes = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "start": [1000, 3000],
        "end": [2500, 5000],
        "strand": ["+", "-"],
        "biotype": ["protein_coding", "protein_coding"],
        "name": ["gene_A", "gene_B"],
    }, index=pd.Index(["gene_A", "gene_B"], name="gene_id"))

    txs = pd.DataFrame({
        "gene_id": ["gene_A", "gene_A", "gene_B", "gene_B"],
        "chrom": ["chr1", "chr1", "chr1", "chr1"],
        "start": [1000, 1000, 3000, 3000],
        "end": [2000, 2400, 4000, 4500],
        "strand": ["+", "+", "-", "-"],
        "biotype": ["protein_coding"] * 4,
        "length": [1000, 1400, 1000, 1500],
        "name": ["tx_A1", "tx_A2", "tx_B1", "tx_B2"],
        "novel": [False] * 4,
        "id_base": ["tx_A1", "tx_A2", "tx_B1", "tx_B2"],
        "support_level": [""] * 4,
    }, index=pd.Index(["tx_A1", "tx_A2", "tx_B1", "tx_B2"], name="tx_id"))

    # Empty exon/junction tables (minimal valid catalog)
    exons = pd.DataFrame({
        "chrom": [], "start": [], "end": [], "strand": [],
        "exon_number": [],
    }, index=pd.Index([], name="exon_id"))
    junctions = pd.DataFrame({
        "chrom": [], "start": [], "end": [], "strand": [],
    }, index=pd.Index([], name="junction_id"))
    tx2junctions = sp.csr_matrix((4, 0), dtype=bool)

    cat = TranscriptCatalog(
        genes=genes, transcripts=txs,
        exons=exons, junctions=junctions,
        tx2junctions=tx2junctions,
    )

    # Synthetic counts: two groups of cells with different isoform usage
    # Group A (40 cells): favour tx_A2 (longer UTR), tx_B2 (shorter UTR on - strand)
    # Group B (40 cells): favour tx_A1 (shorter UTR), tx_B1 (longer UTR on - strand)
    n_half = n_cells // 2

    counts_A = np.zeros((n_half, 4), dtype=np.float32)
    counts_B = np.zeros((n_half, 4), dtype=np.float32)

    for i in range(n_half):
        # Group A: gene_A → bias toward tx_A2 (UTR=100), gene_B → bias toward tx_B2
        total_A = rng.poisson(30)
        p = rng.dirichlet([1.0, 5.0])  # strong bias to tx_A2
        counts_A[i, 0:2] = rng.multinomial(total_A, p)
        total_B = rng.poisson(25)
        p = rng.dirichlet([1.0, 4.0])
        counts_A[i, 2:4] = rng.multinomial(total_B, p)

        # Group B: gene_A → bias toward tx_A1 (UTR=500), gene_B → bias toward tx_B1
        total_A = rng.poisson(30)
        p = rng.dirichlet([5.0, 1.0])  # strong bias to tx_A1
        counts_B[i, 0:2] = rng.multinomial(total_A, p)
        total_B = rng.poisson(25)
        p = rng.dirichlet([4.0, 1.0])
        counts_B[i, 2:4] = rng.multinomial(total_B, p)

    all_counts = np.vstack([counts_A, counts_B])
    cells = [f"cell_{i:04d}" for i in range(n_cells)]
    groups = ["A"] * n_half + ["B"] * (n_cells - n_half)

    tx_ad = AnnData(
        X=sp.csr_matrix(all_counts),
        obs=pd.DataFrame({"group": groups}, index=cells),
        var=pd.DataFrame(
            {"gene_id": ["gene_A", "gene_A", "gene_B", "gene_B"]},
            index=["tx_A1", "tx_A2", "tx_B1", "tx_B2"],
        ),
    )

    # Gene modality
    gene_X = np.column_stack([
        all_counts[:, 0] + all_counts[:, 1],  # gene_A
        all_counts[:, 2] + all_counts[:, 3],  # gene_B
    ])
    gene_ad = AnnData(
        X=sp.csr_matrix(gene_X),
        obs=pd.DataFrame({"group": groups}, index=cells),
        var=pd.DataFrame(index=["gene_A", "gene_B"]),
    )

    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    ld.catalog = cat
    return ld


class TestUTR3Pipeline:
    """End-to-end: UTR length → matrix → differential test."""

    def test_utr3_lengths_computes_expected_values(self):
        ld = _build_test_longdata(n_cells=40, seed=1)
        utr3_lengths(ld)

        tx = ld.mod["transcript"]
        utr3_vals = tx.var["utr3_length"]
        # gene_A on + strand: gene_end(2500) - tx_end
        #   tx_A1: 2500-2000 = 500
        #   tx_A2: 2500-2400 = 100
        # gene_B on - strand: tx_start - gene_start(3000)
        #   tx_B1: 3000-3000 = 0  (tx starts at gene start)
        #   tx_B2: 3000-3000 = 0
        assert abs(utr3_vals["tx_A1"] - 500.0) < 1.0, f"tx_A1: {utr3_vals['tx_A1']}"
        assert abs(utr3_vals["tx_A2"] - 100.0) < 1.0, f"tx_A2: {utr3_vals['tx_A2']}"
        # gene_B tx_B1 and tx_B2 both start at 3000 → UTR3 = 0
        assert abs(utr3_vals["tx_B1"] - 0.0) < 1.0, f"tx_B1: {utr3_vals['tx_B1']}"

    def test_utr3_length_matrix_shape(self):
        ld = _build_test_longdata(n_cells=60, seed=2)
        utr3_lengths(ld)
        utr3_length_matrix(ld)

        gene_ad = ld.mod["gene"]
        assert "utr3_length" in gene_ad.layers
        mat = gene_ad.layers["utr3_length"]
        assert mat.shape == (gene_ad.n_obs, gene_ad.n_vars)
        assert mat.dtype == np.float64

    def test_differential_utr3_detects_known_difference(self):
        ld = _build_test_longdata(n_cells=100, seed=3)
        utr3_lengths(ld)
        utr3_length_matrix(ld)
        differential_utr3_length(
            ld, groupby="group",
            min_cells_per_group=5,
        )
        results = ld.mod["gene"].uns["differential_utr3"]["tables"]["results"]
        assert not results.empty, "Expected non-empty results"

        # gene_A should be significant: group A favours tx_A2 → short UTR (~100)
        #                                group B favours tx_A1 → long UTR (~500)
        gene_a = results.xs("gene_A", level="gene_id")
        assert gene_a["significant"].iloc[0], (
            f"gene_A should be significant; p_adj={gene_a['p_adj'].iloc[0]:.4f}, "
            f"delta={gene_a['delta_utr3'].iloc[0]:.1f}"
        )
        # Group A (favours tx_A2 with UTR=100) should have shorter UTR than B
        assert gene_a["delta_utr3"].iloc[0] < 0, (
            f"Expected group A to have shorter UTR3 (negative delta); "
            f"got {gene_a['delta_utr3'].iloc[0]:.1f}"
        )

    def test_missing_catalog_raises(self):
        ld = _build_test_longdata(n_cells=20, seed=4)
        ld.catalog = None
        try:
            utr3_lengths(ld)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "catalog" in str(e).lower()

    def test_copy_mode(self):
        ld = _build_test_longdata(n_cells=20, seed=5)
        ld2 = utr3_lengths(ld, copy=True)
        assert ld2 is not None
        assert "utr3_length" not in ld.mod["transcript"].var.columns
        assert "utr3_length" in ld2.mod["transcript"].var.columns
