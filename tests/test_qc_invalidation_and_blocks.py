"""Two contracts that only fail silently.

1. ``compute_qc`` writes per-cell reductions over a modality's matrix.
   Rewriting that matrix invalidates them, and the numbers stay plausible
   afterwards — so the staling operations drop them rather than leave
   ``filter_cells`` thresholding on a stale ``pct_mito``.
2. ``aligned_blocks`` splits a read only on CIGAR ``N``. Deletions are
   small variants the read still aligns across; splitting there invents
   coverage gaps and breaks the RI continuous-coverage test.
"""

from __future__ import annotations

import numpy as np
import pytest

import sclr.pp as pp
from sclr.bam._blocks import aligned_blocks
from sclr.pp.qc import QC_COLUMNS


# CIGAR op codes, as pysam reports them in ``cigartuples``.
_M, _I, _D, _N, _S = 0, 1, 2, 3, 4


class _Read:
    """Minimal stand-in: ``aligned_blocks`` reads only these two attributes."""

    def __init__(self, reference_start, cigartuples):
        self.reference_start = reference_start
        self.cigartuples = cigartuples


class TestAlignedBlocks:
    def test_deletion_does_not_split(self):
        """The read aligns across a D; fragmenting there is a false gap."""
        read = _Read(100, [(_M, 50), (_D, 5), (_M, 50)])
        assert aligned_blocks(read) == [(100, 205)]

    def test_skip_splits(self):
        read = _Read(100, [(_M, 50), (_N, 1000), (_M, 50)])
        assert aligned_blocks(read) == [(100, 150), (1150, 1200)]

    def test_short_skip_below_threshold_does_not_split(self):
        """Must agree with ``_iter_introns``, which uses the same floor."""
        read = _Read(100, [(_M, 50), (_N, 10), (_M, 50)])
        assert aligned_blocks(read, min_intron_size=30) == [(100, 210)]
        assert aligned_blocks(read, min_intron_size=5) == [(100, 150), (160, 210)]

    def test_query_only_ops_do_not_advance_reference(self):
        read = _Read(100, [(_S, 20), (_M, 30), (_I, 7), (_M, 30), (_S, 12)])
        assert aligned_blocks(read) == [(100, 160)]

    def test_no_cigar_is_empty(self):
        assert aligned_blocks(_Read(100, None)) == []


class TestQCInvalidation:
    def test_map_matches_what_compute_qc_writes(self, ldata_with_qc):
        """The map is the contract; drift would silently under-invalidate."""
        gene = ldata_with_qc.mod["gene"]
        gene.var.loc[gene.var_names[0], "gene_name"] = "MT-CO1"
        pp.compute_qc(ldata_with_qc)
        written = set(ldata_with_qc.mod["gene"].obs.columns)
        mapped = {c for cols in QC_COLUMNS.values() for c in cols}
        assert mapped & written, "no QC column recognised at all"
        # Every metric compute_qc produced must be claimed by some modality.
        metrics = {
            c for c in written
            if c.startswith(("n_", "total_counts_", "pct_"))
            or c == "full_length_ratio"
        }
        assert metrics <= mapped, f"unmapped QC columns: {sorted(metrics - mapped)}"

    def test_filter_genes_drops_gene_columns_only(self, ldata_with_qc):
        obs = ldata_with_qc.mod["gene"].obs
        assert "pct_mito" in obs.columns
        with pytest.warns(UserWarning, match="pp.compute_qc"):
            pp.filter_genes(ldata_with_qc, min_cells=1, min_counts=1)
        obs = ldata_with_qc.mod["gene"].obs
        for col in QC_COLUMNS["gene"]:
            assert col not in obs.columns
        # A transcript metric summarises a matrix this call never touched.
        assert "n_transcripts" in obs.columns

    def test_filter_transcripts_drops_transcript_columns_only(self, ldata_with_qc):
        with pytest.warns(UserWarning, match="pp.compute_qc"):
            pp.filter_transcripts(ldata_with_qc, min_cells=1, min_counts=1)
        obs = ldata_with_qc.mod["gene"].obs
        assert "n_transcripts" not in obs.columns
        assert "total_counts_transcript" not in obs.columns
        assert "pct_mito" in obs.columns

    def test_filter_junctions_drops_junction_columns(self, ldata_with_qc):
        obs = ldata_with_qc.mod["gene"].obs
        obs["n_junctions"] = np.ones(ldata_with_qc.n_obs, dtype=np.int64)
        with pytest.warns(UserWarning, match="pp.compute_qc"):
            pp.filter_junctions(ldata_with_qc, min_cells=1, min_counts=1)
        assert "n_junctions" not in ldata_with_qc.mod["gene"].obs.columns

    def test_filter_cells_keeps_them(self, ldata_with_qc):
        """Dropping rows leaves every surviving value correct."""
        before = set(ldata_with_qc.mod["gene"].obs.columns)
        pp.filter_cells(ldata_with_qc, min_genes=1)
        assert set(ldata_with_qc.mod["gene"].obs.columns) == before

    def test_normalizing_x_drops_them(self, ldata_with_qc):
        with pytest.warns(UserWarning, match="pp.compute_qc"):
            pp.normalize_total(ldata_with_qc, target_sum=1e4)
        assert "total_counts_gene" not in ldata_with_qc.mod["gene"].obs.columns

    def test_normalizing_a_layer_keeps_them(self, ldata_with_qc):
        """``layer=`` leaves ``X`` alone, so the X-derived columns hold."""
        gene = ldata_with_qc.mod["gene"]
        gene.layers["scratch"] = gene.X.copy()
        before = set(gene.obs.columns)
        pp.normalize_total(ldata_with_qc, target_sum=1e4, layer="scratch")
        pp.log1p(ldata_with_qc, layer="scratch")
        assert set(ldata_with_qc.mod["gene"].obs.columns) == before

    def test_silent_when_qc_was_never_run(self, gene_adata, tx_adata, recwarn):
        from sclr import LongData

        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.filter_genes(ld, min_cells=1, min_counts=1)
        assert not [w for w in recwarn if "pp.compute_qc" in str(w.message)]
