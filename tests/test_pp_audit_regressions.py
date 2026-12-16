"""Targeted regression tests for the Stage 2 ``sclr.pp`` audit."""

from __future__ import annotations

import anndata as ad_mod
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr import pp
from sclr._stats._usage import nan_undetected_composition, proportion_within_gene
from sclr.pp.knn_impute_psi import _knn_impute_one_iter_scasl, _row_mean_prefill
from tests._fixtures.bam import write_bam
from tests._fixtures.builders import attach_synthetic_junctions, make_catalog, make_ldata, make_se_catalog

# ---------------------------------------------------------------------------
# 1. proportion_within_gene & normalize_proportion / normalize_total / log1p / clr
# ---------------------------------------------------------------------------


class TestNormalizationAudit:
    def test_proportion_blank_and_nan_gene_ids_stay_zero(self):
        X = sp.csr_matrix(np.array([[3.0, 7.0, 5.0, 4.0], [0.0, 2.0, 9.0, 1.0]], dtype=np.float32))
        gids = np.array(["G1", "G1", "", np.nan], dtype=object)
        out_sp = proportion_within_gene(X, gids, chunk_rows=1)
        out_dn = proportion_within_gene(X.toarray(), gids, chunk_rows=1)
        assert sp.issparse(out_sp)
        np.testing.assert_allclose(out_sp.toarray(), out_dn, rtol=0, atol=0)
        np.testing.assert_allclose(out_sp.toarray()[:, :2], [[0.3, 0.7], [0.0, 1.0]], rtol=1e-6)
        # Blank and NaN gene_ids must stay 0, never pooled into "" / "nan".
        np.testing.assert_array_equal(out_sp.toarray()[:, 2:], 0.0)

    def test_proportion_pseudocount_and_inf_validation(self):
        ld = make_ldata(4, {"G1": 2, "G2": 2}, seed=0)
        with pytest.raises(ValueError, match="pseudocount"):
            pp.normalize_proportion(ld, pseudocount=np.nan)
        ld.mod["transcript"].X = sp.csr_matrix(np.array([[np.inf, 1, 1, 1]] * 4, dtype=np.float32))
        with pytest.raises(ValueError, match="finite"):
            pp.normalize_proportion(ld)

    def test_normalize_total_guards_and_backed(self, tmp_path):
        ld = make_ldata(6, {"G1": 2, "G2": 2}, seed=1)
        with pytest.raises(ValueError, match="target_sum"):
            pp.normalize_total(ld, target_sum=0)
        with pytest.raises(ValueError, match="target_sum"):
            pp.normalize_total(ld, target_sum=np.nan)

        ld_log = ld.copy()
        pp.log1p(ld_log)
        with pytest.raises(ValueError, match="log-transformed"):
            pp.normalize_total(ld_log)

        # Backed AnnData support.
        h5 = tmp_path / "gene.h5ad"
        ld.mod["gene"].write_h5ad(h5)
        backed = ad_mod.read_h5ad(h5, backed="r+")
        ld_b = LongData({"gene": backed, "transcript": ld.mod["transcript"].copy()})
        pp.normalize_total(ld_b, target_sum=100.0)
        x_b = ld_b.mod["gene"].X
        if hasattr(x_b, "to_memory"):
            x_b = x_b.to_memory()
        sums = np.asarray(x_b.sum(axis=1)).ravel()
        orig = np.asarray(ld.mod["gene"].X.sum(axis=1)).ravel()
        np.testing.assert_allclose(sums[orig > 0], 100.0, rtol=1e-4)
        backed.file.close()

    def test_log1p_invalid_base_is_atomic(self):
        ld = make_ldata(5, {"G1": 2}, seed=0)
        before = ld.mod["gene"].X.toarray().copy()
        for bad_base in (0, -2.0, 1.0, np.nan, np.inf):
            with pytest.raises(ValueError, match="base"):
                pp.log1p(ld, base=bad_base)
        np.testing.assert_array_equal(ld.mod["gene"].X.toarray(), before)
        assert "log1p" not in ld.mod["gene"].uns

    def test_normalize_clr_sparse_matches_dense_and_rejects_inf(self):
        ld_sp = make_ldata(15, {"G1": 3, "G2": 3, "G3": 2}, seed=4)
        ld_dn = ld_sp.copy()
        ld_dn.mod["transcript"].X = ld_dn.mod["transcript"].X.toarray()
        pp.normalize_clr(ld_sp, modality="transcript", pseudocount=0.5)
        pp.normalize_clr(ld_dn, modality="transcript", pseudocount=0.5)
        np.testing.assert_allclose(ld_sp.mod["transcript"].X, ld_dn.mod["transcript"].X, rtol=1e-6, atol=1e-6)

        ld_inf = make_ldata(4, {"G1": 2}, seed=0)
        ld_inf.mod["gene"].X = sp.csr_matrix(np.array([[np.inf], [1.0], [2.0], [3.0]], dtype=np.float32))
        with pytest.raises(ValueError, match=r"infinite|non-positive"):
            pp.normalize_clr(ld_inf, modality="gene")


# ---------------------------------------------------------------------------
# 2. highly_variable_isoforms (sparse two-pass parity + edge cases)
# ---------------------------------------------------------------------------


class TestHVIAudit:
    def test_sparse_two_pass_exact_on_constant_third_and_partial_nans(self):
        rng = np.random.default_rng(7)
        n_cells = 30
        # G_CONST has constant float32(1/3) across all 3 isoforms (one-pass yields -2.48e-14).
        # G_VAR has strong switching + an explicit partial NaN in a detected cell and an undetected cell.
        P = np.zeros((n_cells, 7), dtype=np.float32)
        P[:, 0:3] = np.float32(1.0 / 3.0)
        P[:15, 3] = 0.8
        P[:15, 4] = 0.2
        P[15:25, 3] = 0.1
        P[15:25, 4] = 0.9
        P[0, 3] = np.nan  # partial NaN inside detected block
        P[26, 3] = np.nan  # NaN inside undetected block (all other entries in G_VAR are 0)
        P[:, 5] = rng.uniform(0.0, 1.0, n_cells).astype(np.float32)  # unannotated blank gene_id

        obs = pd.DataFrame(index=[f"c{i}" for i in range(n_cells)])
        tx_var = pd.DataFrame(
            {"gene_id": ["G_CONST", "G_CONST", "G_CONST", "G_VAR", "G_VAR", "", "G_ZERO"]},
            index=[f"t{i}" for i in range(7)],
        )
        gene = AnnData(
            X=sp.csr_matrix(np.full((n_cells, 3), 10.0, dtype=np.float32)),
            obs=obs, var=pd.DataFrame(index=["G_CONST", "G_VAR", "G_ZERO"]),
        )
        tx_sp = AnnData(X=sp.csr_matrix(P.shape, dtype=np.float32), obs=obs, var=tx_var.copy())
        tx_sp.layers["proportion"] = sp.csr_matrix(P)
        tx_dn = AnnData(X=sp.csr_matrix(P.shape, dtype=np.float32), obs=obs, var=tx_var.copy())
        tx_dn.layers["proportion"] = P.copy()

        ld_sp = LongData({"gene": gene.copy(), "transcript": tx_sp})
        ld_dn = LongData({"gene": gene.copy(), "transcript": tx_dn})
        pp.highly_variable_isoforms(ld_sp, n_top=10, min_mean_gene_count=0)
        pp.highly_variable_isoforms(ld_dn, n_top=10, min_mean_gene_count=0)

        # Sparse and dense ranks must match identically; unannotated (t5) and unobserved (t6) excluded.
        np.testing.assert_array_equal(
            ld_sp.mod["transcript"].var["hvi_rank"].to_numpy(),
            ld_dn.mod["transcript"].var["hvi_rank"].to_numpy(),
        )
        assert not ld_sp.mod["transcript"].var.loc["t5", "highly_variable"]
        assert not ld_sp.mod["transcript"].var.loc["t6", "highly_variable"]
        assert list(ld_sp.mod["transcript"].var["hvi_rank"].loc[["t3", "t4"]]) == [0, 1]

        # Direct check that constant float32(1/3) variance is >= 0 and matches nanvar.
        from sclr._resolvers import resolve_gene_groups
        from sclr.pp.hvi import _sparse_within_gene_variance

        groups = resolve_gene_groups(tx_sp)
        scores_sp, _, _ = _sparse_within_gene_variance(tx_sp.layers["proportion"], groups)
        ref = nan_undetected_composition(P, groups)
        assert np.all(scores_sp[:3] >= 0.0)
        np.testing.assert_allclose(scores_sp[:5], np.nanvar(ref[:, :5], axis=0), rtol=1e-12, atol=1e-14)

    def test_hvi_n_top_zero_and_log1p_guard(self):
        ld = make_ldata(10, {"G1": 2, "G2": 2}, seed=0)
        pp.normalize_proportion(ld)
        pp.highly_variable_isoforms(ld, n_top=0, min_mean_gene_count=0)
        assert int(ld.mod["transcript"].var["highly_variable"].sum()) == 0
        assert (ld.mod["transcript"].var["hvi_rank"] == -1).all()
        with pytest.raises(ValueError, match="n_top"):
            pp.highly_variable_isoforms(ld, n_top=-1)

        pp.backup_counts(ld, modality="gene")
        pp.log1p(ld, modality="gene")
        with pytest.raises(ValueError, match="log-transformed"):
            pp.highly_variable_isoforms(ld, min_mean_gene_count=1)
        pp.highly_variable_isoforms(ld, min_mean_gene_count=1, gene_counts_layer="counts")
        assert "highly_variable" in ld.mod["transcript"].var.columns


# ---------------------------------------------------------------------------
# 3. UTR3, full_length_ratio, isoform_state
# ---------------------------------------------------------------------------


class TestQuantificationAudit:
    def test_utr3_sparse_matches_dense_and_warns_on_negative_span(self):
        from tests._fixtures.planted import utr3_longdata

        ld_sp = utr3_longdata(n_cells=25, seed=2)
        pp.utr3_lengths(ld_sp, key_added="custom_utr")
        ld_dn = ld_sp.copy()
        ld_dn.mod["transcript"].X = ld_dn.mod["transcript"].X.toarray()
        pp.utr3_length_matrix(ld_sp, utr3_key="custom_utr", key_added="u_mat")
        pp.utr3_length_matrix(ld_dn, utr3_key="custom_utr", key_added="u_mat")
        np.testing.assert_allclose(
            ld_sp.mod["gene"].layers["u_mat"], ld_dn.mod["gene"].layers["u_mat"], rtol=1e-12, equal_nan=True,
        )

        # Corrupt one transcript end < gene start to test negative-span warning -> NaN.
        ld_bad = utr3_longdata(n_cells=10, seed=1)
        ld_bad.catalog.transcripts.loc["tx_A1", "end"] = 500
        with pytest.warns(UserWarning, match="negative 3' UTR"):
            pp.utr3_lengths(ld_bad)
        assert np.isnan(ld_bad.mod["transcript"].var.loc["tx_A1", "utr3_length"])

    def test_full_length_ratio_sparse_vs_dense_and_validation(self):
        ld = make_ldata(6, {"G1": 2, "G2": 2}, seed=3)
        tx = ld.mod["transcript"]
        tot = np.array([[10, 0, 5, 2], [0, 0, 0, 0], [4, 8, 1, 3], [2, 2, 0, 1], [6, 1, 0, 0], [9, 3, 2, 4]], dtype=np.float32)
        fl = np.array([[5, 0, 5, 0], [0, 0, 0, 0], [2, 4, 0, 3], [0, 2, 0, 1], [3, 1, 0, 0], [9, 0, 1, 2]], dtype=np.float32)
        tx.layers["counts"] = sp.csr_matrix(tot)
        tx.layers["full_length_counts"] = sp.csr_matrix(fl)
        pp.full_length_ratio(ld, key_added="fl_sp")

        tx.layers["counts"] = tot
        tx.layers["full_length_counts"] = fl
        pp.full_length_ratio(ld, key_added="fl_dn")
        np.testing.assert_allclose(tx.layers["fl_sp"], tx.layers["fl_dn"], rtol=1e-6, equal_nan=True)

        tx.layers["counts"] = sp.csr_matrix(tot)
        bad_fl = fl.copy()
        bad_fl[0, 0] = 11.0
        tx.layers["full_length_counts"] = sp.csr_matrix(bad_fl)
        with pytest.raises(ValueError, match="exceeds"):
            pp.full_length_ratio(ld)

    def test_isoform_state_log1p_guard_and_catalog_fallback(self):
        ld = make_ldata(8, {"G1": 2, "G2": 2}, seed=0)
        cat = make_catalog({"G1_0": [(1, 100)], "G1_1": [(1, 200)], "G2_0": [(301, 400)], "G2_1": [(301, 500)]})
        ld.catalog = cat
        ld.mod["transcript"].var = ld.mod["transcript"].var.drop(columns=["gene_id"])
        pp.isoform_state(ld)
        assert "dominant_tx_id" in ld.mod["gene"].var.columns

        pp.log1p(ld, modality="transcript")
        with pytest.raises(ValueError, match="log-transformed"):
            pp.isoform_state(ld)


# ---------------------------------------------------------------------------
# 4. PSI, SCASL knn_impute_psi, coverage_profile
# ---------------------------------------------------------------------------


class TestPsiImputeCoverageAudit:
    def test_compute_psi_zero_cells_and_obsp_preserved(self):
        cat = make_se_catalog(detect_events=True)
        tx_ids = list(cat.transcripts.index)
        # Zero-cell edge case must not crash on coverage_min.
        gene0 = AnnData(X=sp.csr_matrix((0, 1), dtype=np.float32), obs=pd.DataFrame(index=[]), var=pd.DataFrame(index=["G1"]))
        tx0 = AnnData(
            X=sp.csr_matrix((0, len(tx_ids)), dtype=np.float32),
            obs=pd.DataFrame(index=[]),
            var=pd.DataFrame({"gene_id": ["G1"] * len(tx_ids)}, index=tx_ids),
        )
        ld0 = LongData({"gene": gene0, "transcript": tx0}, catalog=cat)
        attach_synthetic_junctions(ld0)
        pp.compute_psi(ld0, min_total=0)
        assert ld0.mod["event"].shape == (0, 1)
        assert len(ld0.mod["event"].var["coverage_min"]) == 1

        # Sparse obsp & int64 obsm survive compute_psi without error or densification.
        n = 12
        cells = [f"c{i}" for i in range(n)]
        rng = np.random.default_rng(0)
        gene = AnnData(X=sp.csr_matrix(rng.poisson(5, (n, 1)).astype(np.float32)), obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=["G1"]))
        tx = AnnData(
            X=sp.csr_matrix(rng.poisson(4, (n, len(tx_ids))).astype(np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame({"gene_id": ["G1"] * len(tx_ids)}, index=tx_ids),
        )
        ld = LongData({"gene": gene, "transcript": tx}, catalog=cat)
        attach_synthetic_junctions(ld)
        ld.obsm["int_tag"] = np.arange(n, dtype=np.int64)[:, None]
        ld.obsp["wnn_conn"] = sp.eye(n, format="csr", dtype=np.float32)
        pp.compute_psi(ld, min_total=0)
        assert sp.issparse(ld.obsp["wnn_conn"])
        assert ld.obsm["int_tag"].dtype == np.int64

    def test_knn_impute_identical_cells_gram_cancellation_and_range_guard(self):
        # Identical non-zero rows previously produced spurious non-zero Gram cancellation
        # distances (~1e-8) and wildly skewed weights instead of exact uniform 1/k.
        row = np.array([0.3, 0.7, 0.2, 0.9, 0.1, 0.6], dtype=np.float64)
        filled = np.tile(row, (10, 1))
        # Vary column 0 across cells so uniform average != single neighbor.
        filled[:, 0] = np.linspace(0.0, 0.9, 10)
        # Make rows 0..5 identical on cols 1..5 and row 0 identical to rows 1..5 everywhere!
        filled[:6] = row
        nan_mask = np.zeros_like(filled, dtype=bool)
        nan_mask[0, 0] = True
        out = _knn_impute_one_iter_scasl(filled, original_nan_mask=nan_mask, k=5)
        assert out[0, 0] == pytest.approx(row[0], abs=1e-14)

        # Row-mean prefill never alters observed entries even when out of bounds in helper test.
        raw = np.array([[0.2, np.nan], [0.8, 0.4], [0.5, 0.6]], dtype=np.float64)
        pref = _row_mean_prefill(raw, rng=np.random.default_rng(0), noise_std=0.05)
        np.testing.assert_array_equal(pref[~np.isnan(raw)], raw[~np.isnan(raw)])

        # knn_impute_psi rejects out-of-[0, 1] inputs and colliding layer names.
        ld = make_ldata(10, {"G1": 3}, seed=0)
        ld.mod["event"] = AnnData(
            X=np.full((10, 3), 2.5, dtype=np.float32),
            obs=pd.DataFrame(index=ld.obs_names),
            var=pd.DataFrame(index=["e1", "e2", "e3"]),
        )
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            pp.knn_impute_psi(ld, on="event", n_neighbors=3)
        ld.mod["event"].X = np.full((10, 3), 0.5, dtype=np.float32)
        with pytest.raises(ValueError, match="distinct"):
            pp.knn_impute_psi(ld, on="event", n_neighbors=3, layer_added="x", indicator_layer_added="x")
        # No-NaN fast path writes clean layer + all-zero psi_missing_mask.
        pp.knn_impute_psi(ld, on="event", n_neighbors=3)
        assert "psi_missing_mask" in ld.mod["event"].layers
        assert (ld.mod["event"].layers["psi_missing_mask"] == 0.0).all()

    def test_coverage_profile_intronic_read_does_not_poison_umi_dedup(self, tmp_path):
        # Intronic alignment at pos 150 precedes exonic alignment at pos 200 for the SAME (cell, UMI).
        # The intronic alignment must not add (cell, UMI) to seen[tx] and drop the exonic read!
        cat = make_catalog({"G1_0": [(101, 104), (201, 204)]}, strand="+")
        ld = make_ldata(1, {"G1": 1}, catalog=cat)
        ld.obs["raw_barcode"] = ["cell_a"]
        reads = [
            {"name": "intronic_first", "ref_start_0based": 150, "cigar": "3M", "cb": "cell_a", "ub": "umi1", "is_reverse": False},
            {"name": "exonic_second", "ref_start_0based": 200, "cigar": "4M", "cb": "cell_a", "ub": "umi1", "is_reverse": False},
        ]
        bam = write_bam(tmp_path / "intron_umi.bam", reads)
        ld.add_bam(str(bam), sample_name="sample")
        df = pp.coverage_profile(ld, n_bins=8, min_counts=1)
        # First 4 bases uncovered (0.0), last 4 bases covered (1.0).
        np.testing.assert_allclose(df["depth"].to_numpy(), [0, 0, 0, 0, 1, 1, 1, 1], atol=1e-6)

        with pytest.raises(ValueError, match="non-empty"):
            pp.coverage_profile(ld, transcripts=[], n_bins=8, min_counts=1)


# ---------------------------------------------------------------------------
# 5. MuData obsm/obsp survival, QC atomicity, harmonize, sync, aggregate, IO
# ---------------------------------------------------------------------------


class TestContainerLifecycleAudit:
    def test_mudata_int64_obsm_and_sparse_obsp_survive_filter_harmonize_sync(self):
        ld = make_ldata(20, {"G1": 2, "G2": 2, "G3": 2}, seed=5)
        n = ld.n_obs
        ld.obs["sample_name"] = ["S1"] * n
        ld.obs["raw_barcode"] = [f"RAW_{i}" for i in range(n)]
        ld.obsm["int_cluster"] = np.arange(n, dtype=np.int64)[:, None]
        ld.obsp["wnn_connectivities"] = sp.diags([1.0] * n, format="csr", dtype=np.float32)

        # 1. harmonize_barcodes preserves obs columns, int64 obsm, and sparse obsp!
        pp.harmonize_barcodes(ld, add_suffix="-1")
        assert list(ld.obs["sample_name"]) == ["S1"] * n
        assert list(ld.obs["raw_barcode"]) == [f"RAW_{i}" for i in range(n)]
        assert ld.obsm["int_cluster"].dtype == np.int64
        assert sp.issparse(ld.obsp["wnn_connectivities"])
        assert ld.obsp["wnn_connectivities"].shape == (n, n)

        # Atomic on partial-modality misalignment: nothing mutated!
        before_gene = list(ld.mod["gene"].obs_names)
        with pytest.raises(ValueError, match="out of alignment"):
            pp.harmonize_barcodes(ld, strip_suffix="-1", modalities=["gene"])
        assert list(ld.mod["gene"].obs_names) == before_gene

        # 2. filter_cells preserves int64 obsm and sparse obsp without densification!
        totals = np.asarray(ld.mod["gene"].X.sum(axis=1)).ravel()
        thr = int(np.median(totals)) + 1
        pp.filter_cells(ld, min_counts=thr)
        m = ld.n_obs
        assert 0 < m < n
        assert ld.obsm["int_cluster"].shape == (m, 1)
        assert ld.obsm["int_cluster"].dtype == np.int64
        assert sp.issparse(ld.obsp["wnn_connectivities"])
        assert ld.obsp["wnn_connectivities"].shape == (m, m)

        # 3. sync when mod['gene'] itself was permuted reorders global obs, obsm, obsp!
        perm = np.arange(m)[::-1]
        expected_raw = list(ld.obs["raw_barcode"].iloc[perm])
        expected_int = ld.obsm["int_cluster"][perm].copy()
        ld.mod["gene"]._inplace_subset_obs(perm)
        pp.sync(ld)
        assert list(ld.obs_names) == list(ld.mod["gene"].obs_names)
        assert list(ld.obs["raw_barcode"]) == expected_raw
        np.testing.assert_array_equal(ld.obsm["int_cluster"], expected_int)
        assert sp.issparse(ld.obsp["wnn_connectivities"])

    def test_qc_atomic_and_filter_object_pct_mito(self):
        ld = make_ldata(10, {"G1": 2, "G2": 2}, seed=0)
        with pytest.raises(ValueError, match="no genes match"):
            pp.compute_qc(ld)
        # Atomic: n_genes must NOT have been partially written before raising.
        assert "n_genes" not in ld.mod["gene"].obs.columns

        # Stale pct_mito is dropped when strict_mito=False finds no mito genes.
        ld.mod["gene"].obs["pct_mito"] = 5.0
        with pytest.warns(UserWarning, match="no genes match"):
            pp.compute_qc(ld, strict_mito=False)
        assert "pct_mito" not in ld.mod["gene"].obs.columns

        # Object-dtype pct_mito with None/pd.NA does not raise TypeError in filter_cells.
        ld.mod["gene"].obs["pct_mito"] = pd.Series([1.0, 2.0, None, 50.0, 3.0, pd.NA, 4.0, 60.0, 5.0, 6.0], index=ld.obs_names, dtype=object)
        pp.filter_cells(ld, max_pct_mito=10.0)
        assert ld.n_obs == 6

    def test_aggregate_handles_blank_gene_id_and_pops_log1p(self):
        ld = make_ldata(6, {"G1": 2, "G2": 2}, seed=1)
        gids = list(ld.mod["transcript"].var["gene_id"])
        gids[0] = ""  # mimics real SiT_CBS2 blank gene_id transcripts
        ld.mod["transcript"].var["gene_id"] = gids
        pp.log1p(ld, modality="gene")
        assert "log1p" in ld.mod["gene"].uns
        with pytest.warns(UserWarning, match="not present in mod"):
            pp.aggregate_tx_to_gene(ld)
        assert "log1p" not in ld.mod["gene"].uns

    def test_compute_psi_drops_optional_event_transcript_tuples_for_h5lr(self, tmp_path):
        import lrdata

        ld = make_ldata(6, {"G1": 2}, seed=3)
        genes = pd.DataFrame(
            {"chrom": ["chr1"], "start": [100], "end": [600], "strand": ["+"], "biotype": [""], "name": ["G1"]},
            index=pd.Index(["G1"], name="gene_id"),
        )
        txs = pd.DataFrame(
            {"gene_id": ["G1", "G1"], "chrom": ["chr1", "chr1"], "start": [100, 100], "end": [600, 600],
             "strand": ["+", "+"], "biotype": ["", ""], "length": [303, 202], "name": ["", ""], "support_level": ["", ""]},
            index=pd.Index(["tx1", "tx2"], name="tx_id"),
        )
        exons = pd.DataFrame([
            {"tx_id": "tx1", "exon_number": 1, "chrom": "chr1", "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "tx1", "exon_number": 2, "chrom": "chr1", "start": 300, "end": 400, "strand": "+"},
            {"tx_id": "tx1", "exon_number": 3, "chrom": "chr1", "start": 500, "end": 600, "strand": "+"},
            {"tx_id": "tx2", "exon_number": 1, "chrom": "chr1", "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "tx2", "exon_number": 2, "chrom": "chr1", "start": 500, "end": 600, "strand": "+"},
        ])
        jids = ["chr1:201-299:+", "chr1:401-499:+", "chr1:201-499:+"]
        juncs = pd.DataFrame(
            {"chrom": ["chr1"] * 3, "start": [201, 401, 201], "end": [299, 499, 499], "strand": ["+"] * 3,
             "gene_id": ["G1"] * 3, "gene_ids_all": [("G1",)] * 3, "donor_site": pd.array([201, 401, 201], dtype="Int64"),
             "acceptor_site": pd.array([299, 499, 499], dtype="Int64")},
            index=pd.Index(jids, name="junction_id"),
        )
        cat = TranscriptCatalog(
            genes=genes, transcripts=txs, exons=exons, junctions=juncs,
            tx2junctions=sp.csr_matrix([[True, True, False], [False, False, True]], dtype=bool),
        )
        cat.detect_events(include_transcripts=True)
        assert "inclusion_transcripts" in cat.events.columns
        ld.catalog = cat
        ld.mod["junction"] = AnnData(
            X=sp.csr_matrix(np.full((ld.n_obs, 3), 10.0, dtype=np.float32)),
            obs=pd.DataFrame(index=ld.obs_names.copy()),
            var=pd.DataFrame(index=jids),
        )
        pp.compute_psi(ld, min_total=5)
        assert "inclusion_transcripts" not in ld.mod["event"].var.columns
        assert "exclusion_transcripts" not in ld.mod["event"].var.columns
        out = tmp_path / "psi_tx.h5lr"
        lrdata.write_h5lr(out, ld)
        back = lrdata.read_h5lr(out)
        assert "event" in back.mod
        assert back.mod["event"].n_vars == 1

    def test_harmonize_ids_catalog_nan_preserved_and_float32_collapse(self):
        cells = ["c0", "c1"]
        tx = AnnData(
            X=sp.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["ENST01.1", "ENST01.2"]),
        )
        cat = TranscriptCatalog(
            genes=pd.DataFrame({"chrom": "chr1", "start": 1, "end": 100, "strand": "+", "biotype": "", "name": ""}, index=pd.Index(["ENSG01.1"], name="gene_id")),
            transcripts=pd.DataFrame({"gene_id": ["ENSG01.1", "ENSG01.1"], "chrom": "chr1", "start": 1, "end": 100, "strand": "+", "length": 100, "biotype": ""}, index=pd.Index(["ENST01.1", "ENST02.1"], name="tx_id")),
            exons=pd.DataFrame({"tx_id": ["ENST01.1", "ENST02.1"], "exon_number": 1, "chrom": "chr1", "start": 1, "end": 100}),
            junctions=pd.DataFrame({"chrom": ["chr1"], "start": [20], "end": [80], "strand": ["+"], "gene_id": [np.nan], "gene_ids_all": [()]}, index=pd.Index(["chr1:20-80:+"], name="junction_id")),
            tx2junctions=sp.csr_matrix((2, 1), dtype=bool),
        )
        ld = LongData({"transcript": tx}, catalog=cat)
        pp.harmonize_ids(ld)
        assert ld.catalog.transcripts.loc["ENST02", "gene_id"] == "ENSG01"
        assert pd.isna(ld.catalog.junctions["gene_id"].iloc[0])
        assert ld.mod["transcript"].X.dtype == np.float32
        np.testing.assert_array_equal(ld.mod["transcript"].X.toarray().ravel(), [3.0, 7.0])

    def test_attach_backup_refit_guards(self):
        ld = make_ldata(4, {"G1": 2}, seed=0)
        jc = AnnData(X=sp.csr_matrix(np.ones((4, 2), dtype=np.float32)), obs=pd.DataFrame(index=ld.obs_names), var=pd.DataFrame(index=["J1", "J2"]))
        ld.mod["junction"] = jc
        with pytest.raises(ValueError, match="duplicate"):
            pp.attach_junction_confidence(ld, pd.Series([0.5, 0.9], index=["J1", "J1"]))
        with pytest.raises(ValueError, match="infinite"):
            pp.attach_junction_confidence(ld, pd.Series([np.inf], index=["J1"]))

        # Repeat refit_quantification preserves original counts_detection & pops log1p.
        orig = ld.mod["transcript"].X.toarray().copy()
        pp.log1p(ld, modality="transcript")
        q1 = pd.DataFrame(np.ones((4, 2), dtype=np.float32) * 3.0, index=ld.obs_names, columns=ld.mod["transcript"].var_names)
        q2 = pd.DataFrame(np.ones((4, 2), dtype=np.float32) * 5.0, index=ld.obs_names, columns=ld.mod["transcript"].var_names)
        pp.refit_quantification(ld, q1)
        assert "log1p" not in ld.mod["transcript"].uns
        first_det = ld.mod["transcript"].layers["counts_detection"].toarray().copy()
        pp.refit_quantification(ld, q2)
        np.testing.assert_array_equal(ld.mod["transcript"].layers["counts_detection"].toarray(), first_det)

        # Duplicate cell barcodes in quant rejected.
        bad_q = pd.DataFrame(np.ones((4, 2), dtype=np.float32), index=["c0", "c0", "c2", "c3"], columns=ld.mod["transcript"].var_names)
        with pytest.raises(ValueError, match="cell barcode"):
            pp.refit_quantification(ld, bad_q)
        _ = orig
