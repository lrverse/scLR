"""Tests for ``sclr.pp.refit_quantification``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pp as pp
from sclr import LongData


def _make_ld_for_refit():
    """3 cells × 4 transcripts → standard detection-aware fixture."""
    cells = ["c1", "c2", "c3"]
    tx_ids = ["T1", "T2", "T3", "T4"]
    obs = pd.DataFrame(index=cells)
    gene = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G1"]),
    )
    # Detection counts: integer.
    det = np.array([
        [10, 0, 5, 1],
        [0, 8, 3, 0],
        [4, 4, 0, 2],
    ], dtype=np.float32)
    tx = AnnData(
        X=sp.csr_matrix(det),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["G1"] * 4}, index=tx_ids),
    )
    return LongData({"gene": gene, "transcript": tx})


# ---------------------------------------------------------------------------
# mode='replace'
# ---------------------------------------------------------------------------


class TestReplaceMode:
    def test_basic_replace_with_anndata(self):
        ld = _make_ld_for_refit()
        refit = np.array([
            [20.0, 0.5, 10.0, 0.0],
            [0.5, 16.0, 6.0, 1.0],
            [8.0, 8.0, 0.5, 4.0],
        ], dtype=np.float32)
        quant = AnnData(
            X=sp.csr_matrix(refit),
            obs=pd.DataFrame(index=["c1", "c2", "c3"]),
            var=pd.DataFrame(index=["T1", "T2", "T3", "T4"]),
        )
        pp.refit_quantification(ld, quant, mode="replace")
        # .X is now the refit
        new_X = ld.mod['transcript'].X.toarray() if sp.issparse(ld.mod['transcript'].X) else np.asarray(ld.mod['transcript'].X)
        np.testing.assert_allclose(new_X, refit, rtol=1e-5)
        # Detection counts preserved in layer
        det = ld.mod['transcript'].layers["counts_detection"]
        det_arr = det.toarray() if sp.issparse(det) else np.asarray(det)
        np.testing.assert_array_equal(
            det_arr,
            np.array([[10, 0, 5, 1], [0, 8, 3, 0], [4, 4, 0, 2]],
                     dtype=np.float32),
        )
        # em_counts layer carries the refit
        em = ld.mod['transcript'].layers["em_counts"]
        em_arr = em.toarray() if sp.issparse(em) else np.asarray(em)
        np.testing.assert_allclose(em_arr, refit, rtol=1e-5)
        # uns metadata recorded
        meta = ld.mod['transcript'].uns["refit_quantification"]
        assert meta["mode"] == "replace"
        assert meta["n_overlap_cells"] == 3
        assert meta["n_unknown_tx_dropped"] == 0

    def test_dataframe_input(self):
        ld = _make_ld_for_refit()
        refit_df = pd.DataFrame(
            np.array([[20, 0, 10, 0], [0, 16, 6, 1], [8, 8, 0, 4]],
                     dtype=np.float32),
            index=["c1", "c2", "c3"],
            columns=["T1", "T2", "T3", "T4"],
        )
        pp.refit_quantification(ld, refit_df, mode="replace")
        # No crash; em_counts has refit.
        em = ld.mod['transcript'].layers["em_counts"]
        em_arr = em.toarray() if sp.issparse(em) else np.asarray(em)
        assert em_arr[0, 0] == 20

    def test_partial_tx_overlap_with_drop(self):
        ld = _make_ld_for_refit()
        # quant adds a transcript T_NEW not in the detection catalog.
        refit_df = pd.DataFrame(
            np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32),
            index=["c1", "c2", "c3"],
            columns=["T1", "T2", "T_NEW"],
        )
        pp.refit_quantification(
            ld, refit_df, mode="replace", drop_unknown_tx=True,
        )
        # T_NEW silently dropped; T3, T4 columns get 0 (no quant for them).
        new_X = ld.mod['transcript'].X.toarray()
        # T1 col gets refit value 1/4/7
        assert list(new_X[:, 0]) == [1.0, 4.0, 7.0]
        # T3 col (not in quant) -> 0
        assert list(new_X[:, 2]) == [0.0, 0.0, 0.0]
        # n_unknown_tx_dropped counted
        assert ld.mod['transcript'].uns["refit_quantification"]["n_unknown_tx_dropped"] == 1

    def test_unknown_tx_default_raises(self):
        ld = _make_ld_for_refit()
        refit_df = pd.DataFrame(
            np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32),
            index=["c1", "c2", "c3"],
            columns=["T1", "T2", "T_NEW"],
        )
        with pytest.raises(ValueError, match=r"NOT in ldata\.mod\['transcript'\]\.var_names"):
            pp.refit_quantification(ld, refit_df, mode="replace")

    def test_no_cell_overlap_raises(self):
        ld = _make_ld_for_refit()
        refit_df = pd.DataFrame(
            np.array([[1, 2, 3, 4]], dtype=np.float32),
            index=["foreign_cell"],
            columns=["T1", "T2", "T3", "T4"],
        )
        with pytest.raises(ValueError, match="no cell overlap"):
            pp.refit_quantification(ld, refit_df, mode="replace")

    def test_partial_cell_overlap_raises(self):
        ld = _make_ld_for_refit()
        # Only 2 of 3 cells in quant
        refit_df = pd.DataFrame(
            np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32),
            index=["c1", "c2"],
            columns=["T1", "T2", "T3", "T4"],
        )
        with pytest.raises(ValueError, match="quant matrix covers"):
            pp.refit_quantification(ld, refit_df, mode="replace")

    def test_cell_order_reversed_handled(self):
        ld = _make_ld_for_refit()
        # quant cells in reverse order; reader must align.
        refit_df = pd.DataFrame(
            np.array([[7, 8, 9, 10], [4, 5, 6, 7], [1, 2, 3, 4]],
                     dtype=np.float32),
            index=["c3", "c2", "c1"],
            columns=["T1", "T2", "T3", "T4"],
        )
        pp.refit_quantification(ld, refit_df, mode="replace")
        new_X = ld.mod['transcript'].X.toarray()
        # c1 row of the result should match the LAST row of the quant df.
        np.testing.assert_array_equal(new_X[0], [1, 2, 3, 4])
        np.testing.assert_array_equal(new_X[2], [7, 8, 9, 10])


# ---------------------------------------------------------------------------
# mode='weighted_avg'
# ---------------------------------------------------------------------------


class TestWeightedAvgMode:
    def test_equal_weights_default(self):
        ld = _make_ld_for_refit()
        refit = np.array([
            [20.0, 0.0, 10.0, 0.0],
            [0.0, 16.0, 6.0, 0.0],
            [8.0, 8.0, 0.0, 4.0],
        ], dtype=np.float32)
        quant = AnnData(
            X=sp.csr_matrix(refit),
            obs=pd.DataFrame(index=["c1", "c2", "c3"]),
            var=pd.DataFrame(index=["T1", "T2", "T3", "T4"]),
        )
        pp.refit_quantification(ld, quant, mode="weighted_avg")
        # Equal blend: result = 0.5*det + 0.5*refit
        det = np.array([
            [10, 0, 5, 1], [0, 8, 3, 0], [4, 4, 0, 2],
        ], dtype=np.float32)
        expected = 0.5 * det + 0.5 * refit
        new_X = ld.mod['transcript'].X.toarray() if sp.issparse(ld.mod['transcript'].X) else np.asarray(ld.mod['transcript'].X)
        np.testing.assert_allclose(new_X, expected, rtol=1e-5)

    def test_infreps_3d_bootstraps(self):
        ld = _make_ld_for_refit()
        refit = np.array([
            [20.0, 0.0, 10.0, 0.0],
            [0.0, 16.0, 6.0, 0.0],
            [8.0, 8.0, 0.0, 4.0],
        ], dtype=np.float32)
        quant = AnnData(
            X=sp.csr_matrix(refit),
            obs=pd.DataFrame(index=["c1", "c2", "c3"]),
            var=pd.DataFrame(index=["T1", "T2", "T3", "T4"]),
        )
        rng = np.random.default_rng(0)
        # Low-variance bootstrap reps centered on refit.
        infreps = refit[None, :, :] + rng.normal(0, 0.5, (5,) + refit.shape)
        pp.refit_quantification(
            ld, quant, mode="weighted_avg", infreps=infreps,
        )
        # No exceptions, em_counts intact.
        em = ld.mod['transcript'].layers["em_counts"]
        em_arr = em.toarray() if sp.issparse(em) else np.asarray(em)
        np.testing.assert_allclose(em_arr, refit, rtol=1e-5)

    def test_infreps_shape_mismatch_raises(self):
        ld = _make_ld_for_refit()
        refit_df = pd.DataFrame(
            np.ones((3, 4), dtype=np.float32),
            index=["c1", "c2", "c3"],
            columns=["T1", "T2", "T3", "T4"],
        )
        bad_infreps = np.ones((10, 10), dtype=np.float32)  # wrong shape
        with pytest.raises(ValueError, match="shape"):
            pp.refit_quantification(
                ld, refit_df, mode="weighted_avg", infreps=bad_infreps,
            )


# ---------------------------------------------------------------------------
# General error paths
# ---------------------------------------------------------------------------


class TestErrors:
    def test_unknown_mode_raises(self):
        ld = _make_ld_for_refit()
        with pytest.raises(ValueError, match="mode="):
            pp.refit_quantification(
                ld, pd.DataFrame(np.zeros((3, 4)),
                                 index=["c1", "c2", "c3"],
                                 columns=["T1", "T2", "T3", "T4"]),
                mode="bogus",
            )

    def test_bad_quant_type_raises(self):
        ld = _make_ld_for_refit()
        with pytest.raises(ValueError, match="quant must be"):
            pp.refit_quantification(ld, "not a matrix", mode="replace")

    def test_copy_returns_new_object(self):
        ld = _make_ld_for_refit()
        refit_df = pd.DataFrame(
            np.array([[20, 0, 10, 0], [0, 16, 6, 1], [8, 8, 0, 4]],
                     dtype=np.float32),
            index=["c1", "c2", "c3"],
            columns=["T1", "T2", "T3", "T4"],
        )
        new = pp.refit_quantification(ld, refit_df, mode="replace", copy=True)
        assert new is not ld
        assert "em_counts" in new.mod["transcript"].layers
        assert "em_counts" not in ld.mod['transcript'].layers
