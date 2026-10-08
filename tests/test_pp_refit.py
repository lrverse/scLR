"""Tests for ``sclr.pp.refit_quantification``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, pp

_DET = np.array([[10, 0, 5, 1], [0, 8, 3, 0], [4, 4, 0, 2]], dtype=np.float32)
_REFIT = np.array([[20.0, 0.5, 10.0, 0.0], [0.5, 16.0, 6.0, 1.0], [8.0, 8.0, 0.5, 4.0]], dtype=np.float32)


def _make_ld():
    obs = pd.DataFrame(index=["c1", "c2", "c3"])
    gene = AnnData(X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)), obs=obs, var=pd.DataFrame(index=["G1"]))
    tx = AnnData(
        X=sp.csr_matrix(_DET), obs=obs,
        var=pd.DataFrame({"gene_id": ["G1"] * 4}, index=["T1", "T2", "T3", "T4"]),
    )
    return LongData({"gene": gene, "transcript": tx})


def _df(values, cells=("c1", "c2", "c3"), txs=("T1", "T2", "T3", "T4")):
    return pd.DataFrame(np.asarray(values, dtype=np.float32), index=list(cells), columns=list(txs))


def _arr(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


class TestReplace:
    def test_anndata_input(self):
        ld = _make_ld()
        quant = AnnData(X=sp.csr_matrix(_REFIT), obs=pd.DataFrame(index=["c1", "c2", "c3"]),
                        var=pd.DataFrame(index=["T1", "T2", "T3", "T4"]))
        pp.refit_quantification(ld, quant)
        tx = ld.mod["transcript"]
        np.testing.assert_allclose(_arr(tx.X), _REFIT, rtol=1e-5)
        np.testing.assert_array_equal(_arr(tx.layers["counts_detection"]), _DET)
        np.testing.assert_allclose(_arr(tx.layers["em_counts"]), _REFIT, rtol=1e-5)
        assert tx.var["refit_quantified"].all()
        assert tx.uns["refit_quantification"]["n_unknown_tx_dropped"] == 0

    def test_dataframe_input(self):
        ld = _make_ld()
        pp.refit_quantification(ld, _df([[20, 0, 10, 0], [0, 16, 6, 1], [8, 8, 0, 4]]))
        assert _arr(ld.mod["transcript"].layers["em_counts"])[0, 0] == 20

    def test_unknown_tx_dropped_on_request(self):
        ld = _make_ld()
        quant = _df([[1, 2, 3], [4, 5, 6], [7, 8, 9]], txs=("T1", "T2", "T_NEW"))
        with pytest.warns(UserWarning, match="not quantified"):
            pp.refit_quantification(ld, quant, drop_unknown_tx=True)
        new_X = _arr(ld.mod["transcript"].X)
        assert list(new_X[:, 0]) == [1.0, 4.0, 7.0]
        assert list(new_X[:, 2]) == [0.0, 0.0, 0.0]
        assert ld.mod["transcript"].uns["refit_quantification"]["n_unknown_tx_dropped"] == 1
        assert list(ld.mod["transcript"].var["refit_quantified"]) == [True, True, False, False]

    def test_unknown_tx_default_raises(self):
        with pytest.raises(ValueError, match="drop_unknown_tx"):
            pp.refit_quantification(_make_ld(), _df([[1, 2, 3], [4, 5, 6], [7, 8, 9]], txs=("T1", "T2", "T_NEW")))

    def test_partial_cell_overlap_raises(self):
        with pytest.raises(ValueError, match="covers"):
            pp.refit_quantification(_make_ld(), _df([[1, 2, 3, 4], [5, 6, 7, 8]], cells=("c1", "c2")))

    def test_cell_order_reversed_handled(self):
        ld = _make_ld()
        pp.refit_quantification(ld, _df([[7, 8, 9, 10], [4, 5, 6, 7], [1, 2, 3, 4]], cells=("c3", "c2", "c1")))
        new_X = _arr(ld.mod["transcript"].X)
        np.testing.assert_array_equal(new_X[0], [1, 2, 3, 4])
        np.testing.assert_array_equal(new_X[2], [7, 8, 9, 10])

    def test_bad_quant_type_raises(self):
        with pytest.raises(TypeError, match="quant"):
            pp.refit_quantification(_make_ld(), "not a matrix")

    def test_copy_returns_new_object(self):
        ld = _make_ld()
        new = pp.refit_quantification(ld, _df([[20, 0, 10, 0], [0, 16, 6, 1], [8, 8, 0, 4]]), copy=True)
        assert new is not ld
        assert "em_counts" in new.mod["transcript"].layers
        assert "em_counts" not in ld.mod["transcript"].layers
