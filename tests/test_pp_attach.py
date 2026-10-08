"""Tests for ``pp.attach_tcc``, ``pp.attach_junction_confidence`` and ``pp.full_length_ratio``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import pp
from tests._fixtures.builders import make_ldata


def _ld():
    """Three cells; G1 and G2 with two isoforms each."""
    return make_ldata(3, {"G1": 2, "G2": 2}, seed=0)


class TestAttachTcc:
    def test_anndata_input(self):
        ld = _ld()
        tx = ld.mod["transcript"]
        tcc = AnnData(
            X=sp.csr_matrix(np.full((3, 4), 7, dtype=np.float32)),
            obs=pd.DataFrame(index=tx.obs_names), var=pd.DataFrame(index=tx.var_names),
        )
        pp.attach_tcc(ld, tcc)
        assert "tcc" in tx.layers

    def test_var_mismatch_raises(self):
        ld = _ld()
        bad = AnnData(
            X=sp.csr_matrix(np.ones((3, 4), dtype=np.float32)),
            obs=pd.DataFrame(index=ld.mod["transcript"].obs_names),
            var=pd.DataFrame(index=["X1", "X2", "X3", "X4"]),
        )
        with pytest.raises(ValueError, match="var_names"):
            pp.attach_tcc(ld, bad)


class TestAttachJunctionConfidence:
    @staticmethod
    def _ld_with_junctions():
        ld = _ld()
        jc_var = pd.DataFrame({
            "chrom": "chr1", "start": [201, 601, 201], "end": [499, 899, 899],
            "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False,
            "gene_id": "G1", "gene_ids_all": [["G1"]] * 3,
            "donor_site": [201, 601, 201], "acceptor_site": [499, 899, 899],
            "confidence": np.nan,
        }, index=["J1", "J2", "J3"])
        ld.mod["junction"] = AnnData(
            X=sp.csr_matrix(np.ones((3, 3), dtype=np.float32)),
            obs=pd.DataFrame(index=ld.mod["transcript"].obs_names), var=jc_var,
        )
        return ld

    def test_series_input(self):
        ld = self._ld_with_junctions()
        n = pp.attach_junction_confidence(ld, pd.Series({"J1": 0.9, "J3": 0.7}))
        assert n == 2
        conf = ld.mod["junction"].var["confidence"]
        assert conf.loc["J1"] == 0.9
        assert conf.loc["J3"] == 0.7
        assert pd.isna(conf.loc["J2"])

    def test_no_matching_id_raises(self):
        ld = self._ld_with_junctions()
        with pytest.raises(ValueError, match="none of the"):
            pp.attach_junction_confidence(ld, pd.Series({"nope": 0.5}))


class TestFullLengthRatio:
    def test_basic_compute(self):
        ld = _ld()
        tx = ld.mod["transcript"]
        tx.layers["counts"] = sp.csr_matrix(np.array(
            [[10, 10, 0, 0], [10, 10, 10, 10], [0, 0, 10, 10]], dtype=np.float32,
        ))
        tx.layers["full_length_counts"] = sp.csr_matrix(np.array(
            [[5, 0, 0, 0], [10, 8, 5, 5], [0, 0, 5, 5]], dtype=np.float32,
        ))
        pp.full_length_ratio(ld)
        ratio = tx.layers["full_length_ratio"]
        assert ratio[0, 0] == pytest.approx(0.5)
        assert np.isnan(ratio[0, 2])  # zero total

    def test_missing_layer_raises(self):
        with pytest.raises(ValueError, match="not found"):
            pp.full_length_ratio(_ld())
