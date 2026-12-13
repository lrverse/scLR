"""Tests for the ``contrasts=`` forms of ``sclr.tl.switch``."""

from __future__ import annotations

import numpy as np
import pytest

import sclr
from tests._fixtures.synthetic_longdata import make_synthetic_longdata


@pytest.fixture(scope="module")
def ld_sw():
    ld = make_synthetic_longdata(n_cells=400, n_genes=20, seed=42)
    sclr.pp.normalize_proportion(ld, modality="transcript")
    return ld


def _pair_counts(ld, key):
    df = ld.mod["gene"].uns[key]["tables"]["results"]
    return df.reset_index().groupby(["group_a", "group_b"]).size()


class TestSwitchContrasts:
    def test_pairwise_runs_every_pair(self, ld_sw):
        sclr.tl.switch(ld_sw, along="cell_type", contrasts="pairwise", key_added="sw_pw")
        # 4 cell types -> 6 unordered pairs
        assert len(_pair_counts(ld_sw, "sw_pw")) == 6

    def test_one_vs_rest_runs_k_minus_1(self, ld_sw):
        ref = ld_sw.mod["gene"].obs["cell_type"].unique()[0]
        sclr.tl.switch(
            ld_sw, along="cell_type", contrasts="one_vs_rest", ref_state=ref,
            min_delta_pi=0.0, key_added="sw_ovr",
        )
        pair_counts = _pair_counts(ld_sw, "sw_ovr")
        assert len(pair_counts) == 3
        assert all(a == ref for a, _b in pair_counts.index)

    def test_explicit_pair_list(self, ld_sw):
        states = list(ld_sw.mod["gene"].obs["cell_type"].unique())[:3]
        pairs = [(states[0], states[1]), (states[1], states[2])]
        sclr.tl.switch(ld_sw, along="cell_type", contrasts=pairs, key_added="sw_explicit")
        assert len(_pair_counts(ld_sw, "sw_explicit")) == 2

    def test_invalid_pair_rejected(self, ld_sw):
        with pytest.raises(ValueError, match="unknown labels"):
            sclr.tl.switch(
                ld_sw, along="cell_type", contrasts=[("not_a_state", "another_bad")],
            )


class TestSwitchValidation:
    def test_categorical_switch_detected(self):
        import scipy.sparse as sp

        from tests._fixtures.builders import make_ldata

        rng = np.random.default_rng(7)
        n = 30
        ld = make_ldata(n, {"G1": 2}, obs={"cluster": ["A"] * 15 + ["B"] * 15}, seed=7)
        X = np.zeros((n, 2), dtype=np.float32)
        X[:15, 0], X[:15, 1] = rng.poisson(40, 15), rng.poisson(4, 15)
        X[15:, 0], X[15:, 1] = rng.poisson(4, 15), rng.poisson(40, 15)
        ld.mod["transcript"].X = sp.csr_matrix(X)
        sclr.pp.normalize_proportion(ld)
        sclr.tl.switch(ld, along="cluster", ref_state="A", alt_state="B", min_delta_pi=0.1)
        res = ld.mod["gene"].uns["switch"]["tables"]["results"]
        assert "G1" in res.index.get_level_values("gene_id")
        assert bool(res.iloc[0]["is_switched"])

    def test_numeric_along_raises_pointing_to_traj_switch(self, ld_sw):
        ld = ld_sw.copy()
        ld.mod["gene"].obs["pt"] = np.linspace(0, 1, ld.n_obs)
        with pytest.raises(ValueError, match="traj_switch"):
            sclr.tl.switch(ld, along="pt", min_delta_pi=0.1)

    def test_missing_along_raises(self, ld_sw):
        with pytest.raises(KeyError, match="not_a_col"):
            sclr.tl.switch(ld_sw, along="not_a_col")
