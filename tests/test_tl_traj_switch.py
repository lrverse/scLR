"""Tests for ``sclr.tl.traj_switch`` on binomial trajectories with planted switches."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, tl


def _make_switching_gene(*, pt, switch_at, rng, n_total_mean=15.0, sharpness=18.0):
    """Per-cell (a, b) counts; P(A read) follows a logistic curve centred at switch_at."""
    p_a = 1.0 / (1.0 + np.exp(sharpness * (pt - switch_at)))
    n = np.maximum(1, rng.poisson(n_total_mean, len(pt)))
    a = rng.binomial(n, p_a)
    return a, n - a


def _make_flat_gene(*, pt, p_a, n_total_mean, rng):
    n = np.maximum(1, rng.poisson(n_total_mean, len(pt)))
    a = rng.binomial(n, p_a)
    return a, n - a


def _build_ldata(*, gene_specs, pt, lineage_labels=None) -> LongData:
    n_cells = len(pt)
    cells = [f"c_{i}" for i in range(n_cells)]
    tx_ids, gene_ids, cols = [], [], []
    for gid, a, b in gene_specs:
        tx_ids.extend([f"{gid}_a", f"{gid}_b"])
        gene_ids.extend([gid, gid])
        cols.extend([a.astype(np.float32), b.astype(np.float32)])
    obs = pd.DataFrame({"pt": pt}, index=cells)
    if lineage_labels is not None:
        obs["lineage"] = pd.Categorical(
            lineage_labels, categories=list(pd.unique(lineage_labels)),
        )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.column_stack(cols)), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    genes = [g for g, _, _ in gene_specs]
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, len(genes)), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=genes),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


@pytest.fixture
def ldata_simple_switch():
    """200 cells, one lineage: G_sw switches at t = 0.5, G_flat does not."""
    rng = np.random.default_rng(42)
    pt = rng.uniform(0.0, 1.0, 200)
    a_sw, b_sw = _make_switching_gene(pt=pt, switch_at=0.5, rng=rng)
    a_fl, b_fl = _make_flat_gene(pt=pt, p_a=0.85, n_total_mean=15, rng=rng)
    return _build_ldata(gene_specs=[("G_sw", a_sw, b_sw), ("G_flat", a_fl, b_fl)], pt=pt)


@pytest.fixture
def ldata_two_lineage():
    """120 cells in two lineages of 60; G_neuron_only switches in 'neuron' only."""
    rng = np.random.default_rng(7)
    n_per = 60
    pt_n = rng.uniform(0.0, 1.0, n_per)
    pt_a = rng.uniform(0.0, 1.0, n_per)
    lineage = np.array(["neuron"] * n_per + ["astro"] * n_per)

    def both(fn_n, fn_a):
        a_n, b_n = fn_n()
        a_a, b_a = fn_a()
        return np.concatenate([a_n, a_a]), np.concatenate([b_n, b_a])

    sw = lambda pt: (lambda: _make_switching_gene(pt=pt, switch_at=0.5, rng=rng))  # noqa: E731
    fl = lambda pt: (lambda: _make_flat_gene(pt=pt, p_a=0.85, n_total_mean=15, rng=rng))  # noqa: E731
    g1 = both(sw(pt_n), fl(pt_a))
    g2 = both(sw(pt_n), sw(pt_a))
    g3 = both(fl(pt_n), fl(pt_a))
    return _build_ldata(
        gene_specs=[("G_neuron_only", *g1), ("G_shared", *g2), ("G_flat_both", *g3)],
        pt=np.concatenate([pt_n, pt_a]), lineage_labels=lineage,
    )


class TestDetection:
    def test_writes_payload(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        payload = ldata_simple_switch.mod["gene"].uns["traj_switch"]
        assert "params" in payload
        res = payload["tables"]["results"]
        assert res.index.names == ["gene_id", "lineage"]
        assert set(res.index.get_level_values("lineage")) == {"all"}

    def test_switching_gene_is_flagged_and_significant(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        row = res.loc[("G_sw", "all")]
        assert bool(row["is_switched"]) is True
        assert row["p_adj"] < 1e-5
        assert bool(row["significant"])
        assert row["incumbent_isoform_id"] == "G_sw_a"
        assert row["challenger_isoform_id"] == "G_sw_b"
        assert row["delta_pi"] > 0

    def test_flat_gene_is_not_switched(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        row = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"].loc[("G_flat", "all")]
        assert bool(row["is_switched"]) is False
        assert np.isnan(row["p_value"])
        assert np.isnan(row["switch_point_pseudotime"])


class TestSwitchPoint:
    @pytest.mark.parametrize(("smoothing", "tol_bins"), [("savgol", 2), ("none", 4)])
    def test_localisation(self, ldata_simple_switch, smoothing, tol_bins):
        tl.traj_switch(
            ldata_simple_switch, pseudotime_key="pt",
            n_pseudotime_bins=20, smoothing=smoothing,
        )
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert abs(res.loc[("G_sw", "all"), "switch_point_pseudotime"] - 0.5) < tol_bins / 20


class TestMultiLineage:
    def test_branch_specific_switch(self, ldata_two_lineage):
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert set(res.index.get_level_values("lineage")) == {"neuron", "astro"}
        switched = res["is_switched"].astype(bool)
        assert switched.loc[("G_neuron_only", "neuron")]
        assert not switched.loc[("G_neuron_only", "astro")]
        assert switched.loc[("G_shared", "neuron")]
        assert switched.loc[("G_shared", "astro")]
        assert not switched.loc[("G_flat_both", "neuron")]
        assert not switched.loc[("G_flat_both", "astro")]

    def test_bh_applied_per_lineage(self, ldata_two_lineage):
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        for lin in ("neuron", "astro"):
            assert res.loc[("G_shared", lin), "p_adj"] < 1e-3

    def test_too_few_cells_in_lineage_warns_and_skips(self, ldata_two_lineage):
        with pytest.warns(UserWarning, match="min_cells_per_gene_per_lineage"):
            tl.traj_switch(
                ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage",
                min_cells_per_gene_per_lineage=100,
            )
        assert ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"].empty


class TestValidation:
    def test_pseudotime_key_missing(self, ldata_simple_switch):
        with pytest.raises(KeyError, match="not_a_col"):
            tl.traj_switch(ldata_simple_switch, pseudotime_key="not_a_col")

    def test_pseudotime_key_non_numeric(self, ldata_simple_switch):
        ldata_simple_switch.mod["gene"].obs["str_col"] = "A"
        with pytest.raises(ValueError, match="numeric"):
            tl.traj_switch(ldata_simple_switch, pseudotime_key="str_col")

    def test_min_cells_floor(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="min_cells_per_gene_per_lineage"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt", min_cells_per_gene_per_lineage=5,
            )

    def test_too_few_bins(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="n_pseudotime_bins"):
            tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", n_pseudotime_bins=2)

    def test_unknown_smoothing_method(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="smoothing"):
            tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", smoothing="lowess")

    def test_layer_missing(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="not_a_layer"):
            tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", layer="not_a_layer")


class TestEdgeCases:
    def test_single_transcript_gene_skipped(self):
        rng = np.random.default_rng(3)
        n_cells = 100
        pt = rng.uniform(0, 1, n_cells)
        obs = pd.DataFrame({"pt": pt}, index=[f"c_{i}" for i in range(n_cells)])
        tx_ad = AnnData(
            X=sp.csr_matrix(rng.poisson(10, (n_cells, 1)).astype(np.float32)),
            obs=obs.copy(), var=pd.DataFrame({"gene_id": ["G_lone"]}, index=["G_lone_t1"]),
        )
        gene_ad = AnnData(
            X=sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32)),
            obs=obs.copy(), var=pd.DataFrame(index=["G_lone"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        tl.traj_switch(ld, pseudotime_key="pt")
        assert ld.mod["gene"].uns["traj_switch"]["tables"]["results"].empty

    def test_nan_pseudotime_cells_excluded(self, ldata_simple_switch):
        n = ldata_simple_switch.n_obs
        pt = ldata_simple_switch.mod["gene"].obs["pt"].to_numpy().copy()
        pt[:20] = np.nan
        ldata_simple_switch.mod["gene"].obs["pt"] = pt
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        summary = ldata_simple_switch.mod["gene"].uns["traj_switch"]["summary"]
        assert summary["n_cells_per_lineage"]["all"] == n - 20

    def test_random_state_is_reproducible(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", random_state=3, key_added="a")
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", random_state=3, key_added="b")
        pd.testing.assert_frame_equal(
            ldata_simple_switch.mod["gene"].uns["a"]["tables"]["results"],
            ldata_simple_switch.mod["gene"].uns["b"]["tables"]["results"],
        )

    def test_copy_returns_new_object(self, ldata_simple_switch):
        new = tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", copy=True)
        assert new is not ldata_simple_switch
        assert "traj_switch" in new.mod["gene"].uns
        assert "traj_switch" not in ldata_simple_switch.mod["gene"].uns
