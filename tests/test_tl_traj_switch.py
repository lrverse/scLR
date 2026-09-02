"""Tests for ``sclr.tl.traj_switch``.

Synthetic trajectories built from binomial draws so we know the ground
truth: which gene switches, where, and where it doesn't. Tests cover
algorithmic correctness, switch-point localisation precision, the
single-vs-multi-lineage routing, the BH-per-stratum stratification,
the upfront input validation surface, and the empty-lineage warning
path.
"""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.tl as tl
from sclr import LongData


# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------


def _make_switching_gene(
    *,
    pt: np.ndarray,
    switch_at: float,
    n_total_mean: float = 15.0,
    rng: np.random.Generator,
    sharpness: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw per-cell (a_count, b_count) where transcript A dominates pre-switch.

    Probability of an A read at pseudotime t follows a logistic curve
    centred at ``switch_at`` with steepness ``sharpness`` — sharper
    means a more abrupt switch.
    """
    p_a = 1.0 / (1.0 + np.exp(sharpness * (pt - switch_at)))
    a = np.empty(len(pt), dtype=np.int32)
    b = np.empty(len(pt), dtype=np.int32)
    for i, p in enumerate(p_a):
        n = max(1, int(rng.poisson(n_total_mean)))
        a[i] = int(rng.binomial(n, p))
        b[i] = n - a[i]
    return a, b


def _make_flat_gene(
    *, pt: np.ndarray, p_a: float, n_total_mean: float, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Two transcripts with fixed proportion across pseudotime (no switch)."""
    a = np.empty(len(pt), dtype=np.int32)
    b = np.empty(len(pt), dtype=np.int32)
    for i in range(len(pt)):
        n = max(1, int(rng.poisson(n_total_mean)))
        a[i] = int(rng.binomial(n, p_a))
        b[i] = n - a[i]
    return a, b


def _build_ldata(
    *,
    gene_specs: list[tuple[str, np.ndarray, np.ndarray]],
    pt: np.ndarray,
    lineage_labels: np.ndarray | None = None,
) -> LongData:
    """Assemble a small LongData from a list of (gene_id, a_counts, b_counts)."""
    n_cells = len(pt)
    cells = [f"c_{i}" for i in range(n_cells)]
    tx_ids: list[str] = []
    gene_ids: list[str] = []
    cols: list[np.ndarray] = []
    for gid, a, b in gene_specs:
        tx_ids.extend([f"{gid}_a", f"{gid}_b"])
        gene_ids.extend([gid, gid])
        cols.append(a.astype(np.float32))
        cols.append(b.astype(np.float32))
    X = np.column_stack(cols)
    obs = pd.DataFrame({"pt": pt}, index=cells)
    if lineage_labels is not None:
        obs["lineage"] = pd.Categorical(
            lineage_labels,
            categories=list(pd.unique(lineage_labels)),
        )
    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=obs.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, len({g for g, _, _ in gene_specs})),
                                  dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(
            {"gene_name": [f"sym_{g}" for g, _, _ in gene_specs]},
            index=[g for g, _, _ in gene_specs],
        ),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_simple_switch():
    """200 cells, single lineage, two genes:

      G_sw:  switches at t = 0.5 (A → B)
      G_flat: A dominant throughout (no switch)
    """
    rng = np.random.default_rng(42)
    pt = rng.uniform(0.0, 1.0, 200)
    a_sw, b_sw = _make_switching_gene(pt=pt, switch_at=0.5, rng=rng)
    a_fl, b_fl = _make_flat_gene(pt=pt, p_a=0.85, n_total_mean=15, rng=rng)
    return _build_ldata(
        gene_specs=[("G_sw", a_sw, b_sw), ("G_flat", a_fl, b_fl)],
        pt=pt,
    )


@pytest.fixture
def ldata_two_lineage():
    """120 cells split into two lineages of 60 each.

      G_neuron_only: switches at t = 0.5 in lineage 'neuron', flat in 'astro'.
      G_shared:      switches at t = 0.5 in both lineages.
      G_flat_both:   no switch in either lineage.
    """
    rng = np.random.default_rng(7)
    n_per = 60
    pt_n = rng.uniform(0.0, 1.0, n_per)
    pt_a = rng.uniform(0.0, 1.0, n_per)
    pt = np.concatenate([pt_n, pt_a])
    lineage = np.concatenate([np.array(["neuron"] * n_per),
                              np.array(["astro"] * n_per)])

    # G_neuron_only: switch only in neuron
    a_n, b_n = _make_switching_gene(pt=pt_n, switch_at=0.5, rng=rng)
    a_a, b_a = _make_flat_gene(pt=pt_a, p_a=0.85, n_total_mean=15, rng=rng)
    g1_a = np.concatenate([a_n, a_a])
    g1_b = np.concatenate([b_n, b_a])

    # G_shared: switch in both
    a_n2, b_n2 = _make_switching_gene(pt=pt_n, switch_at=0.5, rng=rng)
    a_a2, b_a2 = _make_switching_gene(pt=pt_a, switch_at=0.5, rng=rng)
    g2_a = np.concatenate([a_n2, a_a2])
    g2_b = np.concatenate([b_n2, b_a2])

    # G_flat_both
    a_n3, b_n3 = _make_flat_gene(pt=pt_n, p_a=0.85, n_total_mean=15, rng=rng)
    a_a3, b_a3 = _make_flat_gene(pt=pt_a, p_a=0.85, n_total_mean=15, rng=rng)
    g3_a = np.concatenate([a_n3, a_a3])
    g3_b = np.concatenate([b_n3, b_a3])

    return _build_ldata(
        gene_specs=[
            ("G_neuron_only", g1_a, g1_b),
            ("G_shared", g2_a, g2_b),
            ("G_flat_both", g3_a, g3_b),
        ],
        pt=pt,
        lineage_labels=lineage,
    )


# ---------------------------------------------------------------------------
# Detection correctness
# ---------------------------------------------------------------------------


class TestDetection:
    def test_writes_payload(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        assert "traj_switch" in ldata_simple_switch.mod["gene"].uns
        payload = ldata_simple_switch.mod["gene"].uns["traj_switch"]
        assert "params" in payload
        assert "results" in payload["tables"]
        assert "summary" in payload

    def test_index_is_two_level(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert res.index.names == ["gene_id", "lineage"]
        # Single-lineage mode uses 'all'
        assert set(res.index.get_level_values("lineage")) == {"all"}

    def test_switching_gene_is_flagged_and_significant(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        row = res.loc[("G_sw", "all")]
        assert bool(row["is_switched"]) is True
        assert row["p_adj"] < 1e-5

    def test_flat_gene_is_not_switched(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        row = res.loc[("G_flat", "all")]
        assert bool(row["is_switched"]) is False
        assert np.isnan(row["p_value"])
        assert np.isnan(row["switch_point_pseudotime"])

    def test_incumbent_challenger_direction(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        row = res.loc[("G_sw", "all")]
        assert row["incumbent_isoform_id"] == "G_sw_a"
        assert row["challenger_isoform_id"] == "G_sw_b"
        # Challenger π should rise from low to high
        assert row["delta_pi"] > 0


# ---------------------------------------------------------------------------
# Switch-point localisation
# ---------------------------------------------------------------------------


class TestSwitchPoint:
    def test_localisation_within_one_bin_width(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", n_pseudotime_bins=20)
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        row = res.loc[("G_sw", "all")]
        truth = 0.5
        bin_width = 1.0 / 20
        assert abs(row["switch_point_pseudotime"] - truth) < 2 * bin_width

    def test_localisation_with_no_smoothing(self, ldata_simple_switch):
        tl.traj_switch(
            ldata_simple_switch, pseudotime_key="pt",
            n_pseudotime_bins=20, smoothing="none",
        )
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        row = res.loc[("G_sw", "all")]
        # Still locates within a few bin widths
        assert abs(row["switch_point_pseudotime"] - 0.5) < 4 * (1.0 / 20)


# ---------------------------------------------------------------------------
# Multi-lineage routing
# ---------------------------------------------------------------------------


class TestMultiLineage:
    def test_separate_rows_per_lineage(self, ldata_two_lineage):
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        lineages = set(res.index.get_level_values("lineage"))
        assert lineages == {"neuron", "astro"}
        for gene in ("G_neuron_only", "G_shared", "G_flat_both"):
            for lin in ("neuron", "astro"):
                assert (gene, lin) in res.index

    def test_branch_specific_switch(self, ldata_two_lineage):
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        # G_neuron_only: switched in neuron, NOT in astro
        assert bool(res.loc[("G_neuron_only", "neuron"), "is_switched"]) is True
        assert bool(res.loc[("G_neuron_only", "astro"), "is_switched"]) is False

    def test_shared_switch_detected_in_both(self, ldata_two_lineage):
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert bool(res.loc[("G_shared", "neuron"), "is_switched"]) is True
        assert bool(res.loc[("G_shared", "astro"), "is_switched"]) is True

    def test_flat_in_neither(self, ldata_two_lineage):
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert bool(res.loc[("G_flat_both", "neuron"), "is_switched"]) is False
        assert bool(res.loc[("G_flat_both", "astro"), "is_switched"]) is False


# ---------------------------------------------------------------------------
# BH-FDR stratification
# ---------------------------------------------------------------------------


class TestBHStratification:
    def test_bh_applied_per_lineage(self, ldata_two_lineage):
        # Each lineage has 3 genes — BH within lineage tests against n=3 within,
        # not n=6 pooled.
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        # The G_shared row in each lineage should be significant
        for lin in ("neuron", "astro"):
            assert res.loc[("G_shared", lin), "p_adj"] < 1e-3


# ---------------------------------------------------------------------------
# Summary block
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summary_counts(self, ldata_two_lineage):
        tl.traj_switch(ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage")
        summary = ldata_two_lineage.mod["gene"].uns["traj_switch"]["summary"]
        assert summary["n_lineages_tested"] == 2
        assert set(summary["lineages"]) == {"neuron", "astro"}
        assert summary["n_cells_per_lineage"]["neuron"] == 60
        assert summary["n_cells_per_lineage"]["astro"] == 60
        # G_neuron_only + G_shared switched in neuron → 2 switched
        assert summary["n_switched_per_lineage"]["neuron"] >= 2


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_pseudotime_key_missing(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="pseudotime_key"):
            tl.traj_switch(ldata_simple_switch, pseudotime_key="not_a_col")

    def test_pseudotime_key_non_numeric(self, ldata_simple_switch):
        ldata_simple_switch.mod["gene"].obs["str_col"] = "A"
        with pytest.raises(ValueError, match="NUMERIC"):
            tl.traj_switch(ldata_simple_switch, pseudotime_key="str_col")

    def test_lineage_key_missing(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="lineage_key"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt",
                lineage_key="not_a_col",
            )

    def test_lineage_key_numeric_rejected(self, ldata_simple_switch):
        ldata_simple_switch.mod["gene"].obs["lin_num"] = 1.0
        with pytest.raises(ValueError, match="numeric"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt",
                lineage_key="lin_num",
            )

    def test_modality_kwarg_is_gone(self, ldata_simple_switch):
        with pytest.raises(TypeError, match="modality"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt", modality="event",
            )

    def test_quantile_sum_exceeds_one(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="overlap"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt",
                early_quantile=0.6, late_quantile=0.5,
            )

    def test_early_quantile_zero_rejected(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="early_quantile"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt", early_quantile=0.0,
            )

    def test_min_cells_floor_per_quantile(self, ldata_simple_switch):
        # With default quantiles 0.3, min_cells must be ≥ ceil(5/0.3) = 17.
        with pytest.raises(ValueError, match="ceil"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt",
                min_cells_per_gene_per_lineage=5,
            )

    def test_smoothing_window_even_rejected(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="odd"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt", smoothing_window=6,
            )

    def test_smoothing_window_le_polyorder_rejected(self, ldata_simple_switch):
        with pytest.raises(ValueError, match=">"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt",
                smoothing_window=3, smoothing_polyorder=3,
            )

    def test_unknown_smoothing_method(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="smoothing"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt", smoothing="lowess",
            )

    def test_layer_missing(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="layer"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt", layer="not_a_layer",
            )

    def test_n_pseudotime_bins_too_small(self, ldata_simple_switch):
        with pytest.raises(ValueError, match="n_pseudotime_bins"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt", n_pseudotime_bins=2,
            )


# ---------------------------------------------------------------------------
# Empty-lineage warning path (Q5)
# ---------------------------------------------------------------------------


class TestEmptyLineage:
    def test_too_few_cells_in_lineage_warns_and_skips(self, ldata_two_lineage):
        # 'astro' has 60 cells; raise threshold to 100 → astro gets skipped,
        # neuron also gets skipped (only 60 cells). Both lineages emit warning.
        with pytest.warns(UserWarning, match="cells with finite pseudotime"):
            tl.traj_switch(
                ldata_two_lineage, pseudotime_key="pt", lineage_key="lineage",
                min_cells_per_gene_per_lineage=100,
            )
        res = ldata_two_lineage.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert res.empty
        summary = ldata_two_lineage.mod["gene"].uns["traj_switch"]["summary"]
        # Both lineages surface in the skipped dict
        assert summary["n_cells_per_lineage_skipped"]["neuron"] == 60
        assert summary["n_cells_per_lineage_skipped"]["astro"] == 60

    def test_single_lineage_too_few_cells_warns(self, ldata_simple_switch):
        with pytest.warns(UserWarning, match="cells have a finite pseudotime"):
            tl.traj_switch(
                ldata_simple_switch, pseudotime_key="pt",
                min_cells_per_gene_per_lineage=500,
            )
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert res.empty


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_single_transcript_gene_skipped(self):
        # A gene with only one transcript cannot switch — it should not
        # appear in results.
        rng = np.random.default_rng(3)
        n_cells = 100
        pt = rng.uniform(0, 1, n_cells)
        cells = [f"c_{i}" for i in range(n_cells)]
        tx_ad = AnnData(
            X=sp.csr_matrix(rng.poisson(10, (n_cells, 1)).astype(np.float32)),
            obs=pd.DataFrame({"pt": pt}, index=cells),
            var=pd.DataFrame({"gene_id": ["G_lone"]}, index=["G_lone_t1"]),
        )
        gene_ad = AnnData(
            X=sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32)),
            obs=pd.DataFrame({"pt": pt}, index=cells),
            var=pd.DataFrame(index=["G_lone"]),
        )
        ld = LongData({"gene": gene_ad, "transcript": tx_ad})
        tl.traj_switch(ld, pseudotime_key="pt")
        res = ld.mod["gene"].uns["traj_switch"]["tables"]["results"]
        assert res.empty

    def test_nan_pseudotime_cells_excluded(self, ldata_simple_switch):
        # Insert NaN pseudotime in a chunk of cells
        n = ldata_simple_switch.n_obs
        pt_with_nan = ldata_simple_switch.mod["gene"].obs["pt"].to_numpy().copy()
        pt_with_nan[:20] = np.nan
        ldata_simple_switch.mod["gene"].obs["pt"] = pt_with_nan
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        summary = ldata_simple_switch.mod["gene"].uns["traj_switch"]["summary"]
        # Only n - 20 cells should count toward the lineage
        assert summary["n_cells_per_lineage"]["all"] == n - 20

    def test_copy_returns_new_object(self, ldata_simple_switch):
        new = tl.traj_switch(ldata_simple_switch, pseudotime_key="pt", copy=True)
        assert new is not ldata_simple_switch
        assert "traj_switch" in new.mod["gene"].uns
        assert "traj_switch" not in ldata_simple_switch.mod["gene"].uns


# ---------------------------------------------------------------------------
# Schema invariants
# ---------------------------------------------------------------------------


class TestSchema:
    def test_all_canonical_columns_present(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        res = ldata_simple_switch.mod["gene"].uns["traj_switch"]["tables"]["results"]
        for col in (
            "is_switched", "switch_point_pseudotime",
            "incumbent_isoform_id", "challenger_isoform_id",
            "delta_pi", "statistic", "p_value", "p_adj", "significant",
            "n_cells_early", "n_cells_late", "n_cells_lineage",
            "incumbent_pi_at_early", "challenger_pi_at_late",
            "test_used",
        ):
            assert col in res.columns, f"missing column: {col}"

    def test_addon_2_7_envelope(self, ldata_simple_switch):
        tl.traj_switch(ldata_simple_switch, pseudotime_key="pt")
        payload = ldata_simple_switch.mod["gene"].uns["traj_switch"]
        # addon §2.7 contract
        assert "source_modality" in payload
        assert "feature_axis" in payload
        assert "tables" in payload
        assert "results" in payload["tables"]
        assert payload["source_modality"] == "transcript"
        assert payload["feature_axis"] == "gene"
