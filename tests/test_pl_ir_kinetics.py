"""Tests for ``sclr.pl.ir_kinetics``.

Builds a synthetic ``mod['event']`` populated with retained-intron
events spanning the full kinetic range (co-tx low-ψ, intermediate,
post-tx high-ψ, plus a clear differential one) so the three view modes
(``kinetics`` / ``paired`` / ``distribution``) have meaningful inputs.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pl as pl
import sclr.tl as tl
from sclr import LongData


def _synth_ri_event(*, retention_prob_a, retention_prob_b, mean_total, rng,
                    n_cells_a, n_cells_b):
    """Per-cell inclusion / exclusion under a binomial retention model."""
    incl = np.zeros(n_cells_a + n_cells_b, dtype=np.int32)
    excl = np.zeros(n_cells_a + n_cells_b, dtype=np.int32)
    for i in range(n_cells_a + n_cells_b):
        p = retention_prob_a if i < n_cells_a else retention_prob_b
        total = max(1, int(rng.poisson(mean_total)))
        incl[i] = int(rng.binomial(total, p))
        excl[i] = total - incl[i]
    return incl, excl


@pytest.fixture
def ldata_with_ri():
    """6 RI events × 60 cells × 2 groups:

      e_cotx:    both groups ψ ≈ 0.05 (co-tx)
      e_post:    both groups ψ ≈ 0.85 (post-tx)
      e_mid:     both groups ψ ≈ 0.50
      e_diffhi:  A ψ ≈ 0.80, B ψ ≈ 0.20 (strong shift)
      e_difflo:  A ψ ≈ 0.20, B ψ ≈ 0.65 (opposite shift)
      e_lowcov:  both groups ψ ≈ 0.50 but average total < 3 (filtered)
    """
    rng = np.random.default_rng(11)
    n_a = n_b = 30
    n_cells = n_a + n_b
    cells = [f"c_{i}" for i in range(n_cells)]
    cluster = ["A"] * n_a + ["B"] * n_b

    specs = [
        ("e_cotx",   0.05, 0.05, 20.0),
        ("e_post",   0.85, 0.85, 20.0),
        ("e_mid",    0.50, 0.50, 20.0),
        ("e_diffhi", 0.80, 0.20, 22.0),
        ("e_difflo", 0.20, 0.65, 22.0),
        ("e_lowcov", 0.50, 0.50, 1.0),
    ]
    n_events = len(specs)

    incl_mat = np.zeros((n_cells, n_events), dtype=np.int32)
    excl_mat = np.zeros((n_cells, n_events), dtype=np.int32)
    for j, (_, pa, pb, mt) in enumerate(specs):
        incl, excl = _synth_ri_event(
            retention_prob_a=pa, retention_prob_b=pb, mean_total=mt,
            rng=rng, n_cells_a=n_a, n_cells_b=n_b,
        )
        incl_mat[:, j] = incl
        excl_mat[:, j] = excl

    total_mat = (incl_mat + excl_mat).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        psi = np.where(total_mat > 0, incl_mat / total_mat, np.nan).astype(np.float32)

    event_ids = [s[0] for s in specs]
    event_var = pd.DataFrame(
        {
            "event_type": ["RI"] * n_events,
            "gene_id": ["G1"] * n_events,
            "chrom": ["chr1"] * n_events,
            "alt_start": [100 + 100 * i for i in range(n_events)],
            "alt_end": [200 + 100 * i for i in range(n_events)],
            "coverage_min": total_mat.min(axis=0).astype(np.int64),
            "ri_approximate": [False] * n_events,
        },
        index=event_ids,
    )
    event_ad = AnnData(
        X=psi,
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=event_var,
        layers={
            "inclusion": sp.csr_matrix(incl_mat),
            "exclusion": sp.csr_matrix(excl_mat),
        },
    )

    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=pd.DataFrame(index=["G1"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, 1), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=pd.DataFrame({"gene_id": ["G1"]}, index=["TX_1"]),
    )
    ld = LongData({
        "gene": gene_ad, "transcript": tx_ad, "event": event_ad,
    })
    tl.intron_retention(
        ld, groupby="cluster", method="t_test",
        min_coverage=3, min_cells_per_group=3,
    )
    return ld


# ---------------------------------------------------------------------------
# Smoke + payload routing
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_kinetics_mode_returns_axes(self, ldata_with_ri):
        ax = pl.ir_kinetics(ldata_with_ri, show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_paired_mode_runs(self, ldata_with_ri):
        ax = pl.ir_kinetics(
            ldata_with_ri, mode="paired", groupby="cluster", show=False,
        )
        plt.close(ax.figure)

    def test_distribution_mode_runs(self, ldata_with_ri):
        ax = pl.ir_kinetics(
            ldata_with_ri, mode="distribution", groupby="cluster",
            show=False,
        )
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_with_ri):
        fig, ax = plt.subplots()
        out = pl.ir_kinetics(ldata_with_ri, ax=ax, show=False)
        assert out is ax
        plt.close(fig)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_invalid_mode_raises(self, ldata_with_ri):
        with pytest.raises(ValueError, match="mode"):
            pl.ir_kinetics(ldata_with_ri, mode="bogus", show=False)

    def test_threshold_order_raises(self, ldata_with_ri):
        with pytest.raises(ValueError, match="thresholds"):
            pl.ir_kinetics(
                ldata_with_ri, co_threshold=0.8, post_threshold=0.3,
                show=False,
            )

    def test_missing_key_raises(self, ldata_with_ri):
        with pytest.raises(ValueError, match="not found"):
            pl.ir_kinetics(ldata_with_ri, key="not_a_key", show=False)

    def test_distribution_requires_groupby(self, ldata_with_ri):
        with pytest.raises(ValueError, match="groupby"):
            pl.ir_kinetics(
                ldata_with_ri, mode="distribution", show=False,
            )

    def test_paired_requires_groupby(self, ldata_with_ri):
        with pytest.raises(ValueError, match="groupby"):
            pl.ir_kinetics(
                ldata_with_ri, mode="paired", show=False,
            )

    def test_min_coverage_too_high_raises(self, ldata_with_ri):
        with pytest.raises(ValueError, match="min_coverage"):
            pl.ir_kinetics(
                ldata_with_ri, min_coverage=10_000_000, show=False,
            )


# ---------------------------------------------------------------------------
# Behavior: kinetics view should categorise the differential events as up/down
# ---------------------------------------------------------------------------


class TestKineticsCategorisation:
    def test_significant_dots_present(self, ldata_with_ri):
        ax = pl.ir_kinetics(
            ldata_with_ri, show=False,
            label_top=0,
            effect_thresh=0.2,
        )
        legend = ax.get_legend()
        labels = [t.get_text() for t in legend.get_texts()]
        # e_diffhi / e_difflo (strong shift between groups) should land
        # in either up or down.
        signif = [lab for lab in labels
                  if ("up (n=" in lab or "down (n=" in lab)
                  and "n=0" not in lab]
        assert signif, f"no up/down points found in legend: {labels}"
        plt.close(ax.figure)


class TestPairedReferenceLine:
    def test_diagonal_drawn(self, ldata_with_ri):
        ax = pl.ir_kinetics(
            ldata_with_ri, mode="paired", groupby="cluster",
            threshold_lines=True, show=False,
        )
        # The diagonal y=x in axes coords adds one Line2D; plus
        # 4 threshold lines (2 v, 2 h).
        assert len(ax.lines) >= 1
        plt.close(ax.figure)


class TestDistributionGroups:
    def test_one_step_per_group(self, ldata_with_ri):
        ax = pl.ir_kinetics(
            ldata_with_ri, mode="distribution", groupby="cluster",
            show=False,
        )
        # The ECDF uses step lines — one per group.
        legend = ax.get_legend()
        assert legend is not None
        labels = [t.get_text() for t in legend.get_texts()]
        assert "A" in labels and "B" in labels
        plt.close(ax.figure)
