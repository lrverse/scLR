"""Tests for ``sclr.pl.region_marker_grid``.

Builds a small LongData with three regions and three genes, where each
region has one canonically-dominant isoform — and runs
:func:`sclr.tl.region_isoform_marker` against it so the grid has
genuine markers to draw.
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
from sclr._exceptions import ValidationError


@pytest.fixture
def ldata_region_markers():
    """90 cells, 3 regions × 3 genes × 3 isoforms.

    Each region favours one isoform per gene strongly:

      region cortex:    T0_0, T1_0, T2_0 dominant
      region striatum:  T0_1, T1_1, T2_1 dominant
      region cerebellum:T0_2, T1_2, T2_2 dominant

    All counts are Poisson with mean 25 (dominant) vs 2 (suppressed),
    so the DIE test sees a strong signal.
    """
    rng = np.random.default_rng(31)
    n_per_region = 30
    n_cells = 3 * n_per_region
    cells = [f"c_{i}" for i in range(n_cells)]
    region = (
        ["cortex"] * n_per_region
        + ["striatum"] * n_per_region
        + ["cerebellum"] * n_per_region
    )
    gene_ids = [f"G{g}" for g in range(3) for _ in range(3)]
    tx_ids = [f"T{g}_{j}" for g in range(3) for j in range(3)]

    X = np.zeros((n_cells, 9), dtype=np.float32)
    for cell_idx in range(n_cells):
        for g in range(3):
            base = g * 3
            r = region[cell_idx]
            if r == "cortex":
                dom_j = 0
            elif r == "striatum":
                dom_j = 1
            else:
                dom_j = 2
            for j in range(3):
                X[cell_idx, base + j] = rng.poisson(25 if j == dom_j else 2)

    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"region": region}, index=cells),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 3), dtype=np.float32)),
        obs=pd.DataFrame({"region": region}, index=cells),
        var=pd.DataFrame(
            {"gene_name": [f"sym_G{g}" for g in range(3)]},
            index=[f"G{g}" for g in range(3)],
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.region_isoform_marker(ld, groupby="region", method="die")
    return ld


# ---------------------------------------------------------------------------
# Smoke
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_returns_axes(self, ldata_region_markers):
        ax = pl.region_marker_grid(ldata_region_markers, show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_saves_file(self, ldata_region_markers, tmp_path):
        out = tmp_path / "g.png"
        ax = pl.region_marker_grid(
            ldata_region_markers, show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_region_markers):
        fig, ax = plt.subplots()
        out = pl.region_marker_grid(
            ldata_region_markers, ax=ax, show=False,
        )
        assert out is ax
        plt.close(fig)

    def test_transpose(self, ldata_region_markers):
        ax = pl.region_marker_grid(
            ldata_region_markers, transpose=True, show=False,
        )
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Payload routing + validation
# ---------------------------------------------------------------------------


class TestPayloadResolution:
    def test_missing_payload_raises(self, ldata_region_markers):
        del ldata_region_markers.gene.uns["region_isoform_marker"]
        with pytest.raises(ValidationError, match="no result payload"):
            pl.region_marker_grid(ldata_region_markers, show=False)

    def test_unknown_key_raises(self, ldata_region_markers):
        with pytest.raises(ValidationError, match="no result payload"):
            pl.region_marker_grid(
                ldata_region_markers, key="not_a_key", show=False,
            )


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


class TestOptions:
    def test_top_k_one(self, ldata_region_markers):
        # With top_k=1 per region we get up to 3 unique isoforms.
        ax = pl.region_marker_grid(
            ldata_region_markers, top_k=1, show=False,
        )
        # x-axis tick count == number of isoforms shown
        n_iso = len(ax.get_xticks())
        assert 1 <= n_iso <= 3
        plt.close(ax.figure)

    def test_invalid_color_by_raises(self, ldata_region_markers):
        with pytest.raises(ValidationError, match="color_by"):
            pl.region_marker_grid(
                ldata_region_markers, color_by="bogus", show=False,
            )

    def test_invalid_size_metric_raises(self, ldata_region_markers):
        with pytest.raises(ValidationError, match="size_metric"):
            pl.region_marker_grid(
                ldata_region_markers, size_metric="bogus", show=False,
            )

    def test_invalid_aggregate_pairs_raises(self, ldata_region_markers):
        with pytest.raises(ValidationError, match="aggregate_pairs"):
            pl.region_marker_grid(
                ldata_region_markers, aggregate_pairs="bogus", show=False,
            )

    def test_top_k_zero_raises(self, ldata_region_markers):
        with pytest.raises(ValidationError, match="top_k"):
            pl.region_marker_grid(
                ldata_region_markers, top_k=0, show=False,
            )

    def test_size_metric_significance(self, ldata_region_markers):
        ax = pl.region_marker_grid(
            ldata_region_markers, size_metric="significance",
            show=False,
        )
        plt.close(ax.figure)

    def test_size_metric_constant(self, ldata_region_markers):
        ax = pl.region_marker_grid(
            ldata_region_markers, size_metric="constant",
            show=False,
        )
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# color_by="mean_psi" path
# ---------------------------------------------------------------------------


class TestMeanPsiColoring:
    def test_runs_when_region_key_given(self, ldata_region_markers):
        ax = pl.region_marker_grid(
            ldata_region_markers,
            color_by="mean_psi", region_key="region",
            cmap="viridis", show=False,
        )
        plt.close(ax.figure)

    def test_requires_region_key(self, ldata_region_markers):
        with pytest.raises(ValidationError, match="region_key"):
            pl.region_marker_grid(
                ldata_region_markers, color_by="mean_psi", show=False,
            )


# ---------------------------------------------------------------------------
# Region ordering
# ---------------------------------------------------------------------------


class TestRegionOrder:
    def test_explicit_region_order(self, ldata_region_markers):
        ax = pl.region_marker_grid(
            ldata_region_markers,
            region_order=["cerebellum", "cortex", "striatum"],
            show=False,
        )
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        assert ylabels[0] == "cerebellum"
        plt.close(ax.figure)

    def test_incomplete_region_order_raises(self, ldata_region_markers):
        with pytest.raises(ValidationError, match="region_order omits"):
            pl.region_marker_grid(
                ldata_region_markers,
                region_order=["cortex"],  # missing striatum, cerebellum
                show=False,
            )


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class TestLabels:
    def test_label_with_gene_name(self, ldata_region_markers):
        ax = pl.region_marker_grid(
            ldata_region_markers,
            label_with="gene_name", show=False,
        )
        xlabels = [t.get_text() for t in ax.get_xticklabels()]
        # Format is "gene_name:isoform_id" or fallback
        assert any("sym_G" in lab for lab in xlabels)
        plt.close(ax.figure)

    def test_label_with_isoform_id(self, ldata_region_markers):
        ax = pl.region_marker_grid(
            ldata_region_markers,
            label_with="isoform_id", show=False,
        )
        xlabels = [t.get_text() for t in ax.get_xticklabels()]
        assert any(lab.startswith("T") for lab in xlabels)
        plt.close(ax.figure)
