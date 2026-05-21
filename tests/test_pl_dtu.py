"""Tests for ``sclr.pl.dtu_volcano``.

The plot consumes ``tl.dtu`` output. We build a small fixture that
runs ``tl.dtu`` first so the volcano has real results to draw.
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_with_dtu_results():
    """50 cells, 3 groups (A/B/C), 6 genes × 3 transcripts. Real DTU run."""
    rng = np.random.default_rng(7)
    n_cells_per_group = 20
    cells = [f"c_{i}" for i in range(n_cells_per_group * 3)]
    group = ["A"] * n_cells_per_group + ["B"] * n_cells_per_group + ["C"] * n_cells_per_group

    n_genes = 6
    tx_per_gene = 3
    n_tx = n_genes * tx_per_gene
    tx_ids = [f"T{g}_{j}" for g in range(n_genes) for j in range(tx_per_gene)]
    gene_ids_per_tx = [f"G{g}" for g in range(n_genes) for _ in range(tx_per_gene)]
    gene_ids = [f"G{g}" for g in range(n_genes)]

    # G0, G1: strong DTU between A and B (T_0 vs T_2 swap)
    X = np.zeros((len(cells), n_tx), dtype=np.float32)
    for g in (0, 1):
        base = g * tx_per_gene
        for i in range(n_cells_per_group):                              # A
            X[i, base + 0] = rng.poisson(20)
            X[i, base + 1] = rng.poisson(2)
            X[i, base + 2] = rng.poisson(2)
        for i in range(n_cells_per_group, 2 * n_cells_per_group):       # B
            X[i, base + 0] = rng.poisson(2)
            X[i, base + 1] = rng.poisson(2)
            X[i, base + 2] = rng.poisson(20)
        for i in range(2 * n_cells_per_group, 3 * n_cells_per_group):   # C
            X[i, base + 0] = rng.poisson(10)
            X[i, base + 1] = rng.poisson(10)
            X[i, base + 2] = rng.poisson(10)
    # Flat genes
    for g in range(2, n_genes):
        base = g * tx_per_gene
        for i in range(len(cells)):
            for j in range(tx_per_gene):
                X[i, base + j] = rng.poisson(5)

    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame({"gene_id": gene_ids_per_tx}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((len(cells), n_genes), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame(
            {"gene_name": [f"sym_{g}" for g in gene_ids]},
            index=gene_ids,
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.dtu(ld, groupby="cluster", method="chi2")
    return ld


@pytest.fixture
def ldata_single_pair(ldata_with_dtu_results):
    """Trim the DTU table down to ONE pair so auto-detection works."""
    df = ldata_with_dtu_results.gene.uns["dtu"]["results"]
    one_pair = df.xs(("A", "B"), level=("group_a", "group_b"), drop_level=False)
    ldata_with_dtu_results.gene.uns["dtu"]["results"] = one_pair
    return ldata_with_dtu_results


# ---------------------------------------------------------------------------
# Smoke + return contract
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_returns_axes(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_auto_detect_single_pair(self, ldata_single_pair):
        ax = pl.dtu_volcano(ldata_single_pair, show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_saves_file(self, ldata_with_dtu_results, tmp_path):
        out = tmp_path / "v.png"
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_with_dtu_results):
        fig, ax = plt.subplots()
        out = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            ax=ax, show=False,
        )
        assert out is ax
        plt.close(fig)


# ---------------------------------------------------------------------------
# Pair selection
# ---------------------------------------------------------------------------


class TestPairSelection:
    def test_ambiguous_pair_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValidationError, match="multiple group pairs"):
            pl.dtu_volcano(ldata_with_dtu_results, show=False)

    def test_partial_pair_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValidationError, match="BOTH group_a and group_b"):
            pl.dtu_volcano(ldata_with_dtu_results, group_a="A", show=False)

    def test_unknown_pair_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValidationError, match="not in results"):
            pl.dtu_volcano(
                ldata_with_dtu_results, group_a="X", group_b="Y", show=False,
            )


# ---------------------------------------------------------------------------
# Result fetching
# ---------------------------------------------------------------------------


class TestResultFetch:
    def test_missing_key_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValidationError, match="no key"):
            pl.dtu_volcano(
                ldata_with_dtu_results, key="not_a_key",
                group_a="A", group_b="B", show=False,
            )

    def test_empty_results_raises(self, ldata_with_dtu_results):
        ldata_with_dtu_results.gene.uns["dtu"]["results"] = (
            ldata_with_dtu_results.gene.uns["dtu"]["results"].iloc[0:0]
        )
        with pytest.raises(ValidationError, match="empty"):
            pl.dtu_volcano(
                ldata_with_dtu_results, group_a="A", group_b="B", show=False,
            )

    def test_missing_columns_raise(self, ldata_with_dtu_results):
        ldata_with_dtu_results.gene.uns["dtu"]["results"] = (
            ldata_with_dtu_results.gene.uns["dtu"]["results"]
            .drop(columns=["p_adj"])
        )
        with pytest.raises(ValidationError, match="columns missing"):
            pl.dtu_volcano(
                ldata_with_dtu_results, group_a="A", group_b="B",
                pvalue_col="p_adj", show=False,
            )


# ---------------------------------------------------------------------------
# Categorization + thresholds
# ---------------------------------------------------------------------------


class TestCategorization:
    def test_custom_thresholds_change_categories(self, ldata_with_dtu_results):
        # A very strict effect threshold should push points down
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            effect_thresh=10.0, pvalue_thresh=1e-50,
            label_top=0, show=False,
        )
        legend = ax.get_legend()
        labels = [t.get_text() for t in legend.get_texts()]
        # Both "up" and "down" should have 0 entries with this extreme cutoff
        assert any("up (n=0)" in lab for lab in labels)
        assert any("down (n=0)" in lab for lab in labels)
        plt.close(ax.figure)

    def test_invalid_category_order_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValidationError, match="permutation"):
            pl.dtu_volcano(
                ldata_with_dtu_results, group_a="A", group_b="B",
                category_order=("up", "down"),  # incomplete
                show=False,
            )


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------


class TestPalette:
    def test_named_palette(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            palette="default20", show=False,
        )
        plt.close(ax.figure)

    def test_mpl_colormap(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            palette="viridis", show=False,
        )
        plt.close(ax.figure)

    def test_explicit_dict(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            palette={
                "NS": "#000000", "p_only": "#111111", "effect_only": "#222222",
                "down": "#0000ff", "up": "#ff0000",
            },
            show=False,
        )
        plt.close(ax.figure)

    def test_partial_dict_falls_back(self, ldata_with_dtu_results):
        # Only specify "up" and "down"; rest filled from default
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            palette={"up": "#ff0000", "down": "#0000ff"},
            show=False,
        )
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Label top
# ---------------------------------------------------------------------------


class TestLabelTop:
    def test_label_top_zero_draws_no_labels(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            label_top=0, show=False,
        )
        # No text artists added by the labeler
        labels_added = [t for t in ax.texts]
        assert len(labels_added) == 0
        plt.close(ax.figure)

    def test_label_top_with_label_col(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            label_top=2, label_col="gene_name",
            use_adjusttext=False,  # plain text — easier to inspect
            show=False,
        )
        texts = [t.get_text() for t in ax.texts]
        # At most 2 labels, and they should be the synthesized sym_* names
        assert 0 < len(texts) <= 2
        assert all(t.startswith("sym_") for t in texts)
        plt.close(ax.figure)

    def test_label_by_invalid_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValidationError, match="label_by"):
            pl.dtu_volcano(
                ldata_with_dtu_results, group_a="A", group_b="B",
                label_top=5, label_by="bogus", show=False,
            )

    def test_label_col_missing_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValidationError, match="label_col"):
            pl.dtu_volcano(
                ldata_with_dtu_results, group_a="A", group_b="B",
                label_top=2, label_col="does_not_exist",
                use_adjusttext=False, show=False,
            )


# ---------------------------------------------------------------------------
# Threshold lines / axis controls
# ---------------------------------------------------------------------------


class TestDecorations:
    def test_threshold_lines_off(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            threshold_lines=False, show=False,
        )
        # No axhline / axvline → no lines on the axes that aren't from
        # the legend frame. We assert the count is small.
        n_lines = len(ax.lines)
        assert n_lines == 0
        plt.close(ax.figure)

    def test_threshold_lines_on(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            threshold_lines=True, show=False,
        )
        # We expect 2 vlines (±effect_thresh) + 1 hline (-log10(pvalue_thresh))
        assert len(ax.lines) == 3
        plt.close(ax.figure)

    def test_xlim_ylim_applied(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            xlim=(-1.0, 1.0), ylim=(0, 5), show=False,
        )
        assert ax.get_xlim() == pytest.approx((-1.0, 1.0))
        assert ax.get_ylim() == pytest.approx((0, 5))
        plt.close(ax.figure)

    def test_legend_off(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(
            ldata_with_dtu_results, group_a="A", group_b="B",
            legend=False, show=False,
        )
        assert ax.get_legend() is None
        plt.close(ax.figure)
