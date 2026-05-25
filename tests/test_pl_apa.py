"""Tests for ``sclr.pl.apa_volcano`` and ``sclr.pl.apa_pie``.

The plots consume :func:`sclr.tl.apa_test` output and ``mod['apa']``
respectively. A small APA fixture builds two genes (one with a clear
polyA shift between groups, one flat) and runs ``tl.apa_test``.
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
from sclr._exceptions import ValidationError, ModalityMissingError


@pytest.fixture
def ldata_apa_with_results():
    """50 cells × 2 groups × 2 genes (3 polyA sites each).

    GENE_A: strong polyA shift (site_0 favoured in A, site_2 in B).
    GENE_B: flat.
    """
    rng = np.random.default_rng(13)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25

    site_ids = [f"polya_{g}_{j}" for g in ("A", "B") for j in range(3)]
    gene_ids = ["GENE_A"] * 3 + ["GENE_B"] * 3

    X = np.zeros((n_cells, 6), dtype=np.int32)
    for i in range(25):  # group A
        X[i, 0] = rng.poisson(25)
        X[i, 1] = rng.poisson(3)
        X[i, 2] = rng.poisson(3)
    for i in range(25, 50):  # group B
        X[i, 0] = rng.poisson(3)
        X[i, 1] = rng.poisson(3)
        X[i, 2] = rng.poisson(25)
    for i in range(n_cells):
        for j in (3, 4, 5):
            X[i, j] = rng.poisson(8)

    apa_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame(
            {
                "gene_id": gene_ids,
                "chrom": ["chr1"] * 6,
                "polya_position": [100, 200, 300, 1100, 1200, 1300],
                "strand": ["+"] * 6,
                "utr_length": [500] * 6,
                "ip_motif": [False] * 6,
            },
            index=site_ids,
        ),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 2), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame(
            {"gene_name": ["sym_A", "sym_B"]},
            index=["GENE_A", "GENE_B"],
        ),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, 2), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": group}, index=cells),
        var=pd.DataFrame(
            {"gene_id": ["GENE_A", "GENE_B"]},
            index=["ENST_A", "ENST_B"],
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad, "apa": apa_ad})
    tl.apa_test(ld, "cluster")
    return ld


# ---------------------------------------------------------------------------
# apa_volcano
# ---------------------------------------------------------------------------


class TestApaVolcanoSmoke:
    def test_returns_axes(self, ldata_apa_with_results):
        ax = pl.apa_volcano(ldata_apa_with_results, show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_saves_file(self, ldata_apa_with_results, tmp_path):
        out = tmp_path / "v.png"
        ax = pl.apa_volcano(
            ldata_apa_with_results, show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_apa_with_results):
        fig, ax = plt.subplots()
        out = pl.apa_volcano(ldata_apa_with_results, ax=ax, show=False)
        assert out is ax
        plt.close(fig)


class TestApaVolcanoResultFetch:
    def test_missing_modality_raises(self):
        ld = LongData({
            "gene": AnnData(
                X=np.zeros((3, 1), dtype=np.float32),
                obs=pd.DataFrame(index=["c0", "c1", "c2"]),
                var=pd.DataFrame(index=["G1"]),
            ),
            "transcript": AnnData(
                X=np.zeros((3, 1), dtype=np.float32),
                obs=pd.DataFrame(index=["c0", "c1", "c2"]),
                var=pd.DataFrame({"gene_id": ["G1"]}, index=["T1"]),
            ),
        })
        with pytest.raises(ValidationError, match="mod\\['apa'\\]"):
            pl.apa_volcano(ld, show=False)

    def test_missing_key_raises(self, ldata_apa_with_results):
        with pytest.raises(ValidationError, match="no key"):
            pl.apa_volcano(
                ldata_apa_with_results, key="not_a_key", show=False,
            )

    def test_empty_results_raises(self, ldata_apa_with_results):
        ldata_apa_with_results.apa.uns["apa_test"]["results"] = (
            ldata_apa_with_results.apa.uns["apa_test"]["results"].iloc[0:0]
        )
        with pytest.raises(ValidationError, match="empty"):
            pl.apa_volcano(ldata_apa_with_results, show=False)


class TestApaVolcanoCategorisation:
    def test_significant_gene_is_up_or_down(self, ldata_apa_with_results):
        # GENE_A has a strong shift; with default thresholds it must
        # land in up or down.
        ax = pl.apa_volcano(
            ldata_apa_with_results, label_top=0, show=False,
        )
        legend = ax.get_legend()
        labels = [t.get_text() for t in legend.get_texts()]
        # at least one of up/down has n >= 1
        any_signif = any(("up (n=" in lab and "n=0" not in lab)
                         or ("down (n=" in lab and "n=0" not in lab)
                         for lab in labels)
        assert any_signif
        plt.close(ax.figure)

    def test_threshold_lines_count(self, ldata_apa_with_results):
        ax = pl.apa_volcano(
            ldata_apa_with_results, threshold_lines=True, show=False,
        )
        # 2 vlines (±effect_thresh) + 1 hline (-log10(pvalue_thresh))
        assert len(ax.lines) == 3
        plt.close(ax.figure)

    def test_invalid_category_order_raises(self, ldata_apa_with_results):
        with pytest.raises(ValidationError, match="permutation"):
            pl.apa_volcano(
                ldata_apa_with_results,
                category_order=("up", "down"), show=False,
            )


class TestApaVolcanoLabels:
    def test_label_with_site_appends_site_id(self, ldata_apa_with_results):
        ax = pl.apa_volcano(
            ldata_apa_with_results,
            label_top=5, label_with_site=True,
            use_adjusttext=False, show=False,
        )
        texts = [t.get_text() for t in ax.texts]
        # At least one label should contain " (polya_" — the site decoration
        assert any("(polya_" in t for t in texts)
        plt.close(ax.figure)

    def test_label_col_gene_name(self, ldata_apa_with_results):
        ax = pl.apa_volcano(
            ldata_apa_with_results,
            label_top=3, label_col="gene_name",
            use_adjusttext=False, show=False,
        )
        texts = [t.get_text() for t in ax.texts]
        # Should be using sym_X names from gene.var
        assert all(t.startswith("sym_") for t in texts)
        plt.close(ax.figure)

    def test_label_with_site_without_column_raises(self, ldata_apa_with_results):
        # Remove top_site_id to force the error.
        df = ldata_apa_with_results.apa.uns["apa_test"]["results"]
        ldata_apa_with_results.apa.uns["apa_test"]["results"] = (
            df.drop(columns=["top_site_id"])
        )
        with pytest.raises(ValidationError, match="top_site_id"):
            pl.apa_volcano(
                ldata_apa_with_results, label_with_site=True,
                show=False,
            )


# ---------------------------------------------------------------------------
# apa_pie
# ---------------------------------------------------------------------------


class TestApaPieSmoke:
    def test_returns_figure(self, ldata_apa_with_results):
        fig = pl.apa_pie(
            ldata_apa_with_results, "GENE_A", "cluster",
            show=False,
        )
        assert fig is not None
        plt.close(fig)

    def test_saves_file(self, ldata_apa_with_results, tmp_path):
        out = tmp_path / "p.png"
        fig = pl.apa_pie(
            ldata_apa_with_results, "GENE_A", "cluster",
            show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(fig)


class TestApaPieDataResolution:
    def test_unknown_gene_raises(self, ldata_apa_with_results):
        with pytest.raises(ValidationError, match="no polyA sites"):
            pl.apa_pie(
                ldata_apa_with_results, "GENE_NOT_HERE", "cluster",
                show=False,
            )

    def test_missing_groupby_raises(self, ldata_apa_with_results):
        with pytest.raises(ValidationError, match="groupby"):
            pl.apa_pie(
                ldata_apa_with_results, "GENE_A", "no_such_col",
                show=False,
            )

    def test_explicit_sites(self, ldata_apa_with_results):
        fig = pl.apa_pie(
            ldata_apa_with_results, "GENE_A", "cluster",
            sites=["polya_A_0", "polya_A_2"],
            show=False,
        )
        # 2 axes (one per group) + at least 2 distinct slice colours
        plt.close(fig)

    def test_wrong_gene_for_site_raises(self, ldata_apa_with_results):
        # polya_B_0 belongs to GENE_B, not GENE_A
        with pytest.raises(ValidationError, match="not assigned"):
            pl.apa_pie(
                ldata_apa_with_results, "GENE_A", "cluster",
                sites=["polya_B_0"], show=False,
            )

    def test_unknown_site_raises(self, ldata_apa_with_results):
        with pytest.raises(ValidationError, match="not in mod"):
            pl.apa_pie(
                ldata_apa_with_results, "GENE_A", "cluster",
                sites=["does_not_exist"], show=False,
            )


class TestApaPieAggregation:
    def test_sum_proportions_sum_to_one(self, ldata_apa_with_results):
        fig = pl.apa_pie(
            ldata_apa_with_results, "GENE_A", "cluster",
            aggregate="sum", show=False,
        )
        # Each Axes' pie wedges should sum to ~1.0 (or be empty)
        for ax in fig.axes:
            wedges = [c for c in ax.patches if hasattr(c, "theta1")]
            if not wedges:
                continue
            spans = [(w.theta2 - w.theta1) / 360.0 for w in wedges]
            assert abs(sum(spans) - 1.0) < 1e-6
        plt.close(fig)

    def test_mean_proportion_runs(self, ldata_apa_with_results):
        fig = pl.apa_pie(
            ldata_apa_with_results, "GENE_A", "cluster",
            aggregate="mean_proportion", show=False,
        )
        plt.close(fig)

    def test_invalid_aggregate_raises(self, ldata_apa_with_results):
        with pytest.raises(ValidationError, match="aggregate"):
            pl.apa_pie(
                ldata_apa_with_results, "GENE_A", "cluster",
                aggregate="not_real", show=False,
            )

    def test_donut_mode(self, ldata_apa_with_results):
        fig = pl.apa_pie(
            ldata_apa_with_results, "GENE_A", "cluster",
            donut=True, donut_width=0.4, show=False,
        )
        plt.close(fig)

    def test_invalid_donut_width_raises(self, ldata_apa_with_results):
        with pytest.raises(ValidationError, match="donut_width"):
            pl.apa_pie(
                ldata_apa_with_results, "GENE_A", "cluster",
                donut=True, donut_width=1.5, show=False,
            )


class TestApaPieTopN:
    def test_top_n_collapses_remainder(self, ldata_apa_with_results):
        # GENE_A has 3 sites, top_n=2 → one "_other" slice
        fig = pl.apa_pie(
            ldata_apa_with_results, "GENE_A", "cluster",
            top_n=2, show=False,
        )
        # Hard to introspect slice labels via wedges, but the figure
        # legend (if present) carries them.
        legend = fig.legends[0] if fig.legends else None
        if legend:
            labels = [t.get_text() for t in legend.get_texts()]
            # An "_other" entry should appear; we normalise it to "other"
            assert "other" in labels
        plt.close(fig)
