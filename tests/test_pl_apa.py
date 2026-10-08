"""Tests for ``sclr.pl.apa_volcano`` and ``sclr.pl.apa_pie``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from matplotlib.patches import Wedge

from sclr import LongData, pl, tl
from tests.conftest import replace_results


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ldata_apa_with_results():
    """50 cells × 2 groups × 2 genes (3 polyA sites each); GENE_A shifts, GENE_B is flat."""
    rng = np.random.default_rng(13)
    cells = [f"c_{i}" for i in range(50)]
    group = ["A"] * 25 + ["B"] * 25
    site_ids = [f"polya_{g}_{j}" for g in ("A", "B") for j in range(3)]

    rate = np.full((50, 6), 8.0)
    rate[:25, :3] = (25, 3, 3)
    rate[25:, :3] = (3, 3, 25)
    X = rng.poisson(rate).astype(np.int32)

    obs = pd.DataFrame({"cluster": group}, index=cells)
    apa_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs,
        var=pd.DataFrame({
            "gene_id": ["GENE_A"] * 3 + ["GENE_B"] * 3,
            "chrom": ["chr1"] * 6,
            "polya_position": [100, 200, 300, 1100, 1200, 1300],
            "strand": ["+"] * 6, "utr_length": [500] * 6, "ip_motif": [False] * 6,
        }, index=site_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((50, 2), dtype=np.float32)), obs=obs,
        var=pd.DataFrame({"gene_name": ["sym_A", "sym_B"]}, index=["GENE_A", "GENE_B"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((50, 2), dtype=np.float32)), obs=obs,
        var=pd.DataFrame({"gene_id": ["GENE_A", "GENE_B"]}, index=["ENST_A", "ENST_B"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad, "apa": apa_ad})
    tl.apa_test(ld, "cluster")
    return ld


class TestApaVolcano:
    def test_returns_axes_and_saves(self, ldata_apa_with_results, tmp_path):
        out = tmp_path / "v.png"
        ax = pl.apa_volcano(ldata_apa_with_results, show=False, save=out)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert out.stat().st_size > 0

    def test_passes_ax(self, ldata_apa_with_results):
        _, ax = plt.subplots()
        assert pl.apa_volcano(ldata_apa_with_results, ax=ax, show=False) is ax

    def test_missing_modality_raises(self):
        obs = pd.DataFrame(index=["c0", "c1", "c2"])
        ld = LongData({
            "gene": AnnData(X=np.zeros((3, 1), dtype=np.float32), obs=obs,
                            var=pd.DataFrame(index=["G1"])),
            "transcript": AnnData(X=np.zeros((3, 1), dtype=np.float32), obs=obs,
                                  var=pd.DataFrame({"gene_id": ["G1"]}, index=["T1"])),
        })
        with pytest.raises((ValueError, KeyError), match="apa"):
            pl.apa_volcano(ld, show=False)

    def test_missing_key_raises(self, ldata_apa_with_results):
        with pytest.raises(ValueError, match="not found"):
            pl.apa_volcano(ldata_apa_with_results, key="not_a_key", show=False)

    def test_empty_results_raises(self, ldata_apa_with_results):
        payload = ldata_apa_with_results.mod["apa"].uns["apa_test"]
        replace_results(payload, payload["tables"]["results"].iloc[0:0])
        with pytest.raises(ValueError, match="empty"):
            pl.apa_volcano(ldata_apa_with_results, show=False)

    def test_shifted_gene_is_up_or_down(self, ldata_apa_with_results):
        ax = pl.apa_volcano(ldata_apa_with_results, label_top=0, show=False)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any(lab.startswith(("up (n=", "down (n=")) and "n=0" not in lab for lab in labels)
        assert len(ax.lines) == 3  # ±effect_thresh and the p line

    def test_label_col_gene_name(self, ldata_apa_with_results):
        ax = pl.apa_volcano(ldata_apa_with_results, label_top=3, label_col="gene_name", show=False)
        texts = [t.get_text() for t in ax.texts]
        assert texts
        assert all(t.startswith("sym_") for t in texts)


class TestApaPie:
    def test_returns_figure_and_saves(self, ldata_apa_with_results, tmp_path):
        out = tmp_path / "p.png"
        fig = pl.apa_pie(ldata_apa_with_results, "GENE_A", "cluster", show=False, save=out)
        assert isinstance(fig, matplotlib.figure.Figure)
        assert out.stat().st_size > 0

    def test_manuscript_call_shape(self, ldata_apa_with_results):
        fig = pl.apa_pie(ldata_apa_with_results, "GENE_A", "cluster", top_n=3, ncols=4,
                         show=False, legend=False, annotate_format="{pct:.0%}",
                         figsize=(2.3, 0.8))
        assert not fig.legends
        texts = [t.get_text() for a in fig.axes for t in a.texts if t.get_text()]
        assert texts
        assert all(t.endswith("%") for t in texts)

    @pytest.mark.parametrize(("gene", "groupby", "kwargs", "match"), [
        ("GENE_NOT_HERE", "cluster", {}, "no polyA sites"),
        ("GENE_A", "no_such_col", {}, "groupby"),
        ("GENE_A", "cluster", {"sites": ["polya_B_0"]}, "not assigned"),
        ("GENE_A", "cluster", {"sites": ["does_not_exist"]}, "not in mod"),
    ])
    def test_bad_selection_raises(self, ldata_apa_with_results, gene, groupby, kwargs, match):
        with pytest.raises(ValueError, match=match):
            pl.apa_pie(ldata_apa_with_results, gene, groupby, show=False, **kwargs)

    def test_explicit_sites_draw_two_slices(self, ldata_apa_with_results):
        fig = pl.apa_pie(ldata_apa_with_results, "GENE_A", "cluster",
                         sites=["polya_A_0", "polya_A_2"], show=False)
        wedges = [p for p in fig.axes[0].patches if isinstance(p, Wedge)]
        assert len(wedges) == 2

    def test_wedges_sum_to_one(self, ldata_apa_with_results):
        fig = pl.apa_pie(ldata_apa_with_results, "GENE_A", "cluster", show=False)
        for ax in fig.axes:
            wedges = [p for p in ax.patches if isinstance(p, Wedge)]
            if wedges:
                assert sum((w.theta2 - w.theta1) / 360.0 for w in wedges) == pytest.approx(1.0)

    def test_top_n_collapses_remainder(self, ldata_apa_with_results):
        fig = pl.apa_pie(ldata_apa_with_results, "GENE_A", "cluster", top_n=2, show=False)
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "other" in labels
        assert len(labels) == 3
