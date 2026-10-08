"""Tests for sclr.pl.qc."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes

from sclr.pl.qc import qc_metrics_bar, qc_read_length, qc_scatter, qc_summary, qc_violin


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.mark.parametrize("fn", [qc_violin, qc_metrics_bar])
class TestPerMetricPanels:
    def test_one_axes_per_metric(self, ldata_with_qc, fn):
        axes = fn(ldata_with_qc, metrics=["n_genes", "pct_mito"], groupby="cluster", show=False)
        assert len(axes) == 2
        assert all(isinstance(a, Axes) for a in axes)
    def test_auto_metrics(self, ldata_with_qc, fn):
        assert len(fn(ldata_with_qc, groupby="cluster", show=False)) >= 1
    def test_external_ax(self, ldata_with_qc, fn):
        _, ax = plt.subplots()
        assert fn(ldata_with_qc, metrics=["n_genes"], groupby="cluster", ax=ax, show=False) == [ax]
    def test_missing_metric_raises(self, ldata_with_qc, fn):
        with pytest.raises(ValueError, match="compute_qc"):
            fn(ldata_with_qc, metrics=["no_such"], groupby="cluster", show=False)
    def test_show_returns_none(self, ldata_with_qc, fn):
        assert fn(ldata_with_qc, metrics=["n_genes"], groupby="cluster", show=True) is None


class TestQcViolin:
    def test_no_groupby(self, ldata_with_qc):
        assert len(qc_violin(ldata_with_qc, metrics=["n_genes", "total_counts_gene"], show=False)) == 2


class TestQcScatter:
    @pytest.mark.parametrize("kw", [{}, {"color": "pct_mito"}, {"color": "cluster"},
                                    {"vlines": [1000], "hlines": [500]}])
    def test_variants(self, ldata_with_qc, kw):
        ax = qc_scatter(ldata_with_qc, show=False, **kw)
        assert ax.get_xlabel() == "total_counts_gene"
    def test_missing_column_raises(self, ldata_with_qc):
        with pytest.raises(ValueError, match="must all come from either"):
            qc_scatter(ldata_with_qc, x="no_such", show=False)


class TestQcReadLength:
    def test_no_bam(self, ldata_with_qc):
        with pytest.raises(ValueError, match="bams"):
            qc_read_length(ldata_with_qc, show=False)


class TestQcSummary:
    @pytest.mark.parametrize("groupby", ["cluster", None])
    def test_four_panels(self, ldata_with_qc, groupby):
        fig = qc_summary(ldata_with_qc, groupby=groupby, show=False)
        assert len(fig.axes) >= 4
