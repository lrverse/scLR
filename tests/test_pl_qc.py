"""Tests for sclr.pl.qc."""
from __future__ import annotations
import matplotlib; matplotlib.use("Agg")
import pytest
from sclr.pl.qc import qc_metrics_bar, qc_read_length, qc_scatter, qc_summary, qc_violin

class TestQcViolin:
    def test_basic(self, ldata_with_qc):
        assert len(qc_violin(ldata_with_qc, metrics=["n_genes","total_counts_gene"], show=False)) == 2
    def test_with_groupby(self, ldata_with_qc):
        assert len(qc_violin(ldata_with_qc, metrics=["n_genes","pct_mito"], groupby="cluster", show=False)) == 2
    def test_auto_metrics(self, ldata_with_qc):
        assert len(qc_violin(ldata_with_qc, show=False)) >= 1
    def test_missing_raises(self, ldata_with_qc):
        with pytest.raises(ValueError, match="not in"):
            qc_violin(ldata_with_qc, metrics=["no_such"], show=False)
    def test_single_metric(self, ldata_with_qc):
        assert len(qc_violin(ldata_with_qc, metrics=["n_genes"], show=False)) == 1

class TestQcScatter:
    def test_basic(self, ldata_with_qc):
        assert qc_scatter(ldata_with_qc, show=False).get_xlabel() == "total_counts_gene"
    def test_continuous_color(self, ldata_with_qc):
        assert qc_scatter(ldata_with_qc, color="pct_mito", show=False) is not None
    def test_groupby_color(self, ldata_with_qc):
        assert qc_scatter(ldata_with_qc, groupby="cluster", show=False) is not None
    def test_thresholds(self, ldata_with_qc):
        assert qc_scatter(ldata_with_qc, vlines=[1000], hlines=[500], show=False) is not None
    def test_missing_raises(self, ldata_with_qc):
        with pytest.raises(ValueError, match="not in"):
            qc_scatter(ldata_with_qc, x="no_such", show=False)

class TestQcMetricsBar:
    def test_basic(self, ldata_with_qc):
        assert len(qc_metrics_bar(ldata_with_qc, metrics=["n_genes","pct_mito"], groupby="cluster", show=False)) == 2
    def test_auto(self, ldata_with_qc):
        assert len(qc_metrics_bar(ldata_with_qc, groupby="cluster", show=False)) >= 1

class TestQcReadLength:
    def test_no_bam(self, ldata_with_qc):
        with pytest.raises(ValueError, match="bams"):
            qc_read_length(ldata_with_qc, show=False)

class TestQcSummary:
    def test_basic(self, ldata_with_qc):
        fig = qc_summary(ldata_with_qc, groupby="cluster", show=False)
        assert fig is not None and len(fig.axes) >= 4
    def test_no_groupby(self, ldata_with_qc):
        assert qc_summary(ldata_with_qc, show=False) is not None
