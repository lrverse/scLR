"""Smoke tests: every variability / coordination / co-expression / UTR3 plot runs once.

Each call uses ``show=False`` and must return its matplotlib artifact.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import sclr
from tests._fixtures.planted import coexpression_longdata, utr3_longdata


def _assert_drawn(obj: Axes | Figure) -> None:
    axes = obj.axes if isinstance(obj, Figure) else [obj]
    assert axes
    assert any(
        ax.collections or ax.patches or ax.lines or ax.images
        for ax in axes
    ), "Plot rendered with no data artists"


@pytest.fixture(scope="module")
def ld_coexp():
    ld = coexpression_longdata(n_cells=120, seed=42)
    sclr.tl.isoform_coexpression(
        ld, modality="transcript", min_cells=5, min_shared_cells=30,
        max_isoforms=2500, soft_power=6, min_module_size=3,
        key_added="isoform_coexpression",
    )
    return ld


@pytest.fixture(scope="module")
def ld_utr3():
    ld = utr3_longdata(n_cells=100, seed=3)
    sclr.pp.utr3_lengths(ld)
    sclr.pp.utr3_length_matrix(ld)
    sclr.tl.differential_utr3_length(ld, groupby="group", min_cells_per_group=5)
    return ld


class TestVariabilityPlots:
    def test_splicing_variability_landscape(self, coordination_ldata):
        fig = sclr.pl.splicing_variability_landscape(coordination_ldata, show=False)
        assert isinstance(fig, Figure)
        _assert_drawn(fig)

    def test_variability_heatmap(self, coordination_ldata):
        ax = sclr.pl.variability_heatmap(coordination_ldata, top_n=15, show=False)
        assert isinstance(ax, Axes)
        _assert_drawn(ax)

    def test_variability_heatmap_column_order(self, coordination_ldata):
        per = coordination_ldata.mod["gene"].uns["splicing_variability"]["tables"]["per_feature_group"]
        order = sorted(per["group"].astype(str).unique(), reverse=True)
        ax = sclr.pl.variability_heatmap(coordination_ldata, top_n=15, groups=[*order, "absent"], show=False)
        assert [t.get_text() for t in ax.get_xticklabels()] == order

    def test_differential_variability_volcano(self, coordination_ldata):
        ax = sclr.pl.differential_variability_volcano(coordination_ldata, show=False)
        assert isinstance(ax, Axes)
        _assert_drawn(ax)


class TestCoordinationPlots:
    def test_coordinated_splicing_network(self, coordination_ldata):
        ax = sclr.pl.coordinated_splicing_network(coordination_ldata, show=False)
        assert isinstance(ax, Axes)
        _assert_drawn(ax)

    def test_module_activity(self, coordination_ldata):
        ax = sclr.pl.module_activity(coordination_ldata, show=False)
        assert isinstance(ax, Axes)
        _assert_drawn(ax)

    def test_differential_coordination_networks(self, coordination_ld):
        # The within-cell-type A/B split is a null design, so flip a few
        # edges to significant so the significant-edge branch draws too.
        ec = coordination_ld.mod["gene"].uns["differential_coordination"]["tables"]["edge_class"]
        finite = ec.index[
            np.isfinite(ec["z_a"].astype(float)) & np.isfinite(ec["z_b"].astype(float))
        ][:3]
        assert len(finite) > 0
        ec.loc[finite, ["sig_a", "sig_b"]] = True
        fig = sclr.pl.differential_coordination_networks(coordination_ld, show=False)
        assert isinstance(fig, Figure)
        _assert_drawn(fig)
        assert len(fig.axes) >= 2

    def test_rbp_association_dotplot(self, coordination_ldata):
        fig = sclr.pl.rbp_association_dotplot(coordination_ldata, show=False)
        assert isinstance(fig, Figure)
        _assert_drawn(fig)


class TestCoexpressionPlots:
    def test_isoform_coexpression_network(self, ld_coexp):
        ax = sclr.pl.isoform_coexpression_network(ld_coexp, show=False)
        assert isinstance(ax, Axes)
        _assert_drawn(ax)

    def test_isoform_coexpression_heatmap_eigengene(self, ld_coexp):
        ax = sclr.pl.isoform_coexpression_heatmap(ld_coexp, kind="eigengene", show=False)
        assert isinstance(ax, Axes)
        _assert_drawn(ax)

    def test_isoform_coexpression_heatmap_adjacency(self, ld_coexp):
        modules = ld_coexp.mod["transcript"].uns["isoform_coexpression"]["tables"]["modules"]
        module = int(modules["module"].iloc[0])
        ax = sclr.pl.isoform_coexpression_heatmap(
            ld_coexp, kind="adjacency", module=module, show=False,
        )
        assert isinstance(ax, Axes)
        _assert_drawn(ax)


class TestUTR3Plots:
    def test_utr3_volcano(self, ld_utr3):
        ax = sclr.pl.utr3_volcano(ld_utr3, show=False)
        assert isinstance(ax, Axes)
        _assert_drawn(ax)

    def test_utr3_distribution(self, ld_utr3):
        ax = sclr.pl.utr3_distribution(
            ld_utr3, "gene_A", groupby="group", rug=True, show=False,
        )
        assert isinstance(ax, Axes)
        _assert_drawn(ax)
