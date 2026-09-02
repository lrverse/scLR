"""Smoke tests for the variability / coordination / co-expression / UTR3
plot family.

These eleven ``pl`` functions previously never executed their drawing
bodies under the suite (sclr_apis.md §C) — which is how a crash bug
survived in ``differential_coordination_networks``. Each backing ``tl``
tool runs once on planted synthetic data; every plot is then called with
``show=False`` and must return its matplotlib artifact.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import sclr  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def ld_coord():
    """Variability + coordination line, run once.

    Same configuration as ``test_integration_pipeline.TestRBPAssociation``
    ("stronger signal so modules consistently form"): with this seed the
    coordination run yields non-empty edges, modules and module_activity.
    """
    from tests._fixtures.synthetic_longdata import make_synthetic_longdata

    ld = make_synthetic_longdata(n_cells=600, n_genes=40, seed=42)
    sclr.pp.normalize_proportion(ld, modality="transcript")
    sclr.pp.normalize_total(ld, modality="gene_sr")
    sclr.pp.log1p(ld, modality="gene_sr")
    sclr.tl.splicing_variability(ld, groupby="cell_type")
    sclr.tl.coordinated_splicing(
        ld, groupby="cell_type", n_perms=1500,
        detect_modules="auto", random_state=0,
    )
    sclr.tl.differential_variability(
        ld, condition="condition", group_a="A", group_b="B",
        n_perms=50, random_state=0,
    )
    sclr.tl.differential_coordination(
        ld, condition="condition", group_a="A", group_b="B",
        sub_groupby="cell_type", n_perms=300, random_state=0,
        detect_modules="auto",
    )
    targets = list(ld.mod["gene"].var_names[:3])
    sclr.tl.rbp_association(
        ld, target="feature", target_features=targets,
        expression_modality="gene_sr", expression_layer=None,
        rbp_list=["RBP0", "RBP1", "RBP2"], groupby="cell_type",
    )
    return ld


@pytest.fixture(scope="module")
def ld_coexp():
    from tests.test_tl_isoform_coexpression import _build_synthetic_longdata

    ld = _build_synthetic_longdata(n_cells=120, seed=42)
    sclr.tl.isoform_coexpression(
        ld, modality="transcript", min_cells=5, min_shared_cells=30,
        max_isoforms=2500, soft_power=6, min_module_size=3,
        key_added="isoform_coexpression",
    )
    return ld


@pytest.fixture(scope="module")
def ld_utr3():
    from tests.test_utr3 import _build_test_longdata

    ld = _build_test_longdata(n_cells=100, seed=3)
    sclr.pp.utr3_lengths(ld)
    sclr.pp.utr3_length_matrix(ld)
    sclr.tl.differential_utr3_length(ld, groupby="group", min_cells_per_group=5)
    return ld


class TestVariabilityPlots:
    def test_splicing_variability_landscape(self, ld_coord):
        fig = sclr.pl.splicing_variability_landscape(ld_coord, show=False)
        assert isinstance(fig, Figure)

    def test_variability_heatmap(self, ld_coord):
        ax = sclr.pl.variability_heatmap(ld_coord, top_n=15, show=False)
        assert isinstance(ax, Axes)

    def test_differential_variability_volcano(self, ld_coord):
        ax = sclr.pl.differential_variability_volcano(ld_coord, show=False)
        assert isinstance(ax, Axes)


class TestCoordinationPlots:
    def test_coordinated_splicing_network(self, ld_coord):
        ax = sclr.pl.coordinated_splicing_network(ld_coord, show=False)
        assert isinstance(ax, Axes)

    def test_module_activity(self, ld_coord):
        ax = sclr.pl.module_activity(ld_coord, show=False)
        assert isinstance(ax, Axes)

    def test_differential_coordination_networks(self, ld_coord):
        """The within-cell-type A/B split is a null design, so no edge is
        naturally significant; flip a few so the significant-edge branch
        (the ``z_a``/``z_b`` width lookup) executes too."""
        ec = ld_coord.mod["gene"].uns["differential_coordination"][
            "tables"]["edge_class"]
        finite = ec.index[
            np.isfinite(ec["z_a"].astype(float))
            & np.isfinite(ec["z_b"].astype(float))
        ][:3]
        assert len(finite) > 0
        ec.loc[finite, ["sig_a", "sig_b"]] = True
        fig = sclr.pl.differential_coordination_networks(ld_coord, show=False)
        assert isinstance(fig, Figure)
        assert len(fig.axes) >= 2

    def test_rbp_association_dotplot(self, ld_coord):
        fig = sclr.pl.rbp_association_dotplot(ld_coord, show=False)
        assert isinstance(fig, Figure)


class TestCoexpressionPlots:
    def test_isoform_coexpression_network(self, ld_coexp):
        ax = sclr.pl.isoform_coexpression_network(ld_coexp, show=False)
        assert isinstance(ax, Axes)

    def test_isoform_coexpression_heatmap_eigengene(self, ld_coexp):
        ax = sclr.pl.isoform_coexpression_heatmap(
            ld_coexp, kind="eigengene", show=False,
        )
        assert isinstance(ax, Axes)

    def test_isoform_coexpression_heatmap_adjacency(self, ld_coexp):
        modules = ld_coexp.mod["transcript"].uns["isoform_coexpression"][
            "tables"]["modules"]
        module = int(modules["module"].iloc[0])
        ax = sclr.pl.isoform_coexpression_heatmap(
            ld_coexp, kind="adjacency", module=module, show=False,
        )
        assert isinstance(ax, Axes)


class TestUTR3Plots:
    def test_utr3_volcano(self, ld_utr3):
        ax = sclr.pl.utr3_volcano(ld_utr3, show=False)
        assert isinstance(ax, Axes)

    def test_utr3_distribution(self, ld_utr3):
        ax = sclr.pl.utr3_distribution(
            ld_utr3, "gene_A", groupby="group", rug=True, show=False,
        )
        assert isinstance(ax, Axes)
