"""Plotting for :class:`~sclr.LongData`.

matplotlib exports take ``show=`` (``plt.show()`` and ``None`` by default;
``show=False`` returns the Axes / Figure) and ``save=``. The ggtracks exports
(``allelic_browser``, ``browser``, ``tracks``, ``coverage``, ``sashimi``, ``junction_arc``,
``read_stack``, ``editing_track``, ``tss_arch``, ``protein_domains``,
``gene_body_coverage``, ``splicing_order_arrows``) return a composable
``ggplot`` and take only ``save=``.
"""

from sclr.pl._coords import mapper_from_gene
from sclr.pl.allelic import allelic_browser, allelic_imbalance
from sclr.pl.apa import apa_pie, apa_volcano
from sclr.pl.browser import browser
from sclr.pl.coordination import coordinated_splicing_network, module_activity
from sclr.pl.coverage import coverage
from sclr.pl.differential import (
    differential_coordination_networks,
    differential_variability_volcano,
)
from sclr.pl.dtu import dtu_volcano
from sclr.pl.editing import editing_pie, editing_track
from sclr.pl.embed import umap
from sclr.pl.gene_body_coverage import gene_body_coverage
from sclr.pl.intra_read_coupling import intra_read_coupling_heatmap
from sclr.pl.ir_kinetics import ir_distribution, ir_kinetics, ir_paired
from sclr.pl.isoform_coexpression import (
    isoform_coexpression_heatmap,
    isoform_coexpression_network,
)
from sclr.pl.isoform_diversity import (
    isoform_diversity_violin,
    isoform_diversity_volcano,
)
from sclr.pl.isoform_heatmap_percell import isoform_heatmap_percell
from sclr.pl.isoform_summary import (
    isoform_dotplot,
    isoform_heatmap,
    isoform_stacked_bar,
    isoform_violin,
)
from sclr.pl.junction import junction_arc, sashimi
from sclr.pl.protein_domains import protein_domains
from sclr.pl.psi import psi_matrix
from sclr.pl.qc import (
    qc_metrics_bar,
    qc_read_length,
    qc_scatter,
    qc_summary,
    qc_violin,
)
from sclr.pl.rbp import rbp_association_dotplot
from sclr.pl.read_stack import read_stack
from sclr.pl.region_marker import region_marker_grid
from sclr.pl.spatial import spatial
from sclr.pl.spatial_isoform import spatial_isoform, spatial_isoform_pie
from sclr.pl.splicing_order import splicing_order_arrows
from sclr.pl.switch import switch_plot
from sclr.pl.switch_grid import switch_grid
from sclr.pl.tracks import tracks
from sclr.pl.traj_switch import traj_switch_curves, traj_switch_heatmap
from sclr.pl.tss import tss_arch
from sclr.pl.utr3 import utr3_distribution, utr3_volcano
from sclr.pl.variability import splicing_variability_landscape, variability_heatmap
from sclr.pl.velocity import velocity_phase, velocity_stream

__all__ = [
    "allelic_browser",
    "allelic_imbalance",
    "apa_pie",
    "apa_volcano",
    "browser",
    "coordinated_splicing_network",
    "coverage",
    "differential_coordination_networks",
    "differential_variability_volcano",
    "dtu_volcano",
    "editing_pie",
    "editing_track",
    "gene_body_coverage",
    "intra_read_coupling_heatmap",
    "ir_distribution",
    "ir_kinetics",
    "ir_paired",
    "isoform_coexpression_heatmap",
    "isoform_coexpression_network",
    "isoform_diversity_violin",
    "isoform_diversity_volcano",
    "isoform_dotplot",
    "isoform_heatmap",
    "isoform_heatmap_percell",
    "isoform_stacked_bar",
    "isoform_violin",
    "junction_arc",
    "mapper_from_gene",
    "module_activity",
    "protein_domains",
    "psi_matrix",
    "qc_metrics_bar",
    "qc_read_length",
    "qc_scatter",
    "qc_summary",
    "qc_violin",
    "rbp_association_dotplot",
    "read_stack",
    "region_marker_grid",
    "sashimi",
    "spatial",
    "spatial_isoform",
    "spatial_isoform_pie",
    "splicing_order_arrows",
    "splicing_variability_landscape",
    "switch_grid",
    "switch_plot",
    "tracks",
    "traj_switch_curves",
    "traj_switch_heatmap",
    "tss_arch",
    "umap",
    "utr3_distribution",
    "utr3_volcano",
    "variability_heatmap",
    "velocity_phase",
    "velocity_stream",
]

# Every matplotlib export renders inside the publication rc_context; the
# ggtracks exports carry their own theme and the mapper is not a plot.
from sclr.pl._style import pub_style as _pub_style

_GRAMMAR_EXPORTS = frozenset({
    "tracks", "read_stack", "coverage", "sashimi", "junction_arc", "browser",
    "editing_track", "tss_arch", "protein_domains", "gene_body_coverage",
    "splicing_order_arrows", "mapper_from_gene",
})

import sys as _sys  # noqa: E402

_this = _sys.modules[__name__]
for _name in __all__:
    if _name not in _GRAMMAR_EXPORTS:
        setattr(_this, _name, _pub_style(getattr(_this, _name)))
del _sys, _this, _name
