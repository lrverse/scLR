"""Plotting utilities for :class:`~sclr.LongData`.

All plotting functions follow scanpy conventions:

- Default ``show=True`` calls ``plt.show()``; pass ``show=False`` to
  return the :class:`~matplotlib.axes.Axes` (or composite ``dict`` of
  axes) without showing — useful for further customization or saving.
- ``save="path.png"`` writes the figure to that path via
  :meth:`~matplotlib.figure.Figure.savefig`.

``matplotlib`` and ``seaborn`` are hard dependencies. Optional softer
dependencies (lazy-imported): ``scanpy`` (for :func:`umap`),
``squidpy`` (for the squidpy delegation path of :func:`spatial`),
``adjustText`` (for non-overlapping labels in :func:`dtu_volcano`),
``pysam`` (for BAM-driven plots: :func:`coverage`, :func:`read_stack`,
:func:`gene_body_coverage`).

Functions follow scanpy-style organization: one ``tl`` result type
gets one ``pl`` companion (``tl.dtu`` → ``pl.dtu_volcano``,
``tl.switch`` → ``pl.switch_plot``), keeping the API discoverable.
"""

from sclr.pl.composed import (
    composed_dotplot,
    composed_heatmap,
    composed_stacked_bar,
    composed_violin,
)
from sclr.pl.coverage import coverage
from sclr.pl.dtu import dtu_volcano
from sclr.pl.embed import umap
from sclr.pl.gene_body_coverage import gene_body_coverage
from sclr.pl.gene_report import gene_report
from sclr.pl.isoform_heatmap_percell import isoform_heatmap_percell
from sclr.pl.junction import junction_arc, sashimi
from sclr.pl.protein_domains import protein_domains
from sclr.pl.psi import psi_matrix
from sclr.pl.read_stack import read_stack
from sclr.pl.spatial import spatial
from sclr.pl.spatial_isoform import spatial_isoform, spatial_isoform_pie
from sclr.pl.switch import switch_plot
from sclr.pl.switch_grid import switch_grid
from sclr.pl.tracks import tracks

__all__ = [
    "composed_dotplot",
    "composed_heatmap",
    "composed_stacked_bar",
    "composed_violin",
    "coverage",
    "dtu_volcano",
    "gene_body_coverage",
    "gene_report",
    "isoform_heatmap_percell",
    "junction_arc",
    "protein_domains",
    "psi_matrix",
    "read_stack",
    "sashimi",
    "spatial",
    "spatial_isoform",
    "spatial_isoform_pie",
    "switch_grid",
    "switch_plot",
    "tracks",
    "umap",
]
