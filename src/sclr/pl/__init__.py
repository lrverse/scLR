"""Plotting utilities for :class:`~sclr.LongData`.

All plotting functions follow scanpy conventions:

- Default ``show=True`` calls ``plt.show()``; pass ``show=False`` to
  return the :class:`~matplotlib.axes.Axes` (or composite ``dict`` of
  axes) without showing — useful for further customization or saving.
- ``save="path.png"`` writes the figure to that path via
  :meth:`~matplotlib.figure.Figure.savefig`.

``matplotlib`` and ``seaborn`` are hard dependencies; ``scanpy`` is
required only for :func:`umap` (and is requested lazily there).
"""

from sclr.pl.composed import (
    composed_dotplot,
    composed_heatmap,
    composed_stacked_bar,
    composed_violin,
)
from sclr.pl.embed import umap
from sclr.pl.junction import junction_arc, sashimi
from sclr.pl.psi import psi_matrix
from sclr.pl.tracks import tracks

__all__ = [
    "composed_dotplot",
    "composed_heatmap",
    "composed_stacked_bar",
    "composed_violin",
    "junction_arc",
    "psi_matrix",
    "sashimi",
    "tracks",
    "umap",
]

