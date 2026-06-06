"""Grammar-of-graphics building blocks for scLR track/reads figures.

A small set of *real* ggplot2-python ``Geom``/``Stat`` citizens (modeled
on the canonical R package ``ggtranscript``) plus a genomic coordinate
system, all composable with faceting, scales and themes. These are
genomics-generic (no scLR/lrdata data-model coupling beyond the
coordinate mapper) and are intended to be promotable to a standalone
``ggtracks`` package once proven.

Public surface (built incrementally across the implementation phases):

* coordinates — :func:`scale_x_genomic`, :func:`coord_genomic`,
  :func:`genomic_transform`
* palettes    — :func:`track_palettes`
* range/intron/junction geoms + read-packing stat (added per phase)
"""

from __future__ import annotations

from .coords import coord_genomic, genomic_transform, scale_x_genomic
from .palettes import TRACK_PALETTES, track_palettes
from .theme import PUB_BASE_SIZE, theme_tracks
from .geom_range import GeomRange, geom_range
from .geom_intron import GeomIntron, StatIntron, geom_intron, to_intron
from .geom_junction import GeomJunction, geom_junction
from .stat_pileup import StatPileup, pack_rows
from .plot_tracks import Track, plot_tracks

__all__ = [
    # coordinates
    "scale_x_genomic",
    "coord_genomic",
    "genomic_transform",
    # palettes
    "track_palettes",
    "TRACK_PALETTES",
    # publication theme
    "theme_tracks",
    "PUB_BASE_SIZE",
    # range / intron geoms
    "GeomRange",
    "geom_range",
    "GeomIntron",
    "StatIntron",
    "geom_intron",
    "to_intron",
    # junction arcs
    "GeomJunction",
    "geom_junction",
    # read pileup
    "StatPileup",
    "pack_rows",
    # browser assembler
    "Track",
    "plot_tracks",
]
