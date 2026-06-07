"""Shared publication style for the matplotlib/seaborn ``sclr.pl`` figures.

The grammar (ggplot) track figures carry their own ``theme_tracks`` typography.
The historical matplotlib/seaborn ``pl.*`` functions instead each hardcoded
fonts and figure sizes, with no shared style — so defaults inherited
matplotlib's 10-pt fonts and oversized figures, not publication sizes.

:func:`pub_style` wraps such a function so it renders inside a matplotlib
``rc_context`` tuned for publication: ~7–8 pt fonts, thin axis lines, and a
300-dpi ``savefig`` default. It is applied to every non-grammar ``pl.*``
export in :mod:`sclr.pl`'s ``__init__``. Per-function ``figsize`` and any
explicit ``fontsize=`` still override these defaults (those are tuned
per-function), so the rc_context only governs the *unset* properties — which
is exactly the long tail of tick labels, axis titles, legends and suptitles
that were previously left at matplotlib defaults.

Layout/clipping on the **save** path is handled separately by
``_finalize_ax``/``_finalize_fig`` (``savefig(bbox_inches="tight")``).
"""

from __future__ import annotations

import functools
from typing import Callable

import matplotlib as mpl

__all__ = ["PUB_RCPARAMS", "pub_style"]

#: Publication rcParams for the matplotlib pl.* figures. Font sizes target
#: ~7–8 pt body / 6.5 pt ticks & legends (matplotlib default is 10 pt).
PUB_RCPARAMS: dict = {
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "legend.title_fontsize": 7,
    "figure.titlesize": 9,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "lines.linewidth": 1.0,
    "patch.linewidth": 0.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def pub_style(fn: Callable) -> Callable:
    """Wrap *fn* so it renders inside the publication ``rc_context``."""
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with mpl.rc_context(PUB_RCPARAMS):
            return fn(*args, **kwargs)
    return _wrapped
