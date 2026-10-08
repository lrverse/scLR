"""Publication matplotlib style applied to every matplotlib ``sclr.pl`` export.

:func:`pub_style` wraps a plotting function so it renders inside a
``rc_context`` with ~7–8 pt fonts, thin axis lines and 300-dpi ``savefig``
defaults; explicit ``figsize`` / ``fontsize`` arguments still override.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import matplotlib as mpl

__all__ = ["PUB_RCPARAMS", "pub_style"]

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
