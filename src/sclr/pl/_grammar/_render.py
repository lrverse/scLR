"""Shared finalize hook for grammar-based (ggplot) ``pl.*`` functions.

Mirrors the scanpy ``show=``/``save=`` convention used by the matplotlib
plots (``sclr.pl._utils._finalize_ax``) but for Biobabel ``ggplot``
objects: a ``ggplot`` always renders itself in notebooks, so we return it
unconditionally and only add the ``save=`` side effect. ``show=False`` is
kept for API symmetry with the rest of ``pl``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import ggplot2_py as gg

__all__ = ["finalize_gg"]


def finalize_gg(
    plot: Any,
    *,
    show: bool = True,
    save: Union[str, Path, None] = None,
    width: float = 8.0,
    height: float = 4.0,
    dpi: int = 300,
) -> Any:
    """Apply ``save=`` and return the ``ggplot``.

    Unlike the matplotlib finalize (which returns an ``Axes`` and may call
    ``plt.show()``), a ``ggplot`` is the composable, inspectable artifact
    we want callers to keep — so it is always returned. ``save`` writes a
    raster/vector file via :func:`ggplot2_py.ggsave`.
    """
    if save is not None:
        gg.ggsave(str(save), plot, width=width, height=height, dpi=dpi)
    return plot
