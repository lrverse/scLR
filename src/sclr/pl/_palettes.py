"""Palette and colormap resolution for the matplotlib ``sclr.pl`` plots.

:func:`resolve_palette` turns ``None`` / a palette name / a colormap name /
a colour sequence / a ``{category: colour}`` mapping into
``{category: hex}``; :func:`resolve_cmap` resolves a continuous colormap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.colors import Colormap

PaletteSpec = str | Sequence[str] | Mapping[str, str] | None
CmapSpec = str | Colormap | None

# tab20 hues, ten dark then ten light (matplotlib's own tab20 interleaves them).
DEFAULT_20: tuple[str, ...] = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
)

# House qualitative palettes (28 and 56 colours), adapted from omicverse.
SCLR_28: tuple[str, ...] = (
    "#1F577B", "#A56BA7", "#E0A7C8", "#7CBB5F", "#368650",
    "#01A0A7", "#75C8CC", "#E069A6", "#941456", "#FCBC10",
    "#EF7B77", "#279AD7", "#F0EEF0", "#EAEFC5", "#A499CC",
    "#5E4D9A", "#78C2ED", "#866017", "#9F987F", "#E0DFED",
    "#F0D7BC", "#D5B26C", "#D5DA48", "#B6B812", "#9DC3C3",
    "#A89C92", "#FEE00C", "#FEF2A1",
)

SCLR_56: tuple[str, ...] = (
    "#d60000", "#8c3bff", "#018700", "#00acc6", "#97ff00", "#ff7ed1",
    "#6b004f", "#ffa52f", "#00009c", "#857067", "#004942", "#4f2a00",
    "#00fdcf", "#bcb6ff", "#95b379", "#bf03b8", "#2466a1", "#280041",
    "#dbb3af", "#fdf490", "#4f445b", "#a37c00", "#ff7066", "#3f806e",
    "#82000c", "#a37bb3", "#344d00", "#9ae4ff", "#eb0077", "#2d000a",
    "#5d90ff", "#00c61f", "#5701aa", "#001d00", "#9a4600", "#959ea5",
    "#9a425b", "#001f31", "#c8c300", "#ffcfff", "#00bd9a", "#3615ff",
    "#2d2424", "#df57ff", "#bde6bf", "#7e4497", "#524f3b", "#d86600",
    "#647438", "#c17287", "#6e7489", "#809c03", "#bd8a64", "#623338",
    "#cacdda", "#6beb82",
)

# Volcano categories NS, p_only, effect_only, down, up.
VOLCANO_5: tuple[str, ...] = ("#bdbdbd", "#737373", "#9ecae1", "#3182bd", "#e6550d")

NAMED_PALETTES: dict[str, tuple[str, ...]] = {
    "default20": DEFAULT_20,
    "scLR28": SCLR_28,
    "scLR56": SCLR_56,
    "volcano5": VOLCANO_5,
}


def resolve_palette(categories: Sequence[str], palette: PaletteSpec = None) -> dict[str, str]:
    """Resolve a palette spec into a ``{category: hex_colour}`` mapping.

    Parameters
    ----------
    categories
        Categories needing colours; the returned dict keeps their order.
    palette
        ``None`` uses ``"default20"``; a :data:`NAMED_PALETTES` key or
        matplotlib colormap name; a colour sequence (cycled); or a
        ``{category: colour}`` mapping, back-filled from ``"default20"``.

    Returns
    -------
    dict[str, str]
        Hex colour per category.
    """
    cats = list(categories)
    if not cats:
        return {}
    if palette is None:
        palette = "default20"
    if isinstance(palette, Mapping):
        return {
            c: mcolors.to_hex(palette[c]) if c in palette else DEFAULT_20[i % len(DEFAULT_20)]
            for i, c in enumerate(cats)
        }
    if isinstance(palette, str):
        if palette in NAMED_PALETTES:
            colors: Sequence = NAMED_PALETTES[palette]
        else:
            cmap = mpl.colormaps[palette]
            colors = getattr(cmap, "colors", None)
            if colors is None:
                samples = np.linspace(0.0, 1.0, len(cats)) if len(cats) > 1 else [0.5]
                return {c: mcolors.to_hex(cmap(float(s))) for c, s in zip(cats, samples, strict=False)}
        return {c: mcolors.to_hex(colors[i % len(colors)]) for i, c in enumerate(cats)}
    colors = list(palette)
    if not colors:
        msg = "palette sequence is empty."
        raise ValueError(msg)
    return {c: mcolors.to_hex(colors[i % len(colors)]) for i, c in enumerate(cats)}


def resolve_cmap(cmap: CmapSpec = None, *, default: str = "viridis") -> Colormap:
    """Resolve ``None`` / a name / a :class:`Colormap` to a :class:`Colormap`."""
    return mpl.colormaps.get_cmap(default if cmap is None else cmap)
