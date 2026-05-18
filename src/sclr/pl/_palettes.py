"""Palette and colormap resolution for :mod:`sclr.pl`.

The single entry point :func:`resolve_palette` accepts any of:

- ``None`` — use the named ``default`` palette (default ``"default20"``).
- ``str`` — either a name in :data:`NAMED_PALETTES`, or a matplotlib
  colormap name. Qualitative (``ListedColormap``) and continuous
  colormaps are both handled.
- ``Sequence[str]`` — list of colors, cycled if shorter than the number
  of categories.
- ``Mapping[str, str]`` — explicit ``{category: color}`` mapping; missing
  categories are filled from the named ``default`` so a partial dict is
  always safe.

For continuous coloring, see :func:`resolve_cmap`, which takes a
``cmap`` spec (``str`` colormap name or :class:`matplotlib.colors.Colormap`)
and returns a :class:`Colormap`.

Why a dedicated module?
-----------------------
Every plotting function in scLR needs to map categorical labels to
stable colors. Without a single source of truth, ``composed_stacked_bar``,
``switch_plot``, and ``spatial`` would each grow their own ad-hoc
``cmap``/``palette`` logic, drift apart, and surprise users when the
same cluster label produces different colors across plots.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Union

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Colormap

from sclr._exceptions import ValidationError

# A type alias for "anything we'll accept as a categorical palette spec".
PaletteSpec = Union[str, Sequence[str], Mapping[str, str], None]

# A type alias for "anything we'll accept as a continuous colormap spec".
CmapSpec = Union[str, Colormap, None]


# ---------------------------------------------------------------------------
# Curated named palettes
# ---------------------------------------------------------------------------

# 20-color qualitative palette. Same hues as matplotlib's "tab20" but listed
# explicitly so the order is stable across matplotlib versions.
DEFAULT_20: tuple[str, ...] = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
)

# Omicverse-style qualitative palettes. These are intentionally more
# spacious than tab10/tab20 for biological categories such as regions,
# clusters, isoforms, and cell states. The first 28 colors mirror
# omicverse.pl._palette.sc_color; the 56-color extension follows its
# high-separation palette for larger atlases.
OMICVERSE_28: tuple[str, ...] = (
    "#1F577B", "#A56BA7", "#E0A7C8", "#7CBB5F", "#368650",
    "#01A0A7", "#75C8CC", "#E069A6", "#941456", "#FCBC10",
    "#EF7B77", "#279AD7", "#F0EEF0", "#EAEFC5", "#A499CC",
    "#5E4D9A", "#78C2ED", "#866017", "#9F987F", "#E0DFED",
    "#F0D7BC", "#D5B26C", "#D5DA48", "#B6B812", "#9DC3C3",
    "#A89C92", "#FEE00C", "#FEF2A1",
)

OMICVERSE_56: tuple[str, ...] = (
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

# 5-category palette for volcano plots (NS, p_only, effect_only, down, up).
# Designed to be colorblind-friendly: greys for non-significant, blue/red
# for biologically meaningful directionality.
VOLCANO_5: tuple[str, ...] = (
    "#bdbdbd",  # NS                — neutral grey
    "#737373",  # p_only            — darker grey (significant by p, small effect)
    "#9ecae1",  # effect_only       — light blue (large effect, not significant)
    "#3182bd",  # down              — blue
    "#e6550d",  # up                — orange-red
)

NAMED_PALETTES: dict[str, tuple[str, ...]] = {
    "default20": DEFAULT_20,
    "scLR20": DEFAULT_20,
    "omicverse28": OMICVERSE_28,
    "omicverse56": OMICVERSE_56,
    "scLR28": OMICVERSE_28,
    "scLR56": OMICVERSE_56,
    "volcano5": VOLCANO_5,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_palette(
    categories: Sequence[str],
    palette: PaletteSpec = None,
    *,
    default: str = "default20",
    na_color: str = "#cccccc",
) -> dict[str, str]:
    """Resolve a palette spec into a ``{category: hex_color}`` mapping.

    Parameters
    ----------
    categories
        The categories that need colors. Order is preserved in the
        returned dict, so callers can iterate over it for stable legend
        order.
    palette
        See module docstring. ``None`` uses ``default``.
    default
        Name of the fallback palette used when ``palette`` is ``None``
        and when filling missing keys from a partial ``Mapping``.
        Must be a key of :data:`NAMED_PALETTES`.
    na_color
        Reserved hex color for ``NaN`` / missing categories. Not used by
        this function directly but exposed here as the canonical default
        so consumers (``spatial``, ``dtu_volcano``) share the same value.

    Returns
    -------
    dict[str, str]
        Order matches ``categories``. All values are hex strings (so they
        round-trip cleanly through h5 / JSON if needed).

    Raises
    ------
    ValidationError
        Unsupported spec type, unknown named palette, empty sequence,
        or a colormap name that matplotlib doesn't recognize.
    """
    cats = list(categories)
    if not cats:
        return {}

    if default not in NAMED_PALETTES:
        raise ValidationError(
            f"default palette {default!r} is not in NAMED_PALETTES "
            f"(known: {sorted(NAMED_PALETTES)}). This is a programmer "
            f"error in the calling plot function; pick a valid default."
        )

    if palette is None:
        palette = default

    if isinstance(palette, Mapping):
        return _resolve_mapping(cats, palette, default=default)

    if isinstance(palette, str):
        return _resolve_string(cats, palette)

    # Treat as a generic sequence-of-colors. (Strings are also Sequence,
    # so the str branch above must come first.)
    if isinstance(palette, Sequence):
        return _resolve_sequence(cats, palette)

    raise ValidationError(
        f"unsupported palette type {type(palette).__name__!r}; expected "
        f"None, str, Sequence[str], or Mapping[str, str]."
    )


def resolve_cmap(cmap: CmapSpec = None, *, default: str = "viridis") -> Colormap:
    """Resolve a continuous-colormap spec to a :class:`Colormap` instance.

    Parameters
    ----------
    cmap
        ``None`` → use ``default``; ``str`` → matplotlib lookup;
        :class:`Colormap` → passthrough.
    default
        Matplotlib colormap name to fall back to.

    Raises
    ------
    ValidationError
        Unknown colormap name.
    """
    if cmap is None:
        cmap = default
    if isinstance(cmap, Colormap):
        return cmap
    if isinstance(cmap, str):
        try:
            return mpl.colormaps[cmap]
        except (KeyError, ValueError) as exc:
            raise ValidationError(
                f"unknown matplotlib colormap {cmap!r}; available include "
                f"viridis, magma, inferno, coolwarm, RdBu_r, ..."
            ) from exc
    raise ValidationError(
        f"cmap must be None, str, or matplotlib Colormap; got "
        f"{type(cmap).__name__!r}."
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_mapping(
    categories: list[str],
    palette: Mapping[str, str],
    *,
    default: str,
) -> dict[str, str]:
    """User supplied a partial or full {cat: color} mapping. Fill blanks."""
    out: dict[str, str] = {}
    missing: list[str] = []
    for c in categories:
        if c in palette:
            out[c] = _to_hex(palette[c], context=f"palette[{c!r}]")
        else:
            missing.append(c)
    if missing:
        backup = _expand_named_palette(default, len(missing))
        for c, color in zip(missing, backup):
            out[c] = color
    return out


def _resolve_string(categories: list[str], palette: str) -> dict[str, str]:
    """``palette`` is a name. Try NAMED_PALETTES first, then matplotlib."""
    if palette in NAMED_PALETTES:
        colors = NAMED_PALETTES[palette]
        return {c: colors[i % len(colors)] for i, c in enumerate(categories)}

    try:
        cmap = mpl.colormaps[palette]
    except (KeyError, ValueError) as exc:
        raise ValidationError(
            f"palette {palette!r} is neither a known named palette "
            f"({sorted(NAMED_PALETTES)}) nor a matplotlib colormap. "
            f"Pass a list of colors or a mapping for full control."
        ) from exc

    # Qualitative (ListedColormap) — use discrete entries.
    listed = getattr(cmap, "colors", None)
    if listed is not None:
        return {
            c: mcolors.to_hex(listed[i % len(listed)])
            for i, c in enumerate(categories)
        }

    # Continuous — sample n distinct points.
    n = len(categories)
    if n == 1:
        samples = np.array([0.5])
    else:
        samples = np.linspace(0.0, 1.0, n)
    return {c: mcolors.to_hex(cmap(float(s))) for c, s in zip(categories, samples)}


def _resolve_sequence(
    categories: list[str],
    palette: Sequence[str],
) -> dict[str, str]:
    colors = list(palette)
    if not colors:
        raise ValidationError("palette sequence is empty.")
    return {
        c: _to_hex(colors[i % len(colors)], context=f"palette[{i}]")
        for i, c in enumerate(categories)
    }


def _expand_named_palette(name: str, n: int) -> list[str]:
    """Repeat a named palette up to ``n`` colors."""
    colors = NAMED_PALETTES[name]
    return [colors[i % len(colors)] for i in range(n)]


def _to_hex(color: str, *, context: str) -> str:
    """Validate that ``color`` is parseable; return its hex form."""
    try:
        return mcolors.to_hex(color)
    except (ValueError, TypeError) as exc:
        raise ValidationError(
            f"{context}: {color!r} is not a valid matplotlib color."
        ) from exc
