"""Shipped reference resources (gene lists, palettes, etc.).

Currently exposes the RBP gene-symbol lists used by
:func:`sclr.tl.rbp_association`. The lists are flat text files (one
symbol per line, ``#``-comments allowed) under
``src/sclr/resources/rbp/`` so they ship with the wheel automatically
via the hatchling package include rule.
"""

from sclr.resources._loaders import BUILTIN_RBP_LISTS, load_rbp_list


__all__ = ["BUILTIN_RBP_LISTS", "load_rbp_list"]
