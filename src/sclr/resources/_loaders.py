"""Loader for the bundled RBP lists (``rbp/<name>.txt``, one symbol per line, ``#`` comments)."""

from __future__ import annotations

from importlib.resources import files
from typing import Final

__all__ = ["BUILTIN_RBP_LISTS", "load_rbp_list"]

BUILTIN_RBP_LISTS: Final[tuple[str, ...]] = (
    "curated_splicing_human",
    "encode_eclip_human",
    "attract_human",
    "attract_mouse",
    "gerstberger_census_human",
    "rbpdb_human",
    "rbpdb_mouse",
)


def load_rbp_list(name: str) -> list[str]:
    """Sorted unique gene symbols of the built-in list ``name`` (one of :data:`BUILTIN_RBP_LISTS`)."""
    if name not in BUILTIN_RBP_LISTS:
        msg = f"Unknown RBP list {name!r}. Available: {', '.join(BUILTIN_RBP_LISTS)}."
        raise ValueError(msg)
    text = files("sclr.resources").joinpath("rbp", f"{name}.txt").read_text(encoding="utf-8")
    lines = (line.strip() for line in text.splitlines())
    return sorted({line for line in lines if line and not line.startswith("#")})
