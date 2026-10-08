"""Loader for the bundled RBP lists (``rbp/<name>.txt``, one symbol per line, ``#`` comments)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

__all__ = ["BUILTIN_RBP_LISTS", "load_rbp_list"]

_RBP_DIR = Path(__file__).parent / "rbp"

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
    lines = (line.strip() for line in (_RBP_DIR / f"{name}.txt").read_text().splitlines())
    return sorted({line for line in lines if line and not line.startswith("#")})
