"""Built-in RBP reference list loader.

Files live in ``src/sclr/resources/rbp/{name}.txt``, one symbol per line,
with ``#``-prefixed comment lines allowed. The list of recognised names
is fixed (``BUILTIN_RBP_LISTS``); an unknown name raises ``ValueError``
naming the available built-ins.
"""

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
    """Load a built-in RBP gene list by name.

    Parameters
    ----------
    name
        One of :data:`BUILTIN_RBP_LISTS`.

    Returns
    -------
    list[str]
        Sorted, unique gene symbols.

    Raises
    ------
    ValueError
        If ``name`` is not a recognised built-in list. The error message
        enumerates every valid name.
    """
    if name not in BUILTIN_RBP_LISTS:
        raise ValueError(
            f"Unknown RBP list {name!r}. Available: "
            f"{', '.join(BUILTIN_RBP_LISTS)}."
        )
    path = _RBP_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"RBP list file is missing on disk: {path}. The wheel build "
            "may not include the resources directory; check pyproject "
            "hatch package data."
        )
    genes: list[str] = []
    with path.open() as fh:
        for line in fh:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                genes.append(stripped)
    return sorted(set(genes))
