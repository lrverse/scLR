"""Call-time ``pysam`` import, so ``import sclr`` never requires it."""

from __future__ import annotations

from types import ModuleType


def require_pysam() -> ModuleType:
    """Return the ``pysam`` module, or raise an ImportError naming the ``sclr-python[bam]`` extra."""
    try:
        import pysam
    except ModuleNotFoundError as e:
        if e.name != "pysam":
            raise
        msg = "sclr.bam requires the optional `pysam` dependency: `pip install sclr-python[bam]` (or `pip install pysam`)"
        raise ImportError(msg) from e
    return pysam
