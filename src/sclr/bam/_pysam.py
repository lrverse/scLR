"""Lazy ``pysam`` import gateway.

Per DESIGN Principle 12, scLR's top-level ``import sclr`` must not
require ``pysam``. Anything in ``sclr.bam`` calls :func:`require_pysam`
at function entry so the error surfaces at call time, naming the install
extra explicitly. No try/except fallbacks: if ``pysam`` is absent, the
caller gets a clean :class:`ImportError`.
"""

from __future__ import annotations

from types import ModuleType


def require_pysam() -> ModuleType:
    """Return the imported ``pysam`` module or raise a helpful ImportError.

    Raises
    ------
    ImportError
        ``pysam`` is not installed. Message names the extra: ``sclr[bam]``.
    """
    try:
        import pysam  # noqa: PLC0415 — call-time import is the contract
    except ImportError as e:  # noqa: BLE001
        raise ImportError(
            "sclr.bam requires the optional `pysam` dependency. "
            "Install it with `pip install sclr[bam]` "
            "(or `pip install pysam`)."
        ) from e
    return pysam
