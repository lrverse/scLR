"""Lazy ``scvelo`` import gateway.

The RNA-velocity path is optional, and both ``sclr.tl.velocity`` and
``sclr.pl.velocity`` need it — so the gateway lives above both rather
than in either. Mirrors :func:`sclr.bam._pysam.require_pysam`: called at
function entry so the error surfaces at call time naming the extra, with
no try/except fallback around the failure itself.
"""

from __future__ import annotations

from types import ModuleType


def require_scvelo(caller: str) -> ModuleType:
    """Return the imported ``scvelo`` module or raise a helpful ImportError.

    Parameters
    ----------
    caller
        Public function name(s) to name in the message, so the user sees
        which call needs the extra.

    Raises
    ------
    ImportError
        ``scvelo`` is not installed. Message names the extra:
        ``sclr[velocity]``.
    """
    try:
        import scvelo as scv  # noqa: PLC0415 — call-time import is the contract
    except ImportError as e:  # noqa: BLE001
        raise ImportError(
            f"{caller} require scvelo. Install via "
            "`pip install sclr[velocity]` (pulls scvelo>=0.3)."
        ) from e
    return scv
