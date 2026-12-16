"""Call-time ``scvelo`` import for the ``[velocity]`` extra."""

from __future__ import annotations

from types import ModuleType


def require_scvelo() -> ModuleType:
    """Return the ``scvelo`` module, or raise ``ImportError`` naming the extra."""
    try:
        import scvelo as scv
    except ImportError as e:
        msg = "scvelo is required: pip install 'sclr-python[velocity]'"
        raise ImportError(msg) from e
    return scv
