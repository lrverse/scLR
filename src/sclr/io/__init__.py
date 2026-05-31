"""Native ``.h5lr`` IO re-exported from :mod:`lrdata`.

Reader entry points (``read_flames``, ``read_isoquant``,
``read_sicelore``, etc.) live in :mod:`sclr.core.io` and are re-exported
at the top level (``sclr.read_flames``, ...).
"""

from lrdata import read_h5lr, read_zarr, write_h5lr, write_zarr


__all__ = [
    "read_h5lr",
    "read_zarr",
    "write_h5lr",
    "write_zarr",
]
