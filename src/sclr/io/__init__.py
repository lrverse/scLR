"""I/O helpers that complement the reader functions in :mod:`sclr.core.io`.

The reader functions themselves (``read_flames``, ``read_isoquant``,
``read_sicelore``, etc.) are re-exported at the top level
(``sclr.read_flames``, ...). This subpackage hosts the *complementary*
pieces:

- :func:`migrate_v0_to_v1` — upgrade a LongData written by scLR < 1.0
  to the v1.0 ``tl.*`` result-payload contract (addon §2.7).
"""

from sclr.io._compat import migrate_v0_to_v1


__all__ = ["migrate_v0_to_v1"]
