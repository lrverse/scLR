"""Exception hierarchy for scLR.

Data-structure errors live in :mod:`lrdata` and use the Python built-ins
(:class:`ValueError`, :class:`TypeError`, :class:`KeyError`,
:class:`FileNotFoundError`). scLR contributes only two narrow,
domain-specific exception classes:

- :class:`scLRError` — base class so library users can catch the whole
  scLR-specific family with one ``except``.
- :class:`StatisticalError` — raised by statistical primitives when no
  defined result is possible (singular design matrix, zero-row
  contingency, optimizer divergence on a non-degenerate problem).
"""

from __future__ import annotations


class scLRError(Exception):
    """Base class for scLR-specific errors."""


class StatisticalError(scLRError):
    """Raised when a statistical primitive cannot produce a defined result.

    Examples: a contingency table with a zero row/column sum, an
    optimizer that fails to converge on a non-degenerate problem, a
    permutation null where no draws are usable. These conditions are
    surfaced rather than silently returning NaN so callers can decide
    whether to skip the feature or escalate.
    """
