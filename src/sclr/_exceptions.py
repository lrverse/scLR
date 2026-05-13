"""Exception hierarchy for scLR.

All scLR errors derive from :class:`scLRError` so library users can catch
the whole family with one ``except``.
"""

from __future__ import annotations


class scLRError(Exception):
    """Base class for all scLR errors."""


class ModalityMissingError(scLRError):
    """Raised when a function requires a modality that isn't present.

    Always carries a hint about how to provide the missing modality (which
    reader to use, or how to assign an AnnData under ``ldata.mod[...]``).
    """


class CellAlignmentError(scLRError):
    """Raised when ``obs_names`` disagree across modalities.

    Two forms:
    - set mismatch: cell barcodes differ (always raises)
    - order mismatch: same set but different order (raises unless ``strict=False``)
    """


class CatalogError(scLRError):
    """Raised when the structural :class:`TranscriptCatalog` is absent or inconsistent."""


class ValidationError(scLRError):
    """Raised when inputs violate the data-structure contract.

    Examples: unknown modality key, wrong dtype, mismatched shapes between
    catalog tables and sparse mappings.
    """
