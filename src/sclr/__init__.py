"""scLR — long-read single-cell transcriptomics in Python."""

from sclr._version import __version__
from sclr.core.catalog import TranscriptCatalog
from sclr.core.io import (
    read_flames,
    read_isoquant,
    read_scywalker,
    read_sicelore,
    read_wf_single_cell,
)
from sclr.core.longdata import LongData

# Import subpackages so `import sclr as lr; lr.pp.compute_qc(...)` works.
from sclr import pl, pp, tl  # noqa: E402  (must come after LongData import)

__all__ = [
    "LongData",
    "TranscriptCatalog",
    "pl",
    "pp",
    "tl",
    "read_flames",
    "read_isoquant",
    "read_scywalker",
    "read_sicelore",
    "read_wf_single_cell",
    "__version__",
]
