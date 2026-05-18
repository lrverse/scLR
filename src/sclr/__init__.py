"""scLR — long-read single-cell transcriptomics in Python."""

from sclr._version import __version__
from sclr.core.catalog import TranscriptCatalog
from sclr.core.io import (
    attach_gene_sr,
    read_flames,
    read_isoquant,
    read_oarfish,
    read_scalpel,
    read_scywalker,
    read_sicelore,
    read_targeted_panel,
    read_visium_sr,
    read_wf_single_cell,
)
from sclr.core.longdata import LongData
from sclr.core.spatial_io import (
    read_slide_seq_lr,
    read_slide_tags,
    read_stereo_lr,
    read_visium_lr,
)

# Import subpackages so `import sclr as lr; lr.pp.compute_qc(...)` works.
# `bam` is a subpackage; importing it does NOT eager-load `pysam` (per
# DESIGN Principle 12 — only the recover_* functions touch pysam, and
# only at call time).
from sclr import bam, ext, pl, pp, tl  # noqa: E402  (must come after LongData import)

__all__ = [
    "LongData",
    "TranscriptCatalog",
    "__version__",
    "attach_gene_sr",
    "bam",
    "ext",
    "pl",
    "pp",
    "read_flames",
    "read_isoquant",
    "read_oarfish",
    "read_scalpel",
    "read_scywalker",
    "read_sicelore",
    "read_slide_seq_lr",
    "read_slide_tags",
    "read_stereo_lr",
    "read_targeted_panel",
    "read_visium_lr",
    "read_visium_sr",
    "read_wf_single_cell",
    "tl",
]
