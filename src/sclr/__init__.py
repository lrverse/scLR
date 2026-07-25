"""scLR — long-read single-cell transcriptomics in Python.

Built on `lrdata <https://github.com/jefferyUstc/lrdata>`_:
``LongData`` and ``TranscriptCatalog`` are re-exported from there
(``sclr.LongData is lrdata.LongData``); this package provides the
analysis layer — readers, ``pp`` / ``tl`` / ``pl`` / ``bam`` / ``ext``
functions, plus the multi-sample :func:`sclr.concat`.
"""

from lrdata import LongData, TranscriptCatalog

from sclr._version import __version__
from sclr.concat import concat
from sclr.io import read_h5lr, read_zarr, write_h5lr, write_zarr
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
from sclr.core.spatial_io import (
    read_slide_seq_lr,
    read_slide_tags,
    read_stereo_lr,
    read_visium_lr,
)

# Import subpackages so `import sclr as lr; lr.pp.compute_qc(...)` works.
# ``resources`` belongs here too: every other reference to it is a
# call-time import (to keep the package import light), so without this
# line ``sclr.resources`` is bound only once some code path happens to
# have run — which made access to it depend on what ran first.
from sclr import bam, ext, pl, pp, resources, tl  # noqa: E402

__all__ = [
    "LongData",
    "TranscriptCatalog",
    "__version__",
    "attach_gene_sr",
    "bam",
    "concat",
    "ext",
    "pl",
    "pp",
    "read_flames",
    "read_h5lr",
    "read_zarr",
    "write_h5lr",
    "write_zarr",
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
    "resources",
    "tl",
]
