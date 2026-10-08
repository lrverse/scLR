"""scLR — long-read single-cell transcriptomics in Python.

Built on `lrdata <https://github.com/jefferyUstc/lrdata>`_:
``LongData`` and ``TranscriptCatalog`` are re-exported from there
(``sclr.LongData is lrdata.LongData``); this package provides the
analysis layer — readers, ``pp`` / ``tl`` / ``pl`` / ``bam`` / ``ext``
functions, plus the multi-sample :func:`sclr.concat`.
"""

from lrdata import (
    LongData,
    TranscriptCatalog,
    read_h5lr,
    read_zarr,
    write_h5lr,
    write_zarr,
)

from sclr._version import __version__
from sclr.concat import concat
from sclr.core.readers import (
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

#: Subpackages reachable as ``sclr.<name>``, imported on first access (PEP 562)
#: so that ``import sclr`` does not pull the plotting stack.
_SUBPACKAGES = ("bam", "ext", "pl", "pp", "resources", "tl")


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        import importlib

        module = importlib.import_module(f"sclr.{name}")
        globals()[name] = module
        return module
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBPACKAGES))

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
    "read_zarr",
    "resources",
    "tl",
    "write_h5lr",
    "write_zarr",
]
