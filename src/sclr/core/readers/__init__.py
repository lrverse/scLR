"""Per-format readers that build a :class:`~lrdata.LongData`.

One module per upstream pipeline; the post-parse steps they share
live in :mod:`sclr.core._reader_utils`.
"""

from sclr.core.readers.flames import read_flames
from sclr.core.readers.gene_sr import attach_gene_sr, read_visium_sr
from sclr.core.readers.isoquant import read_isoquant
from sclr.core.readers.oarfish import read_oarfish
from sclr.core.readers.scalpel import read_scalpel
from sclr.core.readers.scywalker import read_scywalker
from sclr.core.readers.sicelore import read_sicelore
from sclr.core.readers.targeted_panel import read_targeted_panel
from sclr.core.readers.wf_single_cell import read_wf_single_cell
from sclr.core._reader_utils import VAR_GENE_SR_COLS

__all__ = [
    "VAR_GENE_SR_COLS",
    "attach_gene_sr",
    "read_flames",
    "read_isoquant",
    "read_oarfish",
    "read_scalpel",
    "read_scywalker",
    "read_sicelore",
    "read_targeted_panel",
    "read_visium_sr",
    "read_wf_single_cell",
]
