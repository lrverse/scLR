"""Analysis tools for :class:`~sclr.LongData`.

- :func:`dtu` — differential transcript usage (4 methods)
- :func:`dsplice` — event-level differential splicing
- :func:`intron_retention` — RI subset of dsplice + IR-specific flags
- :func:`switch` — isoform switch along a covariate (pseudotime / categorical)
- :func:`markers` — per-cluster marker discovery (scanpy delegate)
- :func:`joint_embedding` — cross-modality embedding (concat_pca / wnn / mofa)
"""

from sclr.tl.dsplice import dsplice
from sclr.tl.dtu import dtu
from sclr.tl.embed import joint_embedding
from sclr.tl.intron_retention import intron_retention
from sclr.tl.markers import markers
from sclr.tl.switch import switch

__all__ = [
    "dsplice",
    "dtu",
    "intron_retention",
    "joint_embedding",
    "markers",
    "switch",
]

