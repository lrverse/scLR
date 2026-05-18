"""Analysis tools for :class:`~sclr.LongData`.

- :func:`dtu` — differential transcript usage (4 methods)
- :func:`die` — Joglekar/Tilgner DIE (top-K isoforms + Fisher/χ²)
- :func:`apa_test` — differential polyA-site usage on ``mod["apa"]``
- :func:`dsplice` — event-level differential splicing
- :func:`intron_retention` — RI subset of dsplice + IR-specific flags
- :func:`switch` — isoform switch along a covariate (pseudotime / categorical)
- :func:`markers` — per-cluster marker discovery (scanpy delegate)
- :func:`joint_embedding` — cross-modality embedding (concat_pca / wnn / mofa)
"""

from sclr.tl.apa import apa_test
from sclr.tl.die import die
from sclr.tl.dsplice import dsplice
from sclr.tl.dtu import dtu
from sclr.tl.dtu_vs_dge import classify_dtu_vs_dge
from sclr.tl.embed import joint_embedding
from sclr.tl.intron_retention import intron_retention
from sclr.tl.markers import markers
from sclr.tl.region import celltype_isoform_matrix, region_isoform_marker
from sclr.tl.switch import switch

__all__ = [
    "apa_test",
    "celltype_isoform_matrix",
    "classify_dtu_vs_dge",
    "die",
    "dsplice",
    "dtu",
    "intron_retention",
    "joint_embedding",
    "markers",
    "region_isoform_marker",
    "switch",
]
