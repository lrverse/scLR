"""Analysis tools for :class:`~sclr.LongData`.

- :func:`dtu` — differential transcript usage (4 methods)
- :func:`die` — Joglekar/Tilgner DIE (top-K isoforms + Fisher/χ²)
- :func:`apa_test` — differential polyA-site usage on ``mod["apa"]``
- :func:`alt_tss_test` / :func:`alt_tes_test` — differential alt-TSS /
  alt-TES usage on ``mod["tss"]`` / ``mod["tes"]``
- :func:`dsplice` — event-level differential splicing
- :func:`intron_retention` — RI subset of dsplice + IR-specific flags
- :func:`switch` — isoform switch along a covariate (pseudotime / categorical)
- :func:`markers` — per-cluster marker discovery (scanpy delegate)
- :func:`joint_embedding` — cross-modality embedding (concat_pca / mofa)
- :func:`wnn` — Weighted Nearest Neighbors graph across k ≥ 2 modalities
"""

from sclr.tl.alt_tss import alt_tes_test, alt_tss_test
from sclr.tl.apa import apa_test
from sclr.tl.cluster_by_splicing import cluster_by_splicing
from sclr.tl.coordinated_splicing import coordinated_splicing
from sclr.tl.die import die
from sclr.tl.differential_coordination import differential_coordination
from sclr.tl.differential_variability import differential_variability
from sclr.tl.dsplice import dsplice
from sclr.tl.dtu import dtu
from sclr.tl.dtu_vs_dge import classify_dtu_vs_dge
from sclr.tl.embed import joint_embedding
from sclr.tl.intron_retention import intron_retention
from sclr.tl.isoform_diversity import isoform_diversity
from sclr.tl.markers import markers
from sclr.tl.rbp_association import rbp_association
from sclr.tl.region import celltype_isoform_matrix, region_isoform_marker
from sclr.tl.spatial_isoform_test import spatial_isoform_test
from sclr.tl.splicing_variability import splicing_variability
from sclr.tl.switch import switch
from sclr.tl.traj_switch import traj_switch
from sclr.tl.velocity import gene_velocity, isoform_velocity
from sclr.tl.wnn import wnn

__all__ = [
    "alt_tes_test",
    "alt_tss_test",
    "apa_test",
    "celltype_isoform_matrix",
    "classify_dtu_vs_dge",
    "cluster_by_splicing",
    "coordinated_splicing",
    "die",
    "differential_coordination",
    "differential_variability",
    "dsplice",
    "dtu",
    "intron_retention",
    "isoform_diversity",
    "joint_embedding",
    "markers",
    "rbp_association",
    "region_isoform_marker",
    "spatial_isoform_test",
    "splicing_variability",
    "gene_velocity",
    "isoform_velocity",
    "switch",
    "traj_switch",
    "wnn",
]
