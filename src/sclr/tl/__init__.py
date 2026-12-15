"""Analysis tools for :class:`~lrdata.LongData`.

Statistical tools accept a ``LongData`` (with ``copy=``) and write a
``{"params", "tables", "summary"}`` payload to ``ldata.mod[X].uns[key_added]``
or, for container-level analyses (``rbp_association``, ``predict_cis_splicing``,
``call_igh_clones``), to ``ldata.uns[key_added]``. Embedding, graph, clustering
and velocity tools (``joint_embedding``, ``wnn``, ``cluster_by_splicing``,
``gene_velocity``, ``isoform_velocity``) write directly to ``obsm`` / ``obsp`` /
``obs`` / ``layers`` and tool-specific ``uns`` blocks. Catalog tools
(``classify_sqanti``, ``predict_productivity``, ``score_motifs``) operate on a
:class:`~lrdata.TranscriptCatalog` and annotate it.
"""

from sclr.tl.allelic import (
    assign_allelic_clones,
    predict_cis_splicing,
    score_allelic_regions,
    segment_allelic_imbalance,
)
from sclr.tl.apa import alt_tes_test, alt_tss_test, apa_test
from sclr.tl.cluster_by_splicing import cluster_by_splicing
from sclr.tl.coordinated_splicing import coordinated_features, coordinated_splicing
from sclr.tl.die import die
from sclr.tl.differential_coordination import differential_coordination
from sclr.tl.differential_variability import differential_variability
from sclr.tl.dsplice import dsplice
from sclr.tl.dtu import dtu
from sclr.tl.dtu_vs_dge import classify_dtu_vs_dge
from sclr.tl.embed import joint_embedding
from sclr.tl.igh import call_igh_clones
from sclr.tl.isoform_coexpression import isoform_coexpression
from sclr.tl.isoform_diversity import isoform_diversity
from sclr.tl.junction_motif import score_motifs
from sclr.tl.markers import markers
from sclr.tl.productivity import predict_productivity
from sclr.tl.rbp_association import rbp_association
from sclr.tl.region import celltype_isoform_matrix
from sclr.tl.spatial_isoform_test import spatial_isoform_test
from sclr.tl.splicing_variability import splicing_variability
from sclr.tl.sqanti import classify_sqanti
from sclr.tl.switch import switch
from sclr.tl.traj_switch import traj_switch
from sclr.tl.utr3 import differential_utr3_length
from sclr.tl.velocity import gene_velocity, isoform_velocity
from sclr.tl.wnn import wnn

__all__ = [
    "alt_tes_test",
    "alt_tss_test",
    "apa_test",
    "assign_allelic_clones",
    "call_igh_clones",
    "celltype_isoform_matrix",
    "classify_dtu_vs_dge",
    "classify_sqanti",
    "cluster_by_splicing",
    "coordinated_features",
    "coordinated_splicing",
    "die",
    "differential_coordination",
    "differential_utr3_length",
    "differential_variability",
    "dsplice",
    "dtu",
    "gene_velocity",
    "isoform_coexpression",
    "isoform_diversity",
    "isoform_velocity",
    "joint_embedding",
    "markers",
    "predict_cis_splicing",
    "predict_productivity",
    "rbp_association",
    "score_allelic_regions",
    "score_motifs",
    "segment_allelic_imbalance",
    "spatial_isoform_test",
    "splicing_variability",
    "switch",
    "traj_switch",
    "wnn",
]
