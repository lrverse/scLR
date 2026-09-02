"""Analysis tools for :class:`~lrdata.LongData`.

Every public name is listed below. All but the three catalog-annotation
functions take a :class:`~lrdata.LongData`, accept ``copy=`` and write
their result to ``ld.mod[X].uns[key_added]`` in the canonical payload
shape (``params`` / ``source_modality`` / ``feature_axis`` / ``tables``
/ ``summary``); read tables back at ``uns[key]["tables"][name]``.

Catalog annotation (module-level on a :class:`~lrdata.TranscriptCatalog`,
not methods on the catalog itself, mirroring muon's ``muon.tl.*``):

- :func:`classify_sqanti` — SQANTI3-style novelty category per transcript
- :func:`predict_productivity` — FLAIR-style PRO/PTC/NST/NGO labels
- :func:`score_motifs` — MaxEntScan / SpliceAI splice-site scores

Differential isoform usage / expression:

- :func:`dtu` — differential transcript usage (chi2 / beta_binomial /
  dirichlet_multinomial / pseudobulk_glm)
- :func:`die` — Joglekar/Tilgner DIE (top-K isoforms + Fisher/χ²)
- :func:`markers` — per-cluster marker discovery; a
  :func:`scanpy.tl.rank_genes_groups` delegate, so the result keeps
  scanpy's record-array layout rather than the scLR payload shape
- :func:`classify_dtu_vs_dge` — MARVEL 4-class cross-tab of an existing
  DTU result against an existing DGE result (it joins, it never tests)
- :func:`apa_test` — differential polyA-site usage on ``mod["apa"]``
- :func:`alt_tss_test` / :func:`alt_tes_test` — differential alt-TSS /
  alt-TES usage on ``mod["tss"]`` / ``mod["tes"]``
- :func:`differential_utr3_length` — Mann-Whitney on the per-cell 3′UTR
  length proxy
- :func:`region_isoform_marker` — per-region isoform-marker test
- :func:`celltype_isoform_matrix` — per-(cell type × region) isoform
  aggregate; a summary table, not a test

Splicing events (PSI):

- :func:`dsplice` — event-level differential splicing
- :func:`intron_retention` — RI subset of dsplice + IR-specific flags

Switching along cell state:

- :func:`switch` — dominant-isoform switch between **categorical**
  sub-groups; raises if ``along`` is numeric
- :func:`traj_switch` — dominance flip along **continuous** pseudotime,
  per lineage, with split-half validation

Variability & diversity:

- :func:`splicing_variability` — per-gene Dirichlet-Multinomial
  over-dispersion LRT + 4-class label
- :func:`differential_variability` — Δρ between two conditions
  (permutation null)
- :func:`isoform_diversity` — per-(cell, gene) Shannon entropy of
  isoform usage

Coordination & networks:

- :func:`coordinated_splicing` — Spearman + matched permutation null +
  BH-FDR across pairs, optional Leiden modules
- :func:`coordinated_features` — the same network on event ψ or a
  junction ratio layer, cell-shuffle null
- :func:`differential_coordination` — per-condition networks + Jaccard
- :func:`isoform_coexpression` — WGCNA-style isoform co-expression modules
- :func:`rbp_association` — per-(target, RBP) Spearman; correlational,
  not causal

Clustering & embedding:

- :func:`cluster_by_splicing` — SCASL-style clustering of cells on their
  splicing landscape
- :func:`joint_embedding` — cross-modality embedding (concat_pca / mofa)
- :func:`wnn` — Weighted Nearest Neighbors graph across k ≥ 2 modalities

Spatial:

- :func:`spatial_isoform_test` — per-feature spatial autocorrelation;
  native Moran's I, or SPLISOSM HSIC kernels via the ``[spatial]`` extra

RNA velocity (both need the ``[velocity]`` extra; the unspliced /
spliced layers come from :func:`sclr.bam.classify_nascent_mature`):

- :func:`gene_velocity` — scVelo kinetics on ``mod["gene"]``
- :func:`isoform_velocity` — the same, per transcript
"""

from sclr.tl.alt_tss import alt_tes_test, alt_tss_test
from sclr.tl.apa import apa_test
from sclr.tl.cluster_by_splicing import cluster_by_splicing
from sclr.tl.coordinated_splicing import coordinated_features, coordinated_splicing
from sclr.tl.die import die
from sclr.tl.differential_coordination import differential_coordination
from sclr.tl.differential_variability import differential_variability
from sclr.tl.dsplice import dsplice
from sclr.tl.dtu import dtu
from sclr.tl.dtu_vs_dge import classify_dtu_vs_dge
from sclr.tl.embed import joint_embedding
from sclr.tl.intron_retention import intron_retention
from sclr.tl.isoform_coexpression import isoform_coexpression
from sclr.tl.isoform_diversity import isoform_diversity
from sclr.tl.junction_motif import score_motifs
from sclr.tl.markers import markers
from sclr.tl.productivity import predict_productivity
from sclr.tl.rbp_association import rbp_association
from sclr.tl.region import celltype_isoform_matrix, region_isoform_marker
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
    "celltype_isoform_matrix",
    "classify_dtu_vs_dge",
    "classify_sqanti",
    "cluster_by_splicing",
    "coordinated_features",
    "coordinated_splicing",
    "die",
    "differential_coordination",
    "differential_variability",
    "differential_utr3_length",
    "dsplice",
    "dtu",
    "gene_velocity",
    "intron_retention",
    "isoform_coexpression",
    "isoform_diversity",
    "isoform_velocity",
    "joint_embedding",
    "markers",
    "predict_productivity",
    "rbp_association",
    "region_isoform_marker",
    "score_motifs",
    "spatial_isoform_test",
    "splicing_variability",
    "switch",
    "traj_switch",
    "wnn",
]
