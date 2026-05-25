"""Convention registries for scLR.

These constants define the contract that tests enforce. Changing any of them
is a breaking change.

Scope: RNA-level long-read transcriptomics. DNA-level modalities (SNV,
fusion as a chromosomal event, methylation, chromatin accessibility) are
deliberately out of scope — see DESIGN.md §intro.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Modality keys (RNA-level only)
# ---------------------------------------------------------------------------

GENE:       Final[str] = "gene"
TRANSCRIPT: Final[str] = "transcript"
JUNCTION:   Final[str] = "junction"
EVENT:      Final[str] = "event"

# Paired short-read companion to GENE (e.g., Illumina Visium gene matrix
# accompanying ONT/PacBio long-read isoforms). Same biological feature
# (genes) measured on a second platform; the feature set typically
# overlaps with GENE but is not identical (each platform misses different
# genes). Lets tl.wnn / tl.joint_embedding combine SR + LR signal from a
# single LongData instead of two parallel objects.
GENE_SR:    Final[str] = "gene_sr"

# Per-site RNA editing (A-to-I via ADAR, C-to-U via APOBEC, etc.).
# RNA editing is a *chemical modification* on the RNA molecule after
# transcription — distinct from DNA SNVs (which are out of scope).
# Semantically isomorphic to EVENT: dense float32 ratio matrix in
# [0, 1] with NaN where coverage is insufficient, plus raw count
# `layers["edited"]` and `["unedited"]`. Feature space is nucleotide-
# resolution editing sites — NOT covered by TranscriptCatalog (which is
# transcript/junction-level), so editing var carries its own
# chrom/pos/strand/ref/alt columns.
EDITING:    Final[str] = "editing"

# Per-site alternative polyadenylation (APA) usage. Cells × polyA-sites
# sparse int counts; var carries per-site genomic coordinates, the host
# gene, the resulting 3'UTR length, and an internal-priming-motif flag.
APA:        Final[str] = "apa"

# Per-site alternative TSS / TES usage — long-read-only signals.
# Each read's 5' aligned position is a candidate TSS for that molecule;
# the 3' end is a candidate TES / polyA cleavage site. Both are
# recovered per-(cell, UMI) molecule from the upstream BAM. Cells ×
# sites sparse int counts; var carries per-site genomic coordinates,
# host gene, distance to the nearest annotated site, and peak-cluster
# bookkeeping.
TSS:        Final[str] = "tss"
TES:        Final[str] = "tes"

REQUIRED_MODALITIES: Final[frozenset[str]] = frozenset({GENE, TRANSCRIPT})
OPTIONAL_MODALITIES: Final[frozenset[str]] = frozenset(
    {JUNCTION, EVENT, GENE_SR, EDITING, APA, TSS, TES}
)
ALL_MODALITIES:      Final[frozenset[str]] = REQUIRED_MODALITIES | OPTIONAL_MODALITIES

# ---------------------------------------------------------------------------
# Layer naming conventions
# ---------------------------------------------------------------------------

LAYERS_COUNT_LIKE:  Final[tuple[str, ...]] = ("counts", "normalized", "log1p")

# Transcript layers extend count-like trio with isoform-specific transforms:
#   em_counts : post-EM / oarfish refit ([31] LRGASP)
#   tcc       : transcript-compatibility-class counts ([34] Isosceles)
#   unspliced / spliced : long-read derived nascent / mature molecule
#                         counts from bam.classify_nascent_mature
#                         (scVelo-compatible layer names)
#   velocity  : per-cell per-transcript velocity vector written by
#               tl.isoform_velocity
LAYERS_TRANSCRIPT:  Final[tuple[str, ...]] = LAYERS_COUNT_LIKE + (
    "proportion",
    "clr",
    "full_length_ratio",
    "em_counts",
    "tcc",
    "unspliced",
    "spliced",
    "velocity",
)
LAYERS_JUNCTION:    Final[tuple[str, ...]] = LAYERS_COUNT_LIKE + ("clr",)
# mod["event"].X is the ψ matrix (dense float32 with NaN). Inclusion/exclusion
# are stored as sparse integer layers.
LAYERS_EVENT:       Final[tuple[str, ...]] = ("inclusion", "exclusion")
# mod["gene_sr"] follows the same convention as mod["gene"] — count-like.
LAYERS_GENE_SR:     Final[tuple[str, ...]] = LAYERS_COUNT_LIKE
# mod["editing"].X is the per-site editing ratio (dense float32 with NaN
# where coverage is insufficient). Raw counts live in "edited"/"unedited"
# layers (analogue of EVENT's "inclusion"/"exclusion").
LAYERS_EDITING:     Final[tuple[str, ...]] = ("edited", "unedited")
# mod["apa"] uses the count-like trio plus a per-gene proportion layer.
LAYERS_APA:         Final[tuple[str, ...]] = LAYERS_COUNT_LIKE + ("proportion",)
# mod["tss"] / mod["tes"] follow the same count-like + proportion contract.
LAYERS_TSS:         Final[tuple[str, ...]] = LAYERS_COUNT_LIKE + ("proportion",)
LAYERS_TES:         Final[tuple[str, ...]] = LAYERS_COUNT_LIKE + ("proportion",)

# ---------------------------------------------------------------------------
# Reserved obs columns (filled by pp.compute_qc)
# ---------------------------------------------------------------------------

QC_OBS_COLS: Final[tuple[str, ...]] = (
    "n_genes",
    "n_transcripts",
    "n_junctions",
    "total_counts_gene",
    "total_counts_transcript",
    "total_counts_junction",
    "pct_mito",
    "full_length_ratio",
    "polya_ratio",
    "mean_read_length",
)

# Extended obs columns for FFPE / panel / total-RNA assays. Populated when
# the matching uns["assay_mode"] or uns["protocol"] triggers them.
QC_OBS_COLS_EXTENDED: Final[tuple[str, ...]] = (
    "intron_frac",
    "nascent_frac",
    "on_target_frac",
    "n_panel_genes",
)

# ---------------------------------------------------------------------------
# Reserved var columns per modality
# ---------------------------------------------------------------------------

VAR_GENE_COLS: Final[tuple[str, ...]] = (
    "gene_name",
    "biotype",
    "chrom",
    "start",
    "end",
    "strand",
)

# Core transcript var columns produced by every reader. The "extended"
# tuple below holds opt-in enrichment columns set by
# catalog.classify_sqanti / catalog.predict_productivity / quantifier
# refits — not all readers populate these.
VAR_TRANSCRIPT_COLS: Final[tuple[str, ...]] = (
    "gene_id",
    "principal",
    "biotype",
    "length",
    "cds_length",
    "novel",
    "nmd",
    "id_base",
)

VAR_TRANSCRIPT_COLS_EXTENDED: Final[tuple[str, ...]] = (
    # SQANTI3-derived (catalog.classify_sqanti)
    "sqanti_category",
    "sqanti_subcategory",
    "coding_potential",
    "RTS_stage",
    "intra_priming_flag",
    "all_canonical_junctions",
    # Productivity (catalog.predict_productivity / FLAIR)
    "productivity",
    # Ambiguity bookkeeping (oarfish / Isosceles)
    "n_unique_reads",
    "n_ambiguous_reads",
    "ambig_fraction",
    # Passthrough fusion flag — NOT a fusion-calling feature; populated
    # only if FLAMES / catalog naturally identify a chimeric transcript.
    "is_fusion",
    "fusion_partner_gene_id",
)

VAR_JUNCTION_COLS: Final[tuple[str, ...]] = (
    "chrom",
    "start",
    "end",
    "strand",
    "motif",
    "canonical",
    "novel",
    "gene_id",
    "gene_ids_all",
    "donor_site",
    "acceptor_site",
    # Per-junction confidence (e.g., NanoSplicer best-vs-second probability).
    # NaN where unavailable.
    "confidence",
    # Splice-site motif scores written by catalog.score_motifs / sclr.core
    # .junction_motif.score_motifs. ``maxent_*`` are log2 scores (canonical
    # range 8-12); ``spliceai_*`` are probabilities in [0, 1]. NaN where
    # the flanking sequence couldn't be assembled (chrom edge / non-ACGT
    # base / chrom-naming mismatch).
    "maxent_5p",
    "maxent_3p",
    "spliceai_donor",
    "spliceai_acceptor",
)

VAR_EVENT_COLS: Final[tuple[str, ...]] = (
    "event_type",
    "gene_id",
    "alt_region",
    "coverage_min",
    "ri_approximate",
)

# Short-read paired gene matrix — same conventions as VAR_GENE_COLS.
VAR_GENE_SR_COLS: Final[tuple[str, ...]] = (
    "gene_name",
    "biotype",
    "chrom",
    "start",
    "end",
    "strand",
    "platform",   # e.g. "Illumina-Visium" — distinguishes when multiple SR sources
)

# Editing site var columns. Position is 1-based genomic coordinate of
# the edited base; ref/alt are single-character base codes. gene_id is
# the ENSMUSG of the host gene (NaN if intergenic).
VAR_EDITING_COLS: Final[tuple[str, ...]] = (
    "chrom",
    "pos",
    "strand",
    "ref_base",
    "alt_base",
    "gene_id",
    "transcript_ids",  # pipe-separated ENSMUST hosts
    "region",          # "CDS" | "UTR5" | "UTR3" | "intron" | "intergenic"
    "coverage_min",
)

# APA-site var columns. polya_position is the 1-based genomic coordinate
# of the cleavage site; utr_length is the resulting 3'UTR length;
# ip_motif flags internal-priming artifacts.
VAR_APA_COLS: Final[tuple[str, ...]] = (
    "gene_id",
    "chrom",
    "polya_position",
    "strand",
    "utr_length",
    "ip_motif",
)

# TSS-site var columns. tss_position is the 1-based genomic coordinate
# of the peak centre (median of supporting molecule consensus positions).
# peak_start / peak_end bound the cluster of consensus positions assigned
# to this peak. n_supporting_reads is the molecule count behind the peak
# at recovery time. distance_to_annotated_tss is the signed distance
# (bp) from the peak centre to the nearest annotated TSS in the
# catalog's transcripts table (NaN when no annotation was supplied at
# recovery time).
VAR_TSS_COLS: Final[tuple[str, ...]] = (
    "gene_id",
    "chrom",
    "tss_position",
    "strand",
    "peak_start",
    "peak_end",
    "n_supporting_reads",
    "distance_to_annotated_tss",
)

# TES-site var columns. Symmetric with VAR_TSS_COLS — same semantics
# applied to the 3' end of each molecule.
VAR_TES_COLS: Final[tuple[str, ...]] = (
    "gene_id",
    "chrom",
    "tes_position",
    "strand",
    "peak_start",
    "peak_end",
    "n_supporting_reads",
    "distance_to_annotated_tes",
)

# ---------------------------------------------------------------------------
# Reserved uns keys
# ---------------------------------------------------------------------------

# Container-level metadata. Per DESIGN Principle 8 / §12.1, every
# container-level field lives in uns — no .attrs, no custom top-level
# attribute. These keys are written by readers / users, not by tl.
UNS_META_KEYS: Final[tuple[str, ...]] = (
    "catalog",      # TranscriptCatalog (serialized via to_h5 / from_h5)
    "provenance",   # {modality: {source_tool, tool_version, command_line,
                    #              input_files, output_files,
                    #              reader_version, read_at}}
    "bam_paths",    # str | dict[str, str]; container references upstream
                    # BAM (Path stringified for h5 portability), bam.*
                    # opens on demand. BAM data is NOT loaded into memory.
    "samples",      # {sample_id: {meta}} for multi-sample objects
    "panel",        # {genes: List[str], bed_path: str} for targeted panels
    "protocol",     # Literal["polya", "total_rna"]; drives QC optionality
    "assay_mode",   # Literal["3prime", "5prime", "full_length",
                    #          "random_primer_ffpe", "targeted_panel"]
)

# Tool-result keys (written by tl/pp/ext).
UNS_TOOL_KEYS: Final[tuple[str, ...]] = (
    "qc",
    "dtu",
    "dsplice",
    "switch",
    "traj_switch",
    "gene_velocity",
    "isoform_velocity",
    "intron_retention",
    "markers",
    "coverage_profile",
    "sqanti_qc",
    # tl.wnn provenance + neighbors-key block (scanpy-compatible)
    "wnn",
    # Splicing-variability / coordination / differential / RBP tool
    # result keys. Each is the canonical addon §2.7 payload:
    # `{params, schema_version, source_modality, feature_axis, tables,
    # summary, **tables_at_toplevel}`.
    "isoform_state",
    "splicing_variability",
    "coordinated_splicing",
    "differential_variability",
    "differential_coordination",
    "rbp_association",
    # bam.intra_read_coupling — within-molecule event-pair coupling.
    # Lives at ldata.uns[key] (LongData-level, since it combines
    # catalog + raw BAM evidence, not any single modality).
    "intra_read_coupling",
    # tl.alt_tss_test / tl.alt_tes_test — differential alternative
    # 5'/3'-end usage; addon §2.7 payload written to mod[tss/tes].uns.
    "alt_tss",
    "alt_tes",
    # bam.splicing_order — co-transcriptional splicing order between
    # intron pairs of the same gene. Lives at ldata.uns[key].
    "splicing_order",
    # bam.assign_reads_to_transcripts — per-read transcript identity
    # table (long-form). Lives at ldata.uns[key] when write=True.
    "read_tx_assignment",
    # tl.isoform_diversity — per-cell Shannon entropy of isoform
    # usage. Lives at ldata.gene.uns[key].
    "isoform_diversity",
)

UNS_KEYS: Final[tuple[str, ...]] = UNS_META_KEYS + UNS_TOOL_KEYS

# ---------------------------------------------------------------------------
# Reserved obsp keys (cell-cell connectivity graphs)
# ---------------------------------------------------------------------------

# scverse convention: connectivity graphs (KNN, WKNN, similarity matrices)
# live in `obsp`, not in `uns`. These keys are attached to a *modality*
# (e.g., ldata.event.obsp[...]), not the parent MuData.
OBSP_KEYS: Final[tuple[str, ...]] = (
    "connectivities",
    "distances",
    # SCASL weighted-KNN computed from the splicing landscape, written by
    # tl.cluster_by_splicing / pp.knn_impute_psi.
    "splicing_connectivities",
)

# ---------------------------------------------------------------------------
# Reserved varp keys (feature-feature graphs)
# ---------------------------------------------------------------------------

# scverse convention (addon §2.1 / §2.5): feature-feature graphs live in
# `varp` on the feature-axis modality, while cell-cell graphs live in
# `obsp`. Coordination networks are feature-feature, so they belong in
# `varp` whenever the network spans the full feature axis.
VARP_KEYS: Final[tuple[str, ...]] = (
    "coordinated_splicing_connectivities",
    "differential_coordination_connectivities",
)

# ---------------------------------------------------------------------------
# Result-payload schema version (addon §2.7)
# ---------------------------------------------------------------------------

# Stamped on every `tl.*` payload written via
# `sclr._resolvers.write_uns_payload`. Bumped (with a migration helper in
# `sclr.io._compat`) when any payload key changes shape.
RESULT_SCHEMA_VERSION: Final[str] = "1.0"

# ---------------------------------------------------------------------------
# Splicing event types (SUPPA2 nomenclature)
# ---------------------------------------------------------------------------

EVENT_TYPES: Final[tuple[str, ...]] = (
    "SE",    # skipped exon
    "A5SS",  # alternative 5' splice site
    "A3SS",  # alternative 3' splice site
    "RI",    # retained intron
    "MX",    # mutually exclusive exons
    "AF",    # alternative first exon
    "AL",    # alternative last exon
)

# ---------------------------------------------------------------------------
# Assay-mode and protocol enumerations (stored in uns)
# ---------------------------------------------------------------------------

# Drives pp.compute_qc default thresholds and which QC columns are emitted.
ASSAY_MODES: Final[tuple[str, ...]] = (
    "3prime",
    "5prime",
    "full_length",
    "random_primer_ffpe",
    "targeted_panel",
)

# When "total_rna", polyA QC columns become optional and intron-retained
# transcripts are not filtered as artifacts ([14] VASA-seq).
PROTOCOLS: Final[tuple[str, ...]] = ("polya", "total_rna")
