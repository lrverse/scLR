"""Convention registries for scLR.

These constants define the contract that tests enforce. Changing any of them
is a breaking change.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Modality keys
# ---------------------------------------------------------------------------

GENE:       Final[str] = "gene"
TRANSCRIPT: Final[str] = "transcript"
JUNCTION:   Final[str] = "junction"
EVENT:      Final[str] = "event"

REQUIRED_MODALITIES: Final[frozenset[str]] = frozenset({GENE})
OPTIONAL_MODALITIES: Final[frozenset[str]] = frozenset({TRANSCRIPT, JUNCTION, EVENT})
ALL_MODALITIES:      Final[frozenset[str]] = REQUIRED_MODALITIES | OPTIONAL_MODALITIES

# ---------------------------------------------------------------------------
# Layer naming conventions
# ---------------------------------------------------------------------------

LAYERS_COUNT_LIKE:  Final[tuple[str, ...]] = ("counts", "normalized", "log1p")
LAYERS_TRANSCRIPT:  Final[tuple[str, ...]] = LAYERS_COUNT_LIKE + (
    "proportion",
    "clr",
    "full_length_ratio",
)
LAYERS_JUNCTION:    Final[tuple[str, ...]] = LAYERS_COUNT_LIKE + ("clr",)
# mod["event"].X is the ψ matrix (dense float32 with NaN). Inclusion/exclusion
# are stored as sparse integer layers.
LAYERS_EVENT:       Final[tuple[str, ...]] = ("inclusion", "exclusion")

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
)

VAR_EVENT_COLS: Final[tuple[str, ...]] = (
    "event_type",
    "gene_id",
    "alt_region",
    "coverage_min",
    "ri_approximate",
)

# ---------------------------------------------------------------------------
# Reserved uns keys
# ---------------------------------------------------------------------------

UNS_KEYS: Final[tuple[str, ...]] = (
    "catalog",
    "qc",
    "dtu",
    "dsplice",
    "switch",
    "intron_retention",
    "integration",
    "markers",
)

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
