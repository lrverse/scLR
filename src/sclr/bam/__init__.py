"""BAM-driven derivations into :class:`~lrdata.LongData` modalities and ``uns`` payloads.

``pysam`` is imported at call time. Every walker resolves BAM paths from
``ldata.bams`` and ``ldata.obs[sample_col]`` and matches reads to cells
through ``ldata.obs["raw_barcode"]``, scoped per BAM.
"""

from __future__ import annotations

from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._blocks import aligned_blocks
from sclr.bam._io import BamHandle, collapse_umis, iter_gene_reads, iter_reads, open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import BamContext, resolve_bam_context
from sclr.bam.alleles import recover_alleles_from_bam
from sclr.bam.allelic_splicing import allelic_splicing, count_allelic_junctions
from sclr.bam.apa import recover_apa_from_bam
from sclr.bam.editing import recover_editing_from_bam
from sclr.bam.igh import profile_igh_from_bam
from sclr.bam.intra_read_coupling import collect_read_event_matrix, intra_read_coupling
from sclr.bam.junction import derive_junction_matrix
from sclr.bam.molecules import extract_molecules
from sclr.bam.nascent_mature import classify_nascent_mature
from sclr.bam.read_assignment import assign_reads_to_transcripts
from sclr.bam.splicing_order import splicing_order
from sclr.bam.tss_tes import recover_tss_tes_from_bam

__all__ = [
    "BamContext",
    "BamHandle",
    "aligned_blocks",
    "allelic_splicing",
    "assign_reads_to_transcripts",
    "build_bam_bc_to_cell",
    "classify_nascent_mature",
    "collapse_umis",
    "collect_read_event_matrix",
    "count_allelic_junctions",
    "derive_junction_matrix",
    "extract_molecules",
    "intra_read_coupling",
    "iter_gene_reads",
    "iter_reads",
    "open_bam",
    "profile_igh_from_bam",
    "recover_alleles_from_bam",
    "recover_apa_from_bam",
    "recover_editing_from_bam",
    "recover_tss_tes_from_bam",
    "require_pysam",
    "resolve_bam_context",
    "splicing_order",
]
