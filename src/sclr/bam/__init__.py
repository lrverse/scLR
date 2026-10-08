"""BAM-driven derivations into :class:`~lrdata.LongData` modalities and ``uns`` payloads.

``pysam`` is imported at call time. Every walker resolves BAM paths from
``ldata.bams`` and ``ldata.obs[sample_col]`` and matches reads to cells
through ``ldata.obs["raw_barcode"]``, scoped per BAM.
"""

from __future__ import annotations

from sclr.bam._bc import build_bam_bc_to_cell, build_bam_bc_to_cell_from_obs
from sclr.bam._blocks import aligned_blocks
from sclr.bam._io import BamHandle, iter_reads, open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import BamContext, resolve_bam_context
from sclr.bam.apa import recover_apa_from_bam
from sclr.bam.editing import recover_editing_from_bam
from sclr.bam.intra_read_coupling import collect_read_event_matrix, intra_read_coupling
from sclr.bam.junction import derive_junction_matrix
from sclr.bam.nascent_mature import classify_nascent_mature
from sclr.bam.read_assignment import assign_reads_to_transcripts
from sclr.bam.splicing_order import splicing_order
from sclr.bam.tss_tes import recover_tss_tes_from_bam

__all__ = [
    "BamContext",
    "BamHandle",
    "aligned_blocks",
    "assign_reads_to_transcripts",
    "build_bam_bc_to_cell",
    "build_bam_bc_to_cell_from_obs",
    "classify_nascent_mature",
    "collect_read_event_matrix",
    "derive_junction_matrix",
    "intra_read_coupling",
    "iter_reads",
    "open_bam",
    "recover_apa_from_bam",
    "recover_editing_from_bam",
    "recover_tss_tes_from_bam",
    "require_pysam",
    "resolve_bam_context",
    "splicing_order",
]
