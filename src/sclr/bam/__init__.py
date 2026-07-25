"""BAM-driven derivations into :class:`~lrdata.LongData` modalities.

Importing this subpackage does not eager-load :mod:`pysam`; public
functions import it at call time and raise an ``ImportError`` with the
``pip install sclr[bam]`` hint when needed. BAM-consuming functions
resolve paths from ``ldata.bams`` and cell-to-sample labels from
``ldata.obs[sample_col]``. Alignment barcode matching uses
``ldata.obs["raw_barcode"]``.

Public surface
--------------
- :func:`open_bam`, :class:`BamHandle`, :func:`iter_reads`
- :func:`build_bam_bc_to_cell`, :func:`build_chrom_map`
- :func:`umi_majority_vote`, :func:`collect_umi_evidence`,
  :class:`UmiVoteResult`
- :func:`pileup`, :class:`SitePileup`
- :func:`recover_editing_from_bam`
- :func:`recover_apa_from_bam`
- :func:`derive_junction_matrix`
- :func:`intra_read_coupling`

The ``recover_*`` / ``derive_*`` entry points share the same BAM-walk
options: ``sample_col``, ``cb_tag`` / ``ub_tag``, ``min_mapq``,
``min_reads_per_umi``, and ``write=True`` for in-place attachment. They
return the produced AnnData either way. :func:`intra_read_coupling`
shares the BAM-walk plumbing but returns a DataFrame and writes its
payload to ``ldata.uns``.
"""

from __future__ import annotations

from sclr.bam._bc import build_bam_bc_to_cell, build_bam_bc_to_cell_from_obs
from sclr.bam._blocks import aligned_blocks
from sclr.bam._chrom import build_chrom_map
from sclr.bam._io import BamHandle, iter_reads, open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import (
    BamContext,
    BamSlice,
    resolve_bam_context,
    resolve_bam_slices,
)
from sclr.bam._umi import UmiVoteResult, collect_umi_evidence, umi_majority_vote
from sclr.bam.apa import recover_apa_from_bam
from sclr.bam.editing import recover_editing_from_bam
from sclr.bam.intra_read_coupling import (
    collect_read_event_matrix,
    intra_read_coupling,
)
from sclr.bam.junction import derive_junction_matrix
from sclr.bam.nascent_mature import classify_nascent_mature
from sclr.bam.pileup import SitePileup, pileup
from sclr.bam.read_assignment import assign_reads_to_transcripts
from sclr.bam.splicing_order import splicing_order
from sclr.bam.tss_tes import recover_tss_tes_from_bam

__all__ = [
    "BamSlice",
    "collect_read_event_matrix",
    "resolve_bam_slices",
    "require_pysam",
    "build_bam_bc_to_cell_from_obs",
    "BamContext",
    "BamHandle",
    "SitePileup",
    "UmiVoteResult",
    "aligned_blocks",
    "assign_reads_to_transcripts",
    "build_bam_bc_to_cell",
    "build_chrom_map",
    "classify_nascent_mature",
    "collect_umi_evidence",
    "derive_junction_matrix",
    "intra_read_coupling",
    "iter_reads",
    "open_bam",
    "pileup",
    "recover_apa_from_bam",
    "recover_editing_from_bam",
    "recover_tss_tes_from_bam",
    "resolve_bam_context",
    "splicing_order",
    "umi_majority_vote",
]
