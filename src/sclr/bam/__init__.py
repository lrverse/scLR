"""BAM-driven derivations into :class:`~sclr.LongData` modalities.

DESIGN §7. ``pysam`` is the only hard requirement; the rest of scLR
does not depend on it. Per Principle 12, importing this subpackage
does NOT eager-load ``pysam`` — the import succeeds even on systems
where ``pysam`` is missing — but every public function call here
goes through :func:`sclr.bam._pysam.require_pysam` and raises
``ImportError`` with the ``pip install sclr[bam]`` hint if needed.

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

The ``recover_*`` / ``derive_*`` entry points share the same options:
``bam_paths`` (single, iterable, or dict — summed), ``cb_tag`` /
``ub_tag``, ``bc_strip_regex``, ``min_mapq``, ``min_reads_per_umi``,
and ``write=True`` (in-place attach). They return the produced AnnData
either way. :func:`intra_read_coupling` shares the BAM-walk plumbing
but returns a DataFrame (per event-pair coupling stats) and writes the
addon §2.7 payload to ``ldata.uns``.
"""

from __future__ import annotations

from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._chrom import build_chrom_map
from sclr.bam._io import BamHandle, iter_reads, open_bam
from sclr.bam._umi import UmiVoteResult, collect_umi_evidence, umi_majority_vote
from sclr.bam.apa import recover_apa_from_bam
from sclr.bam.editing import recover_editing_from_bam
from sclr.bam.intra_read_coupling import intra_read_coupling
from sclr.bam.junction import derive_junction_matrix
from sclr.bam.nascent_mature import classify_nascent_mature
from sclr.bam.pileup import SitePileup, pileup
from sclr.bam.read_assignment import assign_reads_to_transcripts
from sclr.bam.splicing_order import splicing_order
from sclr.bam.tss_tes import recover_tss_tes_from_bam

__all__ = [
    "BamHandle",
    "SitePileup",
    "UmiVoteResult",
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
    "splicing_order",
    "umi_majority_vote",
]
