"""Preprocessing utilities for :class:`~sclr.LongData`.

Public surface mirrors scanpy's ``pp`` convention: functions mutate
``ldata`` in place by default and return ``None``; pass ``copy=True`` to
get a new instance instead.
"""

from sclr.pp.aggregate import aggregate_tx_to_gene
from sclr.pp.attach import attach_junction_confidence, attach_tcc
from sclr.pp.backup import backup_counts
from sclr.pp.coverage_profile import coverage_profile
from sclr.pp.derive_junctions import derive_junctions_from_transcripts
from sclr.pp.filter import (
    filter_cells,
    filter_genes,
    filter_junctions,
    filter_transcripts,
)
from sclr.pp.full_length import full_length_ratio
from sclr.pp.harmonize import harmonize_barcodes
from sclr.pp.hvi import highly_variable_isoforms
from sclr.pp.isoform_state import isoform_state
from sclr.pp.knn_impute_psi import knn_impute_psi
from sclr.pp.normalize import (
    log1p,
    normalize_clr,
    normalize_proportion,
    normalize_total,
)
from sclr.pp.psi import compute_psi
from sclr.pp.qc import compute_qc
from sclr.pp.refit import refit_quantification
from sclr.pp.sections import align_sections, concat_sections, mirror_obsm
from sclr.pp.sync import sync

__all__ = [
    "aggregate_tx_to_gene",
    "align_sections",
    "attach_junction_confidence",
    "attach_tcc",
    "backup_counts",
    "compute_psi",
    "compute_qc",
    "concat_sections",
    "coverage_profile",
    "derive_junctions_from_transcripts",
    "filter_cells",
    "filter_genes",
    "filter_junctions",
    "filter_transcripts",
    "full_length_ratio",
    "harmonize_barcodes",
    "highly_variable_isoforms",
    "isoform_state",
    "knn_impute_psi",
    "log1p",
    "mirror_obsm",
    "normalize_clr",
    "normalize_proportion",
    "normalize_total",
    "refit_quantification",
    "sync",
]

