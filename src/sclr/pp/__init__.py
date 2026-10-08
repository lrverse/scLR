"""Preprocessing for :class:`~sclr.LongData`.

Functions mutate the container in place and return ``None``; ``copy=True``
returns a modified copy instead. :func:`attach_tcc`, :func:`sync` and
:func:`mirror_obsm` are setters, :func:`attach_junction_confidence`
returns a count and :func:`coverage_profile` returns a DataFrame.
"""

from sclr._resolvers import mirror_obsm
from sclr.pp.aggregate import aggregate_tx_to_gene
from sclr.pp.attach import attach_junction_confidence, attach_tcc
from sclr.pp.backup import backup_counts
from sclr.pp.coverage_profile import coverage_profile
from sclr.pp.filter import (
    filter_cells,
    filter_genes,
    filter_junctions,
    filter_transcripts,
)
from sclr.pp.full_length import full_length_ratio
from sclr.pp.harmonize import (
    harmonize_barcodes,
    harmonize_ids,
    harmonize_junction_ids,
    qualify_modality_ids,
)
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
from sclr.pp.sync import sync
from sclr.pp.utr3 import utr3_length_matrix, utr3_lengths

__all__ = [
    "aggregate_tx_to_gene",
    "attach_junction_confidence",
    "attach_tcc",
    "backup_counts",
    "compute_psi",
    "compute_qc",
    "coverage_profile",
    "filter_cells",
    "filter_genes",
    "filter_junctions",
    "filter_transcripts",
    "full_length_ratio",
    "harmonize_barcodes",
    "harmonize_ids",
    "harmonize_junction_ids",
    "highly_variable_isoforms",
    "isoform_state",
    "knn_impute_psi",
    "log1p",
    "mirror_obsm",
    "normalize_clr",
    "normalize_proportion",
    "normalize_total",
    "qualify_modality_ids",
    "refit_quantification",
    "sync",
    "utr3_length_matrix",
    "utr3_lengths",
]
