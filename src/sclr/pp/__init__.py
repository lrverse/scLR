"""Preprocessing utilities for :class:`~sclr.LongData`.

Public surface mirrors scanpy's ``pp`` convention: functions mutate
``ldata`` in place by default and return ``None``; pass ``copy=True`` to
get a new instance instead.
"""

from sclr.pp.aggregate import aggregate_tx_to_gene
from sclr.pp.derive_junctions import derive_junctions_from_transcripts
from sclr.pp.filter import filter_cells, filter_junctions, filter_transcripts
from sclr.pp.harmonize import harmonize_barcodes
from sclr.pp.hvi import highly_variable_isoforms
from sclr.pp.normalize import (
    log1p,
    normalize_clr,
    normalize_proportion,
    normalize_total,
)
from sclr.pp.psi import compute_psi
from sclr.pp.qc import compute_qc
from sclr.pp.sync import sync

__all__ = [
    "aggregate_tx_to_gene",
    "compute_psi",
    "compute_qc",
    "derive_junctions_from_transcripts",
    "filter_cells",
    "filter_junctions",
    "filter_transcripts",
    "harmonize_barcodes",
    "highly_variable_isoforms",
    "log1p",
    "normalize_clr",
    "normalize_proportion",
    "normalize_total",
    "sync",
]

