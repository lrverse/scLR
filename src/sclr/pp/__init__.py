"""Preprocessing utilities for :class:`~sclr.LongData`.

Every public name is listed below. The surface mirrors scanpy's ``pp``
convention: a function mutates its input in place and returns ``None``,
and ``copy=True`` returns a fresh :class:`~lrdata.LongData` instead.
Five exports deliberately break that pattern and take **no** ``copy=``:
:func:`attach_tcc`, :func:`sync` and :func:`mirror_obsm` are setters
that always return ``None``; :func:`attach_junction_confidence` returns
the number of junctions it matched; :func:`coverage_profile` is a
read-only BAM query that returns a :class:`pandas.DataFrame`.

Six exports also accept a bare :class:`~anndata.AnnData` in place of a
``LongData`` — :func:`backup_counts`, :func:`highly_variable_isoforms`,
:func:`log1p`, :func:`normalize_clr`, :func:`normalize_proportion`,
:func:`normalize_total` — in which case the ``modality=`` argument is
ignored and the object itself is transformed.

QC & filtering:

- :func:`compute_qc` — per-cell QC columns onto ``mod["gene"].obs``
  (counts, detected features, ``pct_mito``, full-length ratio)
- :func:`filter_cells` — drop cells failing **any** active threshold;
  the mask propagates to every modality, keeping the shared-cell
  invariant
- :func:`filter_genes` / :func:`filter_transcripts` /
  :func:`filter_junctions` — var-axis only, one modality each. None of
  them touches :attr:`~lrdata.LongData.catalog`, and none re-derives
  another modality: re-run :func:`compute_qc` /
  :func:`aggregate_tx_to_gene` afterwards if you depend on those

Normalization (scanpy/muon-compatible):

- :func:`normalize_total` — library-size rescale per cell
- :func:`log1p` — :math:`\\log(1+x)`; sets ``uns['log1p']`` as a
  double-log guard
- :func:`normalize_clr` — Aitchison centered log-ratio
- :func:`normalize_proportion` — within-gene isoform composition into a
  ``"proportion"`` layer; the standard input to the usage tools
- :func:`backup_counts` — copy ``.X`` into ``layers["counts"]`` before
  any of the above overwrite it

PSI & isoform state:

- :func:`compute_psi` — build ``mod["event"]`` with per-cell ψ for the
  seven SUPPA2 event types (NaN under the coverage floor)
- :func:`knn_impute_psi` — SCASL-style iterative kNN imputation of the
  NaNs left by :func:`compute_psi`
- :func:`isoform_state` — dominant transcript per gene, pooled over
  cells; dense per-cell layers are opt-in
- :func:`highly_variable_isoforms` — HVI selection on the composition
  layer

3' end, UTR & coverage:

- :func:`utr3_lengths` — per-transcript 3'UTR length **proxy** into
  ``mod["transcript"].var``; **larger = more distal polyA = longer
  3'UTR**, the convention :func:`sclr.tl.differential_utr3_length`
  depends on
- :func:`utr3_length_matrix` — count-weighted mean of that proxy per
  (cell, gene) into ``mod["gene"].layers``
- :func:`full_length_ratio` — per-(cell, transcript) full-length read
  fraction
- :func:`coverage_profile` — binned 5'→3' gene-body coverage from the
  BAMs (needs the ``[bam]`` extra)

Cross-sample / cross-modality harmonization — run these *before*
:func:`sclr.concat`, which requires matching id conventions:

- :func:`harmonize_ids` — rewrite feature ids everywhere, catalog
  included (default transform strips Ensembl version suffixes)
- :func:`harmonize_barcodes` — literal suffix strip / add on
  ``obs_names``
- :func:`harmonize_junction_ids` — rename exon-boundary-keyed junction
  ids to the catalog's intron-span ids
- :func:`qualify_modality_ids` — prefix one modality's ``var_names`` so
  two modalities sharing a namespace (``gene`` / ``gene_sr``) stay
  globally unique
- :func:`sync` — force every modality back onto ``mod["gene"]``'s cell
  order after a low-level ``.mod`` edit broke the invariant
- :func:`mirror_obsm` — replicate ``mod["gene"].obsm[key]`` (e.g.
  ``"spatial"``) onto the other modalities

Attaching external quantifications:

- :func:`refit_quantification` — merge an oarfish / lr-kallisto
  quant-only refit into ``mod["transcript"]``, aligning both axes by
  name
- :func:`attach_tcc` — Isosceles transcript-compatibility-class matrix
  as a transcript layer
- :func:`attach_junction_confidence` — NanoSplicer-style per-junction
  confidence, joined by junction id
- :func:`aggregate_tx_to_gene` — recompute gene counts by summing
  transcripts per gene (the refresh :func:`filter_transcripts` does not
  do for you)
"""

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
from sclr._resolvers import mirror_obsm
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

