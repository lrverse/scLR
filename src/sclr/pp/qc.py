"""Per-cell QC metrics for :class:`~sclr.LongData`.

:func:`compute_qc` writes to ``ldata.mod["gene"].obs`` (the single source of truth
for cell-level metadata in scLR; downstream tools that look at other
modalities can either read from ``ldata.mod["gene"].obs`` directly or call
``pp.sync`` to propagate selected columns).

What is computed
----------------
- ``n_genes``                  — number of genes with ``count > 0`` per cell
- ``total_counts_gene``        — Σ gene counts per cell
- ``pct_mito``                 — % of gene counts in mitochondrial genes
  (gene name matched against ``mito_prefix``); ``NaN``, never 0, for a
  cell with zero total counts — the fraction is undefined there, and
  :func:`sclr.pp.filter_cells` fails NaN cells against ``max_pct_mito``
- ``n_transcripts`` / ``total_counts_transcript``
                               — if the transcript modality is present
- ``n_junctions``  / ``total_counts_junction``
                               — if the junction modality is present
- ``full_length_ratio``        — per-cell mean of
  ``mod["transcript"].layers[full_length_layer]`` if that layer exists

What is *not* computed
----------------------
``polya_ratio`` and ``mean_read_length`` are upstream-provided pass-through
columns: if the reader populated them on ``gene.obs`` they survive
untouched, otherwise they stay absent. We do not synthesize them from
counts because they require BAM-level information the matrix does not
carry.

Validity of the written columns
-------------------------------
Every column is a per-cell reduction over the *current* feature axis of
the matrix it was computed from, so:

- **Cell filtering keeps them valid.** :func:`sclr.pp.filter_cells` (and
  any ``ldata[mask]`` subset) only drops rows; the surviving values are
  unchanged and still correct.
- **Feature filtering invalidates them.** After
  :func:`sclr.pp.filter_genes` / :func:`sclr.pp.filter_transcripts` /
  :func:`sclr.pp.filter_junctions` the counts no longer sum over the
  features still present — re-run :func:`compute_qc`.
- **Normalization invalidates them.** Run :func:`compute_qc` on raw
  counts, before :func:`sclr.pp.normalize_total` / :func:`sclr.pp.log1p` /
  :func:`sclr.pp.normalize_clr`; re-running it afterwards would report
  normalized "counts".

Both are enforced. Each of those operations calls :func:`invalidate_qc`
for the modality it rewrote, which **drops** the affected columns and
warns — so a stale ``pct_mito`` can no longer reach ``filter_cells``
unnoticed. Only the matrix that actually changed counts: writing to a
``layer=`` leaves ``X``-derived columns alone, and cell filtering
(:func:`sclr.pp.filter_cells`, ``ldata[mask]``) invalidates nothing.
"""

from __future__ import annotations

import warnings
from typing import Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pp._utils import n_nonzero_per_row, sum_per_row

#: Which ``mod['gene'].obs`` column summarises which modality's matrix.
#: :func:`invalidate_qc` consults this when that matrix changes; keep it in
#: step with what :func:`compute_qc` writes.
QC_COLUMNS: dict[str, tuple[str, ...]] = {
    "gene": ("n_genes", "total_counts_gene", "pct_mito"),
    "transcript": (
        "n_transcripts", "total_counts_transcript", "full_length_ratio",
    ),
    "junction": ("n_junctions", "total_counts_junction"),
}


def compute_qc(
    ldata: LongData,
    *,
    mito_prefix: Union[str, tuple[str, ...]] = ("MT-", "mt-"),
    full_length_layer: Union[str, None] = "full_length_ratio",
    strict_mito: bool = True,
    copy: bool = False,
) -> Union[LongData, None]:
    """Populate per-cell QC columns on ``ldata.mod["gene"].obs``.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. The ``"gene"`` modality must exist (it
        always does for a valid ``LongData``).
    mito_prefix
        Single prefix or tuple of prefixes, matched **case-sensitively**
        against the gene *name*. The default ``("MT-", "mt-")`` covers the
        HGNC (human, ``MT-CO1``) and MGI (mouse, ``mt-Co1``) conventions;
        other annotations need their own prefix (Ensembl-symbol zebrafish
        ``mt-``, Flybase ``mt:``, or a bare ``"MT"`` for genomes whose
        mito genes are named without a separator). The function looks at
        ``gene.var["gene_name"]`` first; if that column is absent, falls
        back to ``gene.var_names``.
    full_length_layer
        Name of the per-cell × per-transcript layer that holds full-length
        ratios on the transcript modality. If the layer is absent (or this
        argument is ``None``), the ``full_length_ratio`` column is not
        added. Default ``"full_length_ratio"``.
    strict_mito
        If ``True`` (default), raise :class:`ValueError` when no gene
        matches ``mito_prefix`` — "no mitochondrial gene found" and "0 %
        mitochondrial reads" are different facts and must not collapse
        into the same column. If ``False``, emit a :class:`UserWarning`
        and leave ``pct_mito`` unset (absent, not zero).
    copy
        ``False`` (default) mutates ``ldata`` in place and returns
        ``None``; ``True`` works on a deepcopy and returns the new
        :class:`LongData`.

    Notes
    -----
    The written columns describe the matrices *as they are now*; see the
    module docstring for which downstream operations invalidate them.

    Raises
    ------
    ValueError
        ``strict_mito=True`` and no genes match ``mito_prefix``.
    """
    if copy:
        ldata = ldata.copy()

    gene = gene_modality(ldata)
    gene.obs["n_genes"] = n_nonzero_per_row(gene.X).astype(np.int64)
    gene.obs["total_counts_gene"] = sum_per_row(gene.X).astype(np.float64)

    mito_mask = _identify_mito_genes(gene, mito_prefix)
    if int(mito_mask.sum()) == 0:
        msg = (
            f"compute_qc: no genes match mito_prefix={mito_prefix!r}. "
            f"Searched gene.var['gene_name'] (if present) then gene.var_names."
        )
        if strict_mito:
            raise ValueError(
                msg + " Pass `strict_mito=False` to skip pct_mito instead "
                "of erroring."
            )
        warnings.warn(msg + " pct_mito not computed.", UserWarning, stacklevel=2)
    else:
        mito_counts = sum_per_row(gene.X[:, mito_mask.to_numpy()])
        total = gene.obs["total_counts_gene"].to_numpy()
        # A cell with no counts has no mito fraction: NaN, not 0 — a 0
        # here would sail through filter_cells(max_pct_mito=...).
        pct = np.full(total.shape, np.nan, dtype=np.float64)
        np.divide(100.0 * mito_counts, total, out=pct, where=total > 0)
        gene.obs["pct_mito"] = pct

    if "transcript" in ldata.mod:
        tx = ldata.mod["transcript"]
        gene.obs["n_transcripts"] = n_nonzero_per_row(tx.X).astype(np.int64)
        gene.obs["total_counts_transcript"] = sum_per_row(tx.X).astype(np.float64)
        if full_length_layer and full_length_layer in tx.layers:
            layer = tx.layers[full_length_layer]
            layer_arr = layer.toarray() if sp.issparse(layer) else np.asarray(layer)
            with warnings.catch_warnings():
                # all-NaN rows would emit "Mean of empty slice"; accept NaN
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                gene.obs["full_length_ratio"] = np.nanmean(layer_arr, axis=1)

    if "junction" in ldata.mod:
        jc = ldata.mod["junction"]
        gene.obs["n_junctions"] = n_nonzero_per_row(jc.X).astype(np.int64)
        gene.obs["total_counts_junction"] = sum_per_row(jc.X).astype(np.float64)

    return ldata if copy else None


def invalidate_qc(ldata: LongData, modality: str, *, caller: str) -> None:
    """Drop the QC columns a change to ``mod[modality]``'s matrix invalidated.

    Every column :func:`compute_qc` writes is a per-cell reduction over one
    modality's matrix, so rewriting that matrix — filtering its features,
    rescaling or log-transforming its values — leaves the column describing
    a matrix that no longer exists. The numbers stay plausible, which is
    what makes them dangerous: :func:`filter_cells` would happily threshold
    on a stale ``pct_mito``.

    Dropping is deliberate rather than recomputing. Recomputation is only
    meaningful for a feature filter; after :func:`normalize_total` or
    :func:`log1p` a recomputed ``total_counts_gene`` would report the sum
    of normalized values, which is not a count at all. Removal turns a
    silent wrong number into an obvious absence, and re-running
    :func:`compute_qc` is the one-line remedy where it makes sense.

    A no-op when the columns were never computed, so preprocessing that
    skipped :func:`compute_qc` is unaffected. Invalidation is per modality
    and covers that modality's layers as well as its ``X`` — conservative
    by one case (rescaling ``transcript.X`` also drops
    ``full_length_ratio``, which is derived from a layer), and the cost of
    that is a recompute rather than a wrong answer.
    """
    if "gene" not in ldata.mod:
        return
    obs = ldata.mod["gene"].obs
    stale = [c for c in QC_COLUMNS.get(modality, ()) if c in obs.columns]
    if not stale:
        return
    obs.drop(columns=stale, inplace=True)
    warnings.warn(
        f"{caller}: dropped per-cell QC column(s) {stale} from "
        f"mod['gene'].obs — they summarise mod[{modality!r}] as it was "
        f"before this call. Re-run pp.compute_qc(ldata) if you need them.",
        UserWarning,
        stacklevel=3,
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _identify_mito_genes(
    gene_ad: AnnData, prefix: Union[str, tuple[str, ...]]
) -> pd.Series:
    """Boolean ``Series`` (indexed by ``gene_ad.var_names``) of mito genes.

    Prefers ``gene.var['gene_name']`` over ``var_names`` because Ensembl
    IDs (which most readers produce as ``var_names``) never start with
    ``MT-``.
    """
    if "gene_name" in gene_ad.var.columns:
        names = gene_ad.var["gene_name"].astype(str)
        names.index = gene_ad.var_names
    else:
        names = pd.Series(
            [str(v) for v in gene_ad.var_names], index=gene_ad.var_names
        )
    prefixes = (prefix,) if isinstance(prefix, str) else tuple(prefix)
    return names.str.startswith(prefixes, na=False)
