"""Per-cell QC metrics for :class:`~sclr.LongData`.

:func:`compute_qc` writes to ``ldata.gene.obs`` (the single source of truth
for cell-level metadata in scLR; downstream tools that look at other
modalities can either read from ``ldata.gene.obs`` directly or call
``pp.sync`` to propagate selected columns).

What is computed
----------------
- ``n_genes``                  — number of genes with ``count > 0`` per cell
- ``total_counts_gene``        — Σ gene counts per cell
- ``pct_mito``                 — % of gene counts in mitochondrial genes
  (gene name matched against ``mito_prefix``)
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
"""

from __future__ import annotations

import warnings
from typing import Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pp._utils import n_nonzero_per_row, sum_per_row


def compute_qc(
    ldata: LongData,
    *,
    mito_prefix: Union[str, tuple[str, ...]] = ("MT-", "mt-"),
    full_length_layer: Union[str, None] = "full_length_ratio",
    strict_mito: bool = True,
    copy: bool = False,
) -> Union[LongData, None]:
    """Populate per-cell QC columns on ``ldata.gene.obs``.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. The ``"gene"`` modality must exist (it
        always does for a valid ``LongData``).
    mito_prefix
        Single prefix or tuple of prefixes. A gene is considered
        mitochondrial if its name starts with any of these. The function
        looks at ``gene.var["gene_name"]`` first; if that column is absent,
        falls back to ``gene.var_names``.
    full_length_layer
        Name of the per-cell × per-transcript layer that holds full-length
        ratios on the transcript modality. If the layer is absent (or this
        argument is ``None``), the ``full_length_ratio`` column is not
        added. Default ``"full_length_ratio"``.
    strict_mito
        If ``True`` (default), raise :class:`~sclr._exceptions.ValidationError`
        when no gene matches ``mito_prefix``. If ``False``, emit a
        :class:`UserWarning` and leave ``pct_mito`` unset.
    copy
        ``False`` (default) mutates ``ldata`` in place and returns
        ``None``; ``True`` works on a deepcopy and returns the new
        :class:`LongData`.

    Raises
    ------
    ValidationError
        ``strict_mito=True`` and no genes match ``mito_prefix``.
    """
    if copy:
        ldata = ldata.copy()

    gene = ldata.gene
    gene.obs["n_genes"] = n_nonzero_per_row(gene.X).astype(np.int64)
    gene.obs["total_counts_gene"] = sum_per_row(gene.X).astype(np.float64)

    mito_mask = _identify_mito_genes(gene, mito_prefix)
    if int(mito_mask.sum()) == 0:
        msg = (
            f"compute_qc: no genes match mito_prefix={mito_prefix!r}. "
            f"Searched gene.var['gene_name'] (if present) then gene.var_names."
        )
        if strict_mito:
            raise ValidationError(
                msg + " Pass `strict_mito=False` to skip pct_mito instead "
                "of erroring."
            )
        warnings.warn(msg + " pct_mito not computed.", UserWarning, stacklevel=2)
    else:
        mito_counts = sum_per_row(gene.X[:, mito_mask.to_numpy()])
        total = gene.obs["total_counts_gene"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            pct = 100.0 * mito_counts / np.where(total > 0, total, 1.0)
        pct[total == 0] = 0.0
        gene.obs["pct_mito"] = pct.astype(np.float64)

    if ldata.has_transcripts:
        tx = ldata.tx
        gene.obs["n_transcripts"] = n_nonzero_per_row(tx.X).astype(np.int64)
        gene.obs["total_counts_transcript"] = sum_per_row(tx.X).astype(np.float64)
        if full_length_layer and full_length_layer in tx.layers:
            layer = tx.layers[full_length_layer]
            if sp.issparse(layer):
                layer_arr = np.asarray(layer.todense())
            else:
                layer_arr = np.asarray(layer)
            with warnings.catch_warnings():
                # all-NaN rows would emit "Mean of empty slice"; we accept NaN
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                gene.obs["full_length_ratio"] = np.nanmean(layer_arr, axis=1)

    if ldata.has_junctions:
        jc = ldata.jc
        gene.obs["n_junctions"] = n_nonzero_per_row(jc.X).astype(np.int64)
        gene.obs["total_counts_junction"] = sum_per_row(jc.X).astype(np.float64)

    return ldata if copy else None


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
