"""Per-cell QC metrics."""

from __future__ import annotations

import warnings

import numpy as np
from lrdata import LongData

from sclr._resolvers import dense_matrix, gene_modality


def _axis_sum(X, axis: int) -> np.ndarray:
    return np.asarray(X.sum(axis=axis)).ravel()


def _axis_nnz(X, axis: int) -> np.ndarray:
    return np.asarray((X != 0).sum(axis=axis)).ravel()


def compute_qc(
    ldata: LongData,
    *,
    mito_prefix: str | tuple[str, ...] = ("MT-", "mt-"),
    full_length_layer: str | None = "full_length_ratio",
    strict_mito: bool = True,
    copy: bool = False,
) -> LongData | None:
    """Write per-cell QC columns onto ``mod["gene"].obs``.

    The columns summarise the matrices as they are now; re-run after
    filtering features or normalizing ``.X``.

    Parameters
    ----------
    ldata
        Target container.
    mito_prefix
        Prefix(es) matched case-sensitively against ``gene.var["gene_name"]``
        (``var_names`` when that column is absent).
    full_length_layer
        Transcript layer whose per-cell mean becomes ``full_length_ratio``;
        skipped when absent or ``None``.
    strict_mito
        Raise when no gene matches ``mito_prefix``; otherwise warn and leave
        ``pct_mito`` unset.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy). Writes ``n_genes``, ``total_counts_gene``,
    ``pct_mito`` (NaN for a cell with no counts) and, per present
    modality, ``n_transcripts`` / ``total_counts_transcript`` /
    ``full_length_ratio`` and ``n_junctions`` / ``total_counts_junction``.
    """
    if copy:
        ldata = ldata.copy()
    gene = gene_modality(ldata)
    obs = gene.obs
    obs["n_genes"] = _axis_nnz(gene.X, 1).astype(np.int64)
    obs["total_counts_gene"] = _axis_sum(gene.X, 1).astype(np.float64)

    names = gene.var["gene_name"] if "gene_name" in gene.var.columns else gene.var_names.to_series()
    prefixes = (mito_prefix,) if isinstance(mito_prefix, str) else tuple(mito_prefix)
    mito = names.astype(str).str.startswith(prefixes).to_numpy(dtype=bool)
    if not mito.any():
        msg = f"no genes match mito_prefix={mito_prefix!r} in gene.var['gene_name'] / var_names"
        if strict_mito:
            raise ValueError(msg + "; pass strict_mito=False to skip pct_mito")
        warnings.warn(msg + "; pct_mito not computed", UserWarning, stacklevel=2)
    else:
        total = obs["total_counts_gene"].to_numpy()
        pct = np.full(total.shape, np.nan)
        np.divide(100.0 * _axis_sum(gene.X[:, mito], 1), total, out=pct, where=total > 0)
        obs["pct_mito"] = pct

    if "transcript" in ldata.mod:
        tx = ldata.mod["transcript"]
        obs["n_transcripts"] = _axis_nnz(tx.X, 1).astype(np.int64)
        obs["total_counts_transcript"] = _axis_sum(tx.X, 1).astype(np.float64)
        if full_length_layer and full_length_layer in tx.layers:
            fl = dense_matrix(tx.layers[full_length_layer])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                obs["full_length_ratio"] = np.nanmean(fl, axis=1)

    if "junction" in ldata.mod:
        jc = ldata.mod["junction"]
        obs["n_junctions"] = _axis_nnz(jc.X, 1).astype(np.int64)
        obs["total_counts_junction"] = _axis_sum(jc.X, 1).astype(np.float64)

    return ldata if copy else None
