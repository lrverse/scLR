"""Per-cell QC metrics."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import gene_modality, require_layer


def _axis_sum(X, axis: int) -> np.ndarray:
    """Row or column sum in float64, supporting sparse, dense, and backed matrices."""
    if hasattr(X, "to_memory"):
        n_rows, n_cols = X.shape
        out = np.zeros(n_rows if axis == 1 else n_cols, dtype=np.float64)
        for r0 in range(0, n_rows, 4096):
            r1 = min(r0 + 4096, n_rows)
            chunk = X[r0:r1]
            s = np.asarray(chunk.sum(axis=axis, dtype=np.float64), dtype=np.float64).ravel()
            if axis == 1:
                out[r0:r1] = s
            else:
                out += s
        return out
    return np.asarray(X.sum(axis=axis, dtype=np.float64), dtype=np.float64).ravel()


def _axis_nnz(X, axis: int) -> np.ndarray:
    """Count strictly positive entries (> 0) per row or column, matching scanpy QC."""
    if hasattr(X, "to_memory"):
        n_rows, n_cols = X.shape
        out = np.zeros(n_rows if axis == 1 else n_cols, dtype=np.int64)
        for r0 in range(0, n_rows, 4096):
            r1 = min(r0 + 4096, n_rows)
            chunk = X[r0:r1]
            c = np.asarray((chunk > 0).sum(axis=axis), dtype=np.int64).ravel()
            if axis == 1:
                out[r0:r1] = c
            else:
                out += c
        return out
    if sp.issparse(X):
        return np.asarray((X > 0).sum(axis=axis), dtype=np.int64).ravel()
    return np.asarray((np.asarray(X) > 0).sum(axis=axis), dtype=np.int64).ravel()


def _row_mito_sum(X, mito_mask: np.ndarray) -> np.ndarray:
    """Per-cell sum over ``mito_mask`` columns without loading a full backed matrix."""
    if hasattr(X, "to_memory"):
        n_rows = X.shape[0]
        out = np.zeros(n_rows, dtype=np.float64)
        for r0 in range(0, n_rows, 4096):
            r1 = min(r0 + 4096, n_rows)
            out[r0:r1] = np.asarray(X[r0:r1][:, mito_mask].sum(axis=1, dtype=np.float64), dtype=np.float64).ravel()
        return out
    return _axis_sum(X[:, mito_mask], 1)


def _row_nanmean(mat) -> np.ndarray:
    """Per-cell nanmean without materialising a full-size float64 dense copy."""
    n_rows, n_cols = mat.shape
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out
    if sp.issparse(mat):
        csr = mat.tocsr(copy=False)
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        data = csr.data
        nan_mask = np.isnan(data)
        if nan_mask.any():
            rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(csr.indptr))
            n_nan = np.bincount(rows[nan_mask], minlength=n_rows)
            fin = ~nan_mask
            row_sum = np.bincount(rows[fin], weights=data[fin].astype(np.float64, copy=False), minlength=n_rows)
            denom = n_cols - n_nan
        else:
            row_sum = np.asarray(csr.sum(axis=1, dtype=np.float64), dtype=np.float64).ravel()
            denom = np.full(n_rows, n_cols, dtype=np.int64)
        np.divide(row_sum, denom, out=out, where=denom > 0)
        return out
    # Dense or backed: stream row chunks to keep temporary float64 memory bounded.
    chunk = 256
    for r0 in range(0, n_rows, chunk):
        r1 = min(r0 + chunk, n_rows)
        sub = mat[r0:r1]
        if sp.issparse(sub):
            out[r0:r1] = _row_nanmean(sub)
        else:
            arr = np.asarray(sub, dtype=np.float64)
            valid = ~np.isnan(arr)
            denom = valid.sum(axis=1)
            row_sum = np.where(valid, arr, 0.0).sum(axis=1)
            np.divide(row_sum, denom, out=out[r0:r1], where=denom > 0)
    return out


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
    prefixes = (mito_prefix,) if isinstance(mito_prefix, str) else tuple(mito_prefix)
    if not prefixes or any(not isinstance(p, str) or not p for p in prefixes):
        msg = f"mito_prefix must be a non-empty string or tuple of non-empty strings, got {mito_prefix!r}"
        raise ValueError(msg)

    gene_check = gene_modality(ldata)
    require_layer(gene_check, None, modality="gene")
    for mod_name in ("transcript", "junction"):
        if mod_name in ldata.mod:
            ad_m = ldata.mod[mod_name]
            if not ad_m.obs_names.equals(gene_check.obs_names):
                msg = f"modality {mod_name!r} is not cell-aligned with 'gene'; run ldata.align_to('gene') first"
                raise ValueError(msg)
            require_layer(ad_m, None, modality=mod_name)

    names = gene_check.var["gene_name"] if "gene_name" in gene_check.var.columns else gene_check.var_names.to_series()
    mito = np.zeros(gene_check.n_vars, dtype=bool)
    valid_names = ~names.isna().to_numpy()
    if valid_names.any():
        vpos = np.flatnonzero(valid_names)
        mito[vpos] = names.iloc[vpos].astype(str).str.startswith(prefixes).to_numpy(dtype=bool)

    if not mito.any() and strict_mito:
        msg = (
            f"no genes match mito_prefix={mito_prefix!r} in gene.var['gene_name'] / var_names; "
            "pass strict_mito=False to skip pct_mito"
        )
        raise ValueError(msg)

    if copy:
        ldata = ldata.copy()
    gene = gene_modality(ldata)
    obs = gene.obs
    obs["n_genes"] = _axis_nnz(gene.X, 1).astype(np.int64)
    obs["total_counts_gene"] = _axis_sum(gene.X, 1).astype(np.float64)

    if not mito.any():
        warnings.warn(
            f"no genes match mito_prefix={mito_prefix!r} in gene.var['gene_name'] / var_names; "
            "pct_mito not computed",
            UserWarning, stacklevel=2,
        )
        if "pct_mito" in obs.columns:
            obs.drop(columns=["pct_mito"], inplace=True)
    else:
        total = obs["total_counts_gene"].to_numpy()
        pct = np.full(total.shape, np.nan, dtype=np.float64)
        np.divide(100.0 * _row_mito_sum(gene.X, mito), total, out=pct, where=total > 0)
        obs["pct_mito"] = pct

    if "transcript" in ldata.mod:
        tx = ldata.mod["transcript"]
        obs["n_transcripts"] = _axis_nnz(tx.X, 1).astype(np.int64)
        obs["total_counts_transcript"] = _axis_sum(tx.X, 1).astype(np.float64)
        if full_length_layer and full_length_layer in tx.layers:
            obs["full_length_ratio"] = _row_nanmean(tx.layers[full_length_layer])

    if "junction" in ldata.mod:
        jc = ldata.mod["junction"]
        obs["n_junctions"] = _axis_nnz(jc.X, 1).astype(np.int64)
        obs["total_counts_junction"] = _axis_sum(jc.X, 1).astype(np.float64)

    return ldata if copy else None
