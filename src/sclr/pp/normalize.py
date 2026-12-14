"""Library-size, log and compositional normalization."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import dense_matrix, require_layer, resolve_tx_gene_mapping
from sclr._stats._usage import proportion_within_gene


def _is_finite_real(val) -> bool:
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool) and bool(np.isfinite(val))


def _load_matrix(ad, layer: str | None, modality: str):
    x = require_layer(ad, layer, modality=modality)
    return x.to_memory() if hasattr(x, "to_memory") else x


def normalize_total(
    ldata: LongData,
    *,
    modality: str = "gene",
    target_sum: float | None = 1e4,
    layer: str | None = None,
    key_added: str | None = None,
    copy: bool = False,
) -> LongData | None:
    """Rescale each cell of ``mod[modality]`` to ``target_sum`` total counts.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to normalize.
    target_sum
        Per-cell total after normalization; ``None`` uses the median of the
        non-zero cell totals.
    layer
        Read from and write to ``layers[layer]`` instead of ``.X``.
    key_added
        ``obs`` column receiving each cell's size factor (``total / target_sum``).
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); the matrix is rewritten in place.
    """
    if target_sum is not None and (not _is_finite_real(target_sum) or float(target_sum) <= 0.0):
        msg = f"target_sum must be a finite number > 0 or None, got {target_sum!r}"
        raise ValueError(msg)
    ad_check = ldata.require(modality)
    if layer is None and "log1p" in ad_check.uns:
        msg = f"mod[{modality!r}].X is log-transformed (uns['log1p']); pass layer= pointing at raw counts"
        raise ValueError(msg)
    require_layer(ad_check, layer, modality=modality)

    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[modality]
    x = _load_matrix(ad, layer, modality)
    vals = x.data if sp.issparse(x) else np.asarray(x)
    if vals.size and not (np.isfinite(vals).all() and (vals >= 0).all()):
        msg = "normalize_total requires finite non-negative counts"
        raise ValueError(msg)

    out_dtype = np.float64 if x.dtype == np.float64 else np.float32
    if ad.n_obs == 0 or ad.n_vars == 0:
        out = sp.csr_matrix(x.shape, dtype=out_dtype) if sp.issparse(x) else np.zeros(x.shape, dtype=out_dtype)
        if layer is None:
            ad.X = out
        else:
            ad.layers[layer] = out
        if key_added is not None:
            ad.obs[key_added] = np.zeros(ad.n_obs, dtype=out_dtype)
        return ldata if copy else None

    totals = np.asarray(x.sum(axis=1, dtype=np.float64), dtype=np.float64).ravel()
    if target_sum is not None:
        ts = float(target_sum)
    else:
        nz = totals[totals > 0.0]
        ts = float(np.median(nz)) if nz.size else 1.0

    scale = np.zeros_like(totals, dtype=np.float64)
    nz_mask = totals > 0.0
    scale[nz_mask] = ts / totals[nz_mask]

    if sp.issparse(x):
        out = x.tocsr(copy=True).astype(out_dtype, copy=False)
        out.data *= np.repeat(scale.astype(out_dtype), np.diff(out.indptr))
    else:
        out = np.asarray(x, dtype=out_dtype).copy()
        out *= scale.astype(out_dtype)[:, None]

    if layer is None:
        ad.X = out
    else:
        ad.layers[layer] = out
    if key_added is not None:
        ad.obs[key_added] = (totals / ts).astype(out_dtype)
    return ldata if copy else None


def log1p(
    ldata: LongData,
    *,
    modality: str = "gene",
    layer: str | None = None,
    base: float | None = None,
    copy: bool = False,
) -> LongData | None:
    """Element-wise ``log(1 + x)`` on ``mod[modality]``.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to transform.
    layer
        Transform ``layers[layer]`` instead of ``.X``.
    base
        Logarithm base; ``None`` is the natural log.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy). Transforming ``.X`` also sets
    ``uns["log1p"] = {"base": base}``, the marker :func:`normalize_proportion`
    checks; a second ``.X`` transform warns.
    """
    if base is not None and (not _is_finite_real(base) or float(base) <= 0.0 or float(base) == 1.0):
        msg = f"base must be a finite number > 0 and != 1, got {base!r}"
        raise ValueError(msg)
    ad_check = ldata.require(modality)
    require_layer(ad_check, layer, modality=modality)

    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[modality]
    x = _load_matrix(ad, layer, modality)
    vals = x.data if sp.issparse(x) else np.asarray(x)
    if vals.size and not (np.isfinite(vals).all() and (vals > -1.0).all()):
        msg = "log1p requires finite values strictly greater than -1"
        raise ValueError(msg)

    out_dtype = np.result_type(x.dtype, np.float32)
    if sp.issparse(x):
        base_mat = x if (sp.isspmatrix_csr(x) or sp.isspmatrix_csc(x)) else x.tocsr()
        out = base_mat.astype(out_dtype, copy=True)
        np.log1p(out.data, out=out.data)
        if base is not None:
            out.data /= out_dtype.type(np.log(float(base)))
    else:
        out = np.asarray(x, dtype=out_dtype).copy()
        np.log1p(out, out=out)
        if base is not None:
            out /= out_dtype.type(np.log(float(base)))

    if layer is not None:
        ad.layers[layer] = out
        return ldata if copy else None
    if "log1p" in ad.uns:
        warnings.warn(f"mod[{modality!r}].X is already log-transformed", UserWarning, stacklevel=2)
    ad.X = out
    ad.uns["log1p"] = {"base": base}
    return ldata if copy else None


def normalize_clr(
    ldata: LongData,
    *,
    modality: str,
    layer: str | None = None,
    pseudocount: float = 0.5,
    copy: bool = False,
) -> LongData | None:
    """Centered log-ratio transform of each cell: ``log((x + p) / geometric_mean(x + p))``.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to transform.
    layer
        Transform ``layers[layer]`` instead of ``.X``.
    pseudocount
        Added before the log; every ``x + pseudocount`` must be positive.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); the matrix is replaced by a dense float32 array.
    """
    if not _is_finite_real(pseudocount):
        msg = f"pseudocount must be a finite number, got {pseudocount!r}"
        raise ValueError(msg)
    p = float(pseudocount)
    ad_check = ldata.require(modality)
    require_layer(ad_check, layer, modality=modality)

    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[modality]
    x = _load_matrix(ad, layer, modality)
    n_obs, n_vars = ad.shape
    if n_obs == 0 or n_vars == 0:
        out = np.empty((n_obs, n_vars), dtype=np.float32)
        if layer is None:
            ad.X = out
        else:
            ad.layers[layer] = out
        return ldata if copy else None

    if sp.issparse(x):
        csr = x.tocsr(copy=False)
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        if csr.data.size and not (np.isfinite(csr.data).all() and (csr.data + p > 0.0).all()):
            msg = "non-positive, NaN, or infinite values after adding pseudocount; raise `pseudocount`"
            raise ValueError(msg)
        if csr.nnz < n_obs * n_vars and p <= 0.0:
            msg = "non-positive or NaN values after adding pseudocount; raise `pseudocount`"
            raise ValueError(msg)
        if p > 0.0:
            # Shifted-CLR identity: log(x + p) - mean(log(x + p)) == log1p(x / p) - mean(log1p(x / p)).
            vals = np.log1p(csr.data.astype(np.float64) / p)
            row_means = (
                np.asarray(
                    sp.csr_matrix((vals, csr.indices, csr.indptr), shape=csr.shape).sum(axis=1, dtype=np.float64),
                    dtype=np.float64,
                ).ravel()
                / n_vars
            )
            out = np.empty((n_obs, n_vars), dtype=np.float32)
            chunk = 1024
            indptr = csr.indptr
            indices = csr.indices
            for r0 in range(0, n_obs, chunk):
                r1 = min(r0 + chunk, n_obs)
                block = np.broadcast_to(-row_means[r0:r1, None], (r1 - r0, n_vars)).copy()
                p0, p1 = int(indptr[r0]), int(indptr[r1])
                if p0 < p1:
                    local_rows = np.repeat(np.arange(r1 - r0, dtype=np.int64), np.diff(indptr[r0 : r1 + 1]))
                    block[local_rows, indices[p0:p1]] += vals[p0:p1]
                out[r0:r1] = block.astype(np.float32)
        else:
            arr = csr.toarray().astype(np.float64) + p
            np.log(arr, out=arr)
            arr -= arr.mean(axis=1, keepdims=True)
            out = arr.astype(np.float32)
    else:
        arr = dense_matrix(x, copy=True) + p
        if not (np.isfinite(arr).all() and (arr > 0.0).all()):
            msg = "non-positive, NaN, or infinite values after adding pseudocount; raise `pseudocount`"
            raise ValueError(msg)
        np.log(arr, out=arr)
        arr -= arr.mean(axis=1, keepdims=True)
        out = arr.astype(np.float32)

    if layer is None:
        ad.X = out
    else:
        ad.layers[layer] = out
    return ldata if copy else None


def normalize_proportion(
    ldata: LongData,
    *,
    modality: str = "transcript",
    from_layer: str | None = None,
    to_layer: str = "proportion",
    pseudocount: float = 0.0,
    copy: bool = False,
) -> LongData | None:
    """Within-gene composition: each feature's share of its gene's counts per cell.

    ``proportion[c, t] = (counts[c, t] + p) / (sum over the gene's features
    of counts[c, ·] + p * n_features)``. A (cell, gene) block with no counts
    is written as 0.0, not NaN, so with ``pseudocount=0`` the input's
    sparsity pattern is preserved; :func:`sclr._stats._usage.nan_undetected_composition`
    decodes those blocks back to NaN.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to normalize; genes come from its ``var["gene_id"]`` (the
        catalog is the fallback for ``"transcript"``).
    from_layer
        Source counts; ``None`` reads ``.X``.
    to_layer
        Destination layer; ``.X`` keeps the counts.
    pseudocount
        Additive smoothing on numerator and denominator (``>= 0``).
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); writes ``layers[to_layer]`` (float32, sparse when
    the input is sparse and ``pseudocount == 0``).
    """
    if not _is_finite_real(pseudocount) or float(pseudocount) < 0.0:
        msg = f"pseudocount must be a finite number >= 0, got {pseudocount!r}"
        raise ValueError(msg)
    ad_check = ldata.require(modality)
    if from_layer is None and "log1p" in ad_check.uns:
        msg = f"mod[{modality!r}].X is log-transformed (uns['log1p']); pass from_layer= pointing at counts"
        raise ValueError(msg)
    require_layer(ad_check, from_layer, modality=modality)
    if "gene_id" in ad_check.var.columns:
        gene_ids = ad_check.var["gene_id"]
    elif modality == "transcript":
        gene_ids = resolve_tx_gene_mapping(ldata, allow_missing=True)
    else:
        msg = f"mod[{modality!r}] has no var['gene_id']"
        raise ValueError(msg)

    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[modality]
    x = _load_matrix(ad, from_layer, modality)
    values = x.data if sp.issparse(x) else np.asarray(x)
    if values.size and not (np.isfinite(values).all() and (values >= 0).all()):
        msg = "proportions need finite non-negative counts; the source holds negative, NaN, or infinite values"
        raise ValueError(msg)

    ad.layers[to_layer] = proportion_within_gene(x, gene_ids, pseudocount=float(pseudocount))
    return ldata if copy else None
