"""Library-size, log and compositional normalization."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import dense_matrix, require_layer, resolve_tx_gene_mapping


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
    import scanpy as sc

    if copy:
        ldata = ldata.copy()
    ad = ldata.require(modality)
    sc.pp.normalize_total(ad, target_sum=target_sum, layer=layer, key_added=key_added)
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
    import scanpy as sc

    if copy:
        ldata = ldata.copy()
    ad = ldata.require(modality)
    if layer is not None:
        ad.layers[layer] = sc.pp.log1p(require_layer(ad, layer, modality=modality), base=base)
        return ldata if copy else None
    if "log1p" in ad.uns:
        warnings.warn(f"mod[{modality!r}].X is already log-transformed", UserWarning, stacklevel=2)
    ad.X = sc.pp.log1p(ad.X, base=base)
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
    if copy:
        ldata = ldata.copy()
    ad = ldata.require(modality)
    x = require_layer(ad, layer, modality=modality)
    arr = dense_matrix(x) + pseudocount
    if not (arr > 0).all():
        msg = "non-positive or NaN values after adding pseudocount; raise `pseudocount`"
        raise ValueError(msg)
    np.log(arr, out=arr)
    arr -= arr.mean(axis=1, keepdims=True)
    if layer is None:
        ad.X = arr.astype(np.float32)
    else:
        ad.layers[layer] = arr.astype(np.float32)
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
    if copy:
        ldata = ldata.copy()
    ad = ldata.require(modality)
    if pseudocount < 0:
        msg = f"pseudocount must be >= 0, got {pseudocount!r}"
        raise ValueError(msg)
    if from_layer is None and "log1p" in ad.uns:
        msg = f"mod[{modality!r}].X is log-transformed (uns['log1p']); pass from_layer= pointing at counts"
        raise ValueError(msg)
    x = require_layer(ad, from_layer, modality=modality)
    values = x.data if sp.issparse(x) else np.asarray(x)
    if values.size and not (values >= 0).all():
        msg = "proportions need non-negative counts; the source holds negative or NaN values"
        raise ValueError(msg)
    if "gene_id" in ad.var.columns:
        gene_ids = ad.var["gene_id"].astype(str)
    elif modality == "transcript":
        gene_ids = resolve_tx_gene_mapping(ldata)
    else:
        msg = f"mod[{modality!r}] has no var['gene_id']"
        raise ValueError(msg)
    codes, _ = pd.factorize(gene_ids.to_numpy())
    ad.layers[to_layer] = _proportion(x, codes, pseudocount)
    return ldata if copy else None


def _proportion(counts, codes: np.ndarray, pseudocount: float = 0.0):
    """Divide every entry of ``counts`` (cells × features) by its (cell, group) total.

    ``codes`` maps features to groups; the result is 0 where the total is 0.
    """
    is_sparse = sp.issparse(counts)
    n_features = codes.size
    n_groups = int(codes.max()) + 1 if n_features else 0
    incidence = sp.csr_matrix(
        (np.ones(n_features), codes, np.arange(n_features + 1)),
        shape=(n_features, n_groups),
    )
    if is_sparse:
        counts = counts.tocsr()
        totals = np.asarray((counts @ incidence).todense())
    else:
        counts = np.asarray(counts, dtype=np.float64)
        totals = np.ascontiguousarray((incidence.T @ counts.T).T)
    if pseudocount:
        totals += pseudocount * np.bincount(codes, minlength=n_groups)
    if is_sparse and pseudocount == 0:
        rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
        denom = totals[rows, codes[counts.indices]]
        stored = np.zeros(denom.shape)
        np.divide(counts.data, denom, out=stored, where=denom > 0)
        return sp.csr_matrix(
            (stored.astype(np.float32), counts.indices.copy(), counts.indptr.copy()),
            shape=counts.shape,
        )
    numer = (counts.toarray() if is_sparse else counts).astype(np.float64) + pseudocount
    denom = totals[:, codes]
    np.divide(numer, denom, out=numer, where=denom > 0)
    return numer.astype(np.float32)
