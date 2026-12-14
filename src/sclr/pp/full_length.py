"""Per-(cell, transcript) full-length read fraction."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import dense_matrix, resolve_counts_matrix


def full_length_ratio(
    ldata: LongData,
    *,
    total_layer: str | None = "counts",
    full_length_layer: str = "full_length_counts",
    key_added: str = "full_length_ratio",
    copy: bool = False,
) -> LongData | None:
    """Write ``full_length_layer / total_layer`` to ``mod["transcript"].layers[key_added]``.

    "Full-length" is whatever the upstream pipeline counted into
    ``full_length_layer`` (FLAMES ``--add_full_length``, sicelore's
    TSO + polyA requirement); entries with no reads are NaN.

    Parameters
    ----------
    ldata
        Container whose transcript modality holds both layers.
    total_layer, full_length_layer
        Total (``None`` reads ``.X``) and full-length count layers.
    key_added
        Destination layer on ``mod["transcript"]``.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    tx_check = ldata.require("transcript")
    if total_layer is None and "log1p" in tx_check.uns:
        msg = "mod['transcript'].X is log-transformed (uns['log1p']); pass total_layer= pointing at raw counts"
        raise ValueError(msg)
    total = resolve_counts_matrix(tx_check, total_layer, require_nonnegative_int=False, sparse=True)
    full = resolve_counts_matrix(tx_check, full_length_layer, require_nonnegative_int=False, sparse=True)

    if sp.issparse(total) and sp.issparse(full):
        t_csr = total.tocsr(copy=False)
        if not t_csr.has_canonical_format:
            t_csr = t_csr.copy()
            t_csr.sum_duplicates()
        f_csr = full.tocsr(copy=False)
        if not f_csr.has_canonical_format:
            f_csr = f_csr.copy()
            f_csr.sum_duplicates()
        diff = (f_csr - t_csr).tocsr()
        diff.eliminate_zeros()
        if diff.nnz and float(diff.data.max()) > 0.0:
            msg = f"{full_length_layer!r} exceeds {total_layer!r} somewhere; the two layers may be swapped"
            raise ValueError(msg)
        ratio = np.full(t_csr.shape, np.nan, dtype=np.float32)
        if t_csr.nnz:
            pos = t_csr.data > 0.0
            if pos.any():
                t_rows = np.repeat(np.arange(t_csr.shape[0], dtype=np.int64), np.diff(t_csr.indptr))
                p_rows = t_rows[pos]
                p_cols = t_csr.indices[pos]
                p_tot = t_csr.data[pos].astype(np.float64, copy=False)
                ratio[p_rows, p_cols] = 0.0
                if f_csr.nnz:
                    f_pos = f_csr.data > 0.0
                    if f_pos.any():
                        f_rows = np.repeat(np.arange(f_csr.shape[0], dtype=np.int64), np.diff(f_csr.indptr))[f_pos]
                        ratio[f_rows, f_csr.indices[f_pos]] = f_csr.data[f_pos]
                ratio[p_rows, p_cols] = (ratio[p_rows, p_cols].astype(np.float64) / p_tot).astype(np.float32)
    else:
        total_d = dense_matrix(total, copy=False)
        full_d = dense_matrix(full, copy=False)
        if (full_d > total_d).any():
            msg = f"{full_length_layer!r} exceeds {total_layer!r} somewhere; the two layers may be swapped"
            raise ValueError(msg)
        ratio = np.full(total_d.shape, np.nan, dtype=np.float32)
        pos = total_d > 0.0
        if pos.any():
            ratio[pos] = (full_d[pos] / total_d[pos]).astype(np.float32)

    if copy:
        ldata = ldata.copy()
    ldata.mod["transcript"].layers[key_added] = ratio
    return ldata if copy else None
