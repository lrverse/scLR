"""3' UTR length proxy per transcript and per (cell, gene)."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import gene_modality, resolve_counts_matrix, resolve_tx_gene_mapping


def utr3_lengths(
    ldata: LongData, *, key_added: str = "utr3_length", copy: bool = False,
) -> LongData | None:
    """Per-transcript 3' UTR length proxy from the catalog.

    The proxy is the genomic distance from the gene's 5' bound to the
    transcript's 3' terminus (``tx_end - gene_start`` on ``+``,
    ``gene_end - tx_start`` on ``-``): larger means a more distal polyA
    site. It differs from the true 3' UTR length by a per-gene constant,
    so compare it within a gene only.

    Parameters
    ----------
    ldata
        Container with a catalog and a ``transcript`` modality.
    key_added
        ``mod["transcript"].var`` column to write.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); the column is NaN for transcripts absent from
    the catalog or without a ``+`` / ``-`` strand.
    """
    if ldata.catalog is None:
        msg = "ldata.catalog is required"
        raise ValueError(msg)
    ldata.require("transcript")
    if copy:
        ldata = ldata.copy()
    cat = ldata.catalog
    tx = ldata.mod["transcript"]
    coords = cat.transcripts.reindex(tx.var_names.astype(str))
    anchors = cat.genes[["start", "end"]].reindex(coords["gene_id"].to_numpy())
    strand = coords["strand"].to_numpy()
    lengths = np.where(
        strand == "+",
        coords["end"].to_numpy(np.float64) - anchors["start"].to_numpy(np.float64),
        np.where(
            strand == "-",
            anchors["end"].to_numpy(np.float64) - coords["start"].to_numpy(np.float64),
            np.nan,
        ),
    )
    neg = np.isfinite(lengths) & (lengths < 0.0)
    if neg.any():
        warnings.warn(
            f"{int(neg.sum())} transcript(s) have a negative 3' UTR proxy span against their "
            f"catalog gene anchor (e.g. {list(tx.var_names[neg][:3])!r}); setting to NaN",
            UserWarning, stacklevel=2,
        )
        lengths = np.where(neg, np.nan, lengths)
    tx.var[key_added] = lengths
    return ldata if copy else None


def utr3_length_matrix(
    ldata: LongData,
    *,
    layer: str | None = None,
    utr3_key: str = "utr3_length",
    min_total_count: float = 3.0,
    key_added: str = "utr3_length",
    copy: bool = False,
) -> LongData | None:
    """Count-weighted mean of the transcript proxies per (cell, gene).

    Parameters
    ----------
    ldata
        Container after :func:`utr3_lengths`.
    layer
        Transcript count layer; ``None`` reads ``.X`` (fractional counts accepted).
    utr3_key
        ``mod["transcript"].var`` column holding per-transcript 3' UTR proxies.
    min_total_count
        Entries whose usable-isoform total is below this are NaN.
    key_added
        ``mod["gene"].layers`` key to write.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); writes a dense float64 cells × genes layer, NaN
    where the mean is undefined.
    """
    if (
        isinstance(min_total_count, bool)
        or not isinstance(min_total_count, (int, float, np.integer, np.floating))
        or not np.isfinite(min_total_count)
        or float(min_total_count) < 0.0
    ):
        msg = f"min_total_count must be a finite number >= 0, got {min_total_count!r}"
        raise ValueError(msg)

    tx_check = ldata.require("transcript")
    gene_check = gene_modality(ldata)
    if not tx_check.obs_names.equals(gene_check.obs_names):
        msg = "mod['transcript'] is not cell-aligned with mod['gene']; run ldata.align_to('gene') first"
        raise ValueError(msg)
    if utr3_key not in tx_check.var.columns:
        msg = f"mod['transcript'].var[{utr3_key!r}] missing; run pp.utr3_lengths first"
        raise ValueError(msg)
    if layer is None and "log1p" in tx_check.uns:
        msg = "mod['transcript'].X is log-transformed (uns['log1p']); pass layer= pointing at raw counts"
        raise ValueError(msg)

    X = resolve_counts_matrix(tx_check, layer, require_nonnegative_int=False, sparse=True)
    gene_ids = resolve_tx_gene_mapping(ldata, allow_missing=True)
    proxy = tx_check.var[utr3_key].to_numpy(np.float64)
    cols = gene_check.var_names.get_indexer(gene_ids.to_numpy())
    use = (cols >= 0) & np.isfinite(proxy)
    rows = np.flatnonzero(use)

    out = np.full((gene_check.n_obs, gene_check.n_vars), np.nan, dtype=np.float64)
    if rows.size and gene_check.n_obs > 0 and gene_check.n_vars > 0:
        inc = sp.csr_matrix(
            (np.ones(rows.size, dtype=np.float64), (rows, cols[use])),
            shape=(tx_check.n_vars, gene_check.n_vars),
        )
        w_inc = sp.csr_matrix(
            (proxy[use], (rows, cols[use])),
            shape=(tx_check.n_vars, gene_check.n_vars),
        )
        min_tot = float(min_total_count)
        if sp.issparse(X):
            tot_csr = (X @ inc).tocsr()
            tot_csr.sum_duplicates()
            tot_csr.eliminate_zeros()
            if tot_csr.nnz:
                t_rows = np.repeat(np.arange(gene_check.n_obs, dtype=np.int64), np.diff(tot_csr.indptr))
                meas = (tot_csr.data >= min_tot) & (tot_csr.data > 0.0)
                if meas.any():
                    m_rows = t_rows[meas]
                    m_cols = tot_csr.indices[meas]
                    m_tot = tot_csr.data[meas].astype(np.float64, copy=False)
                    out[m_rows, m_cols] = 0.0
                    num_csr = (X @ w_inc).tocsr()
                    num_csr.sum_duplicates()
                    num_csr.eliminate_zeros()
                    if num_csr.nnz:
                        n_rows = np.repeat(np.arange(gene_check.n_obs, dtype=np.int64), np.diff(num_csr.indptr))
                        ok = ~np.isnan(out[n_rows, num_csr.indices])
                        if ok.any():
                            out[n_rows[ok], num_csr.indices[ok]] = num_csr.data[ok]
                    out[m_rows, m_cols] /= m_tot
        else:
            total = np.asarray(X @ inc, dtype=np.float64)
            numer = np.asarray(X @ w_inc, dtype=np.float64)
            np.divide(numer, total, out=out, where=(total >= min_tot) & (total > 0.0))

    if copy:
        ldata = ldata.copy()
    gene_modality(ldata).layers[key_added] = out
    return ldata if copy else None
