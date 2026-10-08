"""3' UTR length proxy per transcript and per (cell, gene)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import gene_modality, resolve_counts_matrix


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
    if copy:
        ldata = ldata.copy()
    if ldata.catalog is None:
        msg = "ldata.catalog is required"
        raise ValueError(msg)
    cat = ldata.catalog
    tx = ldata.require("transcript")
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
    tx.var[key_added] = np.clip(lengths, 0.0, None)
    return ldata if copy else None


def utr3_length_matrix(
    ldata: LongData,
    *,
    layer: str | None = None,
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
    if copy:
        ldata = ldata.copy()
    tx = ldata.require("transcript")
    gene = gene_modality(ldata)
    if "utr3_length" not in tx.var.columns:
        msg = "mod['transcript'].var['utr3_length'] missing; run pp.utr3_lengths first"
        raise ValueError(msg)
    X = resolve_counts_matrix(tx, layer, require_nonnegative_int=False)
    proxy = tx.var["utr3_length"].to_numpy(np.float64)
    cols = gene.var_names.get_indexer(tx.var["gene_id"].astype(str).to_numpy())
    use = (cols >= 0) & ~np.isnan(proxy)
    rows = np.flatnonzero(use)
    incidence = sp.csr_matrix(
        (np.ones(rows.size), (rows, cols[use])), shape=(tx.n_vars, gene.n_vars),
    )
    total = np.asarray(X @ incidence)
    numer = np.asarray((X * np.where(use, proxy, 0.0)) @ incidence)
    out = np.full(total.shape, np.nan)
    np.divide(numer, total, out=out, where=(total >= min_total_count) & (total > 0))
    gene.layers[key_added] = out
    return ldata if copy else None
