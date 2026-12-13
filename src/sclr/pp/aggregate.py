"""Transcript → gene count aggregation."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import gene_modality, require_layer, resolve_tx_gene_mapping


def aggregate_tx_to_gene(
    ldata: LongData,
    *,
    layer: str | None = None,
    key_added: str | None = None,
    copy: bool = False,
) -> LongData | None:
    """Sum transcript counts per gene onto ``mod["gene"]``'s feature axis.

    Transcripts are matched by ``gene_id`` (``transcript.var["gene_id"]``,
    else the catalog); transcripts whose gene is absent from
    ``mod["gene"].var_names`` are dropped with a warning.

    Parameters
    ----------
    ldata
        Target container with ``gene`` and ``transcript`` modalities.
    layer
        Transcript layer to sum; ``None`` reads ``.X``.
    key_added
        ``mod["gene"]`` layer to write; ``None`` overwrites ``mod["gene"].X``.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); the gene matrix is float32, sparse iff the
    source was.
    """
    if copy:
        ldata = ldata.copy()
    gene = gene_modality(ldata)
    tx = ldata.require("transcript")
    src = require_layer(tx, layer, modality="transcript")

    cols = gene.var_names.get_indexer(resolve_tx_gene_mapping(ldata).reindex(tx.var_names).to_numpy())
    known = cols >= 0
    if not known.all():
        warnings.warn(
            f"{int((~known).sum())} transcript(s) reference a gene_id not present in "
            f"mod['gene'].var_names (e.g. {list(tx.var_names[~known][:3])}); dropped",
            UserWarning, stacklevel=2,
        )
    rows = np.flatnonzero(known)
    incidence = sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols[known])),
        shape=(tx.n_vars, gene.n_vars),
    )
    out = src @ incidence
    out = out.tocsr().astype(np.float32) if sp.issparse(out) else np.asarray(out, dtype=np.float32)
    if key_added is None:
        gene.X = out
    else:
        gene.layers[key_added] = out
    return ldata if copy else None
