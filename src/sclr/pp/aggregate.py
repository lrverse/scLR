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
    else the catalog); transcripts with missing/blank ``gene_id`` or whose
    gene is absent from ``mod["gene"].var_names`` are dropped with a warning.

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
    gene_check = gene_modality(ldata)
    tx_check = ldata.require("transcript")
    if not tx_check.obs_names.equals(gene_check.obs_names):
        msg = "mod['transcript'] is not cell-aligned with mod['gene']; run ldata.align_to('gene') first"
        raise ValueError(msg)
    if layer is None and "log1p" in tx_check.uns:
        msg = "mod['transcript'].X is log-transformed (uns['log1p']); pass layer= pointing at raw counts"
        raise ValueError(msg)
    require_layer(tx_check, layer, modality="transcript")

    gene_ids = resolve_tx_gene_mapping(ldata, allow_missing=True).reindex(tx_check.var_names)
    cols = gene_check.var_names.get_indexer(gene_ids.to_numpy())
    known = cols >= 0
    if tx_check.n_vars > 0 and not known.any():
        msg = (
            "none of the transcripts map to a gene_id in mod['gene'].var_names; "
            "check transcript.var['gene_id'] or run pp.harmonize_ids"
        )
        raise ValueError(msg)
    if not known.all():
        warnings.warn(
            f"{int((~known).sum())} transcript(s) reference a gene_id not present in "
            f"mod['gene'].var_names (e.g. {list(tx_check.var_names[~known][:3])}); dropped",
            UserWarning, stacklevel=2,
        )

    if copy:
        ldata = ldata.copy()
    gene = gene_modality(ldata)
    tx = ldata.mod["transcript"]
    src = require_layer(tx, layer, modality="transcript")
    if hasattr(src, "to_memory"):
        src = src.to_memory()

    rows = np.flatnonzero(known)
    incidence = sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float64), (rows, cols[known])),
        shape=(tx.n_vars, gene.n_vars),
    )
    out = src.astype(np.float64, copy=False) @ incidence
    out = out.tocsr().astype(np.float32) if sp.issparse(out) else np.asarray(out, dtype=np.float32)
    if key_added is None:
        gene.X = out
        gene.uns.pop("log1p", None)
    else:
        gene.layers[key_added] = out
    return ldata if copy else None
