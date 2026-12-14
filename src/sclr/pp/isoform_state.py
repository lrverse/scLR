"""Dominant transcript per gene."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_tx_gene_mapping,
    write_uns_payload,
)
from sclr._stats._usage import dominant_tx_per_gene


def _tx_gene_groups(ldata: LongData, tx) -> dict[str, np.ndarray]:
    if "gene_id" in tx.var.columns:
        return resolve_gene_groups(tx)
    mapping = resolve_tx_gene_mapping(ldata, allow_missing=True)
    valid = ~mapping.isna().to_numpy()
    if not valid.any():
        return {}
    vpos = np.flatnonzero(valid)
    codes, genes = pd.factorize(mapping.iloc[vpos].to_numpy())
    order = np.argsort(codes, kind="stable")
    sorted_pos = vpos[order]
    splits = np.flatnonzero(np.diff(codes[order])) + 1
    return dict(zip(genes.tolist(), np.split(sorted_pos, splits), strict=True))


def isoform_state(
    ldata: LongData,
    *,
    counts_layer: str | None = None,
    allow_fractional_counts: bool = False,
    key_added: str = "isoform_state",
    copy: bool = False,
) -> LongData | None:
    """Pick each gene's dominant transcript on counts pooled over all cells.

    Parameters
    ----------
    ldata
        Container with ``transcript`` (``var["gene_id"]`` or catalog) and ``gene`` modalities.
    counts_layer
        Transcript count layer; ``None`` reads ``.X``.
    allow_fractional_counts
        Accept non-integer (EM) counts.
    key_added
        ``mod["transcript"].uns`` key for the result.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy). Writes ``mod["transcript"].uns[key_added]``
    with table ``dominant_tx`` (indexed by ``gene_id``: ``dominant_tx_id``,
    ``dominant_tx_pos``, ``pooled_count``, ``pooled_total``,
    ``pooled_margin``, ``n_isoforms``) and mirrors ``dominant_tx_id`` /
    ``dominant_tx_margin`` onto ``mod["gene"].var``.
    """
    tx_check = ldata.require("transcript")
    gene_check = gene_modality(ldata)
    if counts_layer is None and "log1p" in tx_check.uns:
        msg = "mod['transcript'].X is log-transformed (uns['log1p']); pass counts_layer= pointing at raw counts"
        raise ValueError(msg)
    X = resolve_counts_matrix(
        tx_check, counts_layer, require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts, sparse=True,
    )
    gene_groups = _tx_gene_groups(ldata, tx_check)
    dominant_tx = dominant_tx_per_gene(tx_check, counts_layer=counts_layer, gene_groups=gene_groups, X=X)
    if dominant_tx.empty:
        msg = "no genes with isoforms: empty transcript modality or missing gene_id mapping"
        raise ValueError(msg)
    if gene_check.n_vars > 0 and not dominant_tx.index.isin(gene_check.var_names).any():
        warnings.warn(
            "none of the dominant_tx gene_ids match mod['gene'].var_names "
            f"(e.g. {list(dominant_tx.index[:3])!r} vs {list(gene_check.var_names[:3])!r}); "
            "mod['gene'].var['dominant_tx_id'] will be all NaN",
            UserWarning, stacklevel=2,
        )

    if copy:
        ldata = ldata.copy()
    tx = ldata.mod["transcript"]
    gene = gene_modality(ldata)
    write_uns_payload(
        tx, key_added,
        params={
            "counts_layer": counts_layer,
            "allow_fractional_counts": allow_fractional_counts,
        },
        tables={"dominant_tx": dominant_tx},
    )
    gene.var["dominant_tx_id"] = dominant_tx["dominant_tx_id"].reindex(gene.var_names).to_numpy()
    gene.var["dominant_tx_margin"] = dominant_tx["pooled_margin"].reindex(gene.var_names).to_numpy()
    return ldata if copy else None
