"""Dominant transcript per gene."""

from __future__ import annotations

from lrdata import LongData

from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    write_uns_payload,
)
from sclr._stats._usage import dominant_tx_per_gene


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
        Container with ``transcript`` (``var["gene_id"]``) and ``gene`` modalities.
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
    if copy:
        ldata = ldata.copy()
    tx = ldata.require("transcript")
    gene = gene_modality(ldata)
    resolve_counts_matrix(
        tx, counts_layer, require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts, sparse=True,
    )
    gene_groups = resolve_gene_groups(tx)
    dominant_tx = dominant_tx_per_gene(tx, counts_layer=counts_layer, gene_groups=gene_groups)
    if dominant_tx.empty:
        msg = "no genes with isoforms: empty transcript modality or missing gene_id mapping"
        raise ValueError(msg)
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
