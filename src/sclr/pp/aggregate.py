"""Aggregation of transcript-level counts to gene-level."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._constants import GENE, TRANSCRIPT
from sclr._exceptions import ModalityMissingError, ValidationError
from sclr.core.longdata import LongData


def aggregate_tx_to_gene(
    ldata: LongData,
    *,
    layer_in: Optional[str] = None,
    write_layer: str = "counts",
    copy: bool = False,
) -> Optional[LongData]:
    """Recompute gene-level counts by summing transcript counts per gene.

    Useful after :func:`filter_transcripts` to refresh
    ``ldata.gene`` so its counts reflect the surviving transcript set.

    Parameters
    ----------
    layer_in
        Source layer on the transcript modality. ``None`` (default) reads
        from ``mod["transcript"].X``; otherwise reads from the named layer
        (must exist, else :class:`ValidationError`).
    write_layer
        Where to put the aggregated gene matrix. Two forms:

        - ``"X"`` — overwrite ``mod["gene"].X`` directly.
        - any other string — write to ``mod["gene"].layers[write_layer]``,
          leaving ``X`` untouched. Default ``"counts"``.

        The ``"X"`` form is the right choice when you want downstream
        scanpy / pp / tl code (which reads ``X`` by default) to see the
        re-aggregated matrix. The layer form is safer when you want to
        keep the original ``X`` (e.g., as ground-truth from the upstream
        gene-level reader) for comparison.
    copy
        ``False`` (default) mutates in place; ``True`` returns a new
        :class:`LongData`.

    The gene_id → transcript_id mapping is taken from
    ``mod["transcript"].var["gene_id"]`` if that column exists;
    otherwise from ``ldata.catalog.transcripts["gene_id"]``; if neither is
    available, :class:`ValidationError` is raised.

    Transcripts whose gene_id is **not** present in ``mod["gene"].var_names``
    are silently dropped from the aggregation with a one-shot
    :class:`UserWarning` naming the count (these usually indicate upstream
    data inconsistency between gene and transcript pipelines).

    Raises
    ------
    ModalityMissingError
        ``transcript`` modality not present.
    ValidationError
        No gene_id mapping available, or ``layer_in`` does not exist.
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(TRANSCRIPT, _caller="pp.aggregate_tx_to_gene")
    gene = ldata.gene
    tx = ldata.tx

    if layer_in is None:
        src = tx.X
    else:
        if layer_in not in tx.layers:
            raise ValidationError(
                f"pp.aggregate_tx_to_gene: layer {layer_in!r} not found on "
                f"transcript modality; available: {sorted(tx.layers.keys())}."
            )
        src = tx.layers[layer_in]

    tx_gene_map = _resolve_tx_gene_mapping(ldata)
    aggregator = _build_aggregator(
        tx_var_names=tx.var_names,
        tx_gene_map=tx_gene_map,
        gene_var_names=gene.var_names,
    )

    if sp.issparse(src):
        gene_mat = sp.csr_matrix(src @ aggregator).astype(np.float32)
    else:
        gene_mat = np.asarray(src) @ aggregator.toarray()
        gene_mat = gene_mat.astype(np.float32)

    if write_layer == "X":
        gene.X = gene_mat
    else:
        gene.layers[write_layer] = gene_mat

    return ldata if copy else None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _resolve_tx_gene_mapping(ldata: LongData) -> pd.Series:
    """Return a Series indexed by tx_id with gene_id values.

    Source priority: ``mod["transcript"].var["gene_id"]`` → catalog.
    """
    tx = ldata.tx
    if "gene_id" in tx.var.columns:
        return tx.var["gene_id"].astype(str)
    if ldata.has_catalog:
        cat = ldata.catalog
        if "gene_id" not in cat.transcripts.columns:
            raise ValidationError(
                "pp.aggregate_tx_to_gene: catalog.transcripts lacks "
                "'gene_id' column."
            )
        # Reindex to tx_var_names, may produce NaN for unmapped tx
        mapping = cat.transcripts["gene_id"].reindex(tx.var_names)
        if mapping.isna().any():
            n_missing = int(mapping.isna().sum())
            raise ValidationError(
                f"pp.aggregate_tx_to_gene: {n_missing} transcript(s) not "
                f"in catalog.transcripts (e.g. "
                f"{list(mapping.index[mapping.isna()][:3])})."
            )
        return mapping.astype(str)
    raise ValidationError(
        "pp.aggregate_tx_to_gene: cannot map transcripts to genes. "
        "Provide either mod['transcript'].var['gene_id'] or attach a "
        "TranscriptCatalog via ldata.catalog = ..."
    )


def _build_aggregator(
    tx_var_names,
    tx_gene_map: pd.Series,
    gene_var_names,
) -> sp.csr_matrix:
    """Return a sparse (n_tx, n_genes) boolean-like incidence matrix M.

    ``M[t, g] = 1`` iff transcript t belongs to gene g (and g is present
    in ``gene_var_names``). Transcripts whose gene is absent are dropped
    (column index = -1, filtered out) with a single ``UserWarning``.
    """
    gene_to_idx = {g: i for i, g in enumerate(gene_var_names)}
    n_tx = len(tx_var_names)
    n_genes = len(gene_var_names)

    gene_per_tx = tx_gene_map.reindex(tx_var_names).to_numpy()
    cols = np.fromiter(
        (gene_to_idx.get(g, -1) for g in gene_per_tx),
        dtype=np.int64,
        count=n_tx,
    )
    valid = cols >= 0
    n_dropped = int((~valid).sum())
    if n_dropped:
        sample = list(tx_var_names[~valid][:3])
        warnings.warn(
            f"pp.aggregate_tx_to_gene: {n_dropped} transcript(s) reference "
            f"a gene_id not present in mod['gene'].var_names (e.g. "
            f"{sample}); dropped from aggregation.",
            UserWarning,
            stacklevel=3,
        )

    rows = np.arange(n_tx, dtype=np.int64)[valid]
    cols = cols[valid]
    data = np.ones(rows.size, dtype=np.float32)
    return sp.csr_matrix(
        (data, (rows, cols)), shape=(n_tx, n_genes)
    )
