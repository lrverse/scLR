"""LongData-native transcript-derived gene state.

This module owns one public function — :func:`isoform_state` — which
identifies the dominant transcript per gene and writes the *minimal*
metadata needed by downstream coordination / switch / RBP tools.

Storage contract (addon §2.3, §2.4)
-----------------------------------
The canonical, always-written outputs are:

- ``ldata.tx.uns['isoform_state']`` — payload with
  ``params``, ``schema_version``, ``source_modality='transcript'``,
  ``feature_axis='gene'``, ``tables``:
    - ``dominant_tx``  (gene_id-indexed: dominant_tx_id, dominant_tx_pos,
      pooled_count, pooled_total, pooled_margin, n_isoforms)
    - ``coverage``     (gene_id-indexed coverage cascade statistics)
- ``ldata.gene.var['dominant_tx_id']`` — per-gene dominant transcript id
- ``ldata.gene.var['dominant_tx_margin']`` — top1 vs top2 pooled-count margin

The opt-in, density-breaking outputs are gated behind
``layer_added=`` and ``entropy_layer_added=``:

- ``ldata.gene.layers[layer_added]`` — cells × genes dense ``float32``
  matrix of per-cell dominant-tx fraction (NaN where per-(cell, gene)
  total < ``min_total_count``).
- ``ldata.gene.layers[entropy_layer_added]`` — cells × genes dense
  ``float32`` matrix of per-(cell, gene) Shannon entropy of isoform
  proportions.

The default call writes NO dense gene-level layer — this is the
explicit policy in addon §2.3. Coordination tools compute these
matrices transiently when they need them.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from sclr._constants import GENE, TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr._resolvers import (
    mirror_feature_summary,
    resolve_counts_matrix,
    resolve_gene_groups,
    write_uns_payload,
)
from sclr._stats._coverage import gene_passes_coordination_filter
from sclr._stats._topology import (
    dominant_fraction_matrix,
    dominant_tx_per_gene,
    isoform_entropy_per_cell_gene,
)
from sclr.core.longdata import LongData


__all__ = ["isoform_state"]


def isoform_state(
    ldata: LongData,
    *,
    counts_layer: Optional[str] = None,
    min_total_count: int = 3,
    coordination_filter: bool = False,
    key_added: str = "isoform_state",
    layer_added: Optional[str] = None,
    entropy_layer_added: Optional[str] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Compute transcript-derived gene state on a :class:`LongData`.

    Parameters
    ----------
    ldata
        Container. Must have a ``transcript`` modality with
        ``var['gene_id']``; gene_ids referenced from there that are
        absent from ``ldata.gene.var_names`` raise
        :class:`ValidationError` if ``layer_added`` or
        ``entropy_layer_added`` is set (the cells × genes layers must
        align to ``gene.var_names``).
    counts_layer
        ``None`` (default) reads ``tx.X``; a string reads
        ``tx.layers[counts_layer]``. Validated as count-like by
        :func:`sclr._resolvers.resolve_counts_matrix` — passing a
        proportion / log1p / clr layer raises.
    min_total_count
        Per-(cell, gene) count threshold below which the cell is NaN
        in the dominant-fraction / entropy matrices.
    coordination_filter
        If ``True``, also write a ``coverage`` table with the per-gene
        cascade-filter statistics that
        :func:`tl.coordinated_splicing` / :func:`tl.splicing_variability`
        consult internally. Default ``False`` keeps the payload lean.
    key_added
        Key under which the canonical payload is written
        (``ldata.tx.uns[key_added]``).
    layer_added
        If set, write the cells × genes dominant-tx-fraction matrix to
        ``ldata.gene.layers[layer_added]``. Default ``None`` keeps the
        layer space clean (addon §2.3).
    entropy_layer_added
        Same but for the per-(cell, gene) Shannon-entropy matrix.
    copy
        Standard scLR semantics; ``False`` mutates in place.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None`` (in-place mutation).
    """
    if copy:
        ldata = ldata.copy()
    ldata.require(TRANSCRIPT, _caller="pp.isoform_state")
    tx_ad = ldata.tx
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "pp.isoform_state requires var['gene_id'] on the transcript modality."
        )

    # Validate counts (rejects proportion / log layers)
    resolve_counts_matrix(
        tx_ad, counts_layer, caller="pp.isoform_state",
        require_nonnegative_int=True,
    )
    gene_groups = resolve_gene_groups(tx_ad)

    dominant_tx = dominant_tx_per_gene(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
    )
    if dominant_tx.empty:
        raise ValidationError(
            "pp.isoform_state: no genes with isoforms — empty transcript "
            "modality or missing gene_id mapping."
        )

    tables = {"dominant_tx": dominant_tx}
    if coordination_filter:
        _, coverage = gene_passes_coordination_filter(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        )
        tables["coverage"] = coverage

    write_uns_payload(
        tx_ad,
        key_added,
        params={
            "counts_layer": counts_layer,
            "min_total_count": min_total_count,
            "coordination_filter": coordination_filter,
            "layer_added": layer_added,
            "entropy_layer_added": entropy_layer_added,
        },
        tables=tables,
        source_modality="transcript",
        feature_axis="gene",
    )

    # Mirror per-gene dominant tx id + margin onto gene.var. The summary
    # is indexed by gene_id and gene.var_names is gene_id (canonical scLR
    # invariant); use mirror_feature_summary which reindexes gracefully.
    mirror_feature_summary(
        ldata,
        target_modality=GENE,
        summary=dominant_tx[["dominant_tx_id", "pooled_margin"]].rename(
            columns={"pooled_margin": "dominant_tx_margin"}
        ),
        columns=["dominant_tx_id", "dominant_tx_margin"],
    )

    # Optional dense gene-level caches (addon §2.3 opt-in).
    if layer_added is not None:
        gene_ad = ldata.mod[GENE]
        missing = [g for g in dominant_tx.index if g not in gene_ad.var_names]
        if missing:
            raise ValidationError(
                f"pp.isoform_state: layer_added={layer_added!r} requested but "
                f"{len(missing)} gene_id(s) from the transcript modality are "
                f"absent from gene.var_names (e.g. {missing[:3]}). "
                "Run pp.aggregate_tx_to_gene to refresh gene.var_names, or "
                "drop layer_added if you do not need the dense cache."
            )
        dfm = dominant_fraction_matrix(
            tx_ad,
            counts_layer=counts_layer,
            gene_groups=gene_groups,
            dominant_tx=dominant_tx,
            min_total_count=min_total_count,
            genes=list(gene_ad.var_names),
        )
        gene_ad.layers[layer_added] = dfm.to_numpy(dtype=np.float32)

    if entropy_layer_added is not None:
        gene_ad = ldata.mod[GENE]
        ent = isoform_entropy_per_cell_gene(
            tx_ad,
            counts_layer=counts_layer,
            gene_groups=gene_groups,
            min_total_count=min_total_count,
            genes=list(gene_ad.var_names),
        )
        gene_ad.layers[entropy_layer_added] = ent.to_numpy(dtype=np.float32)

    return ldata if copy else None
