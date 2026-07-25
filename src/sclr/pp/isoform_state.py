"""LongData-native transcript-derived gene state.

Identifies the dominant transcript per gene and writes the minimal
metadata needed by downstream coordination / switch / RBP tools.

Canonical, always-written outputs:

- ``ldata.mod["transcript"].uns['isoform_state']`` — payload with ``params``,
  ``schema_version``, ``source_modality='transcript'``,
  ``feature_axis='gene'``, ``tables``:
    - ``dominant_tx``  (gene_id-indexed: dominant_tx_id,
      dominant_tx_pos, pooled_count, pooled_total, pooled_margin,
      n_isoforms)
    - ``coverage``     (gene_id-indexed coverage cascade statistics)
- ``ldata.mod["gene"].var['dominant_tx_id']`` — per-gene dominant transcript id
- ``ldata.mod["gene"].var['dominant_tx_margin']`` — top1 vs top2 pooled-count margin

Opt-in, density-breaking outputs gated behind ``layer_added=`` and
``entropy_layer_added=``:

- ``ldata.mod["gene"].layers[layer_added]`` — cells × genes dense ``float32``
  matrix of per-cell dominant-tx fraction (NaN where per-(cell, gene)
  total < ``min_total_count``).
- ``ldata.mod["gene"].layers[entropy_layer_added]`` — cells × genes dense
  ``float32`` matrix of per-(cell, gene) Shannon entropy of isoform
  proportions.

The default call writes NO dense gene-level layer; coordination tools
compute these matrices transiently when they need them.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from sclr._resolvers import (
    gene_modality,
    mirror_feature_summary,
    resolve_counts_matrix,
    resolve_gene_groups,
    write_uns_payload,
)
from sclr._stats._usage import gene_passes_coordination_filter
from sclr._stats._usage import (
    dominant_fraction_matrix,
    dominant_tx_per_gene,
    isoform_entropy_per_cell_gene,
)
from lrdata import LongData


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
        absent from ``ldata.mod["gene"].var_names`` raise
        :class:`ValueError` if ``layer_added`` or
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
        (``ldata.mod["transcript"].uns[key_added]``).
    layer_added
        If set, write the cells × genes dominant-tx-fraction matrix to
        ``ldata.mod["gene"].layers[layer_added]``. Default ``None`` keeps the
        layer space clean.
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
    if "transcript" not in ldata.mod:

        raise ValueError("pp.isoform_state" + f" requires modality {'transcript'!r}.")
    tx_ad = ldata.mod["transcript"]
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "pp.isoform_state requires var['gene_id'] on the transcript modality."
        )

    # Reject non-count layers (proportion / log) — dominant-tx counting
    # is only meaningful on raw integer counts.
    resolve_counts_matrix(
        tx_ad, counts_layer, caller="pp.isoform_state",
        require_nonnegative_int=True,
    )
    gene_groups = resolve_gene_groups(tx_ad)

    dominant_tx = dominant_tx_per_gene(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
    )
    if dominant_tx.empty:
        raise ValueError(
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

    # gene.var_names is gene_id (canonical scLR invariant), so the
    # summary index aligns directly via mirror_feature_summary's reindex.
    mirror_feature_summary(
        ldata,
        target_modality="gene",
        summary=dominant_tx[["dominant_tx_id", "pooled_margin"]].rename(
            columns={"pooled_margin": "dominant_tx_margin"}
        ),
        columns=["dominant_tx_id", "dominant_tx_margin"],
    )

    if layer_added is not None:
        gene_ad = gene_modality(ldata)
        missing = [g for g in dominant_tx.index if g not in gene_ad.var_names]
        if missing:
            raise ValueError(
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
        gene_ad = gene_modality(ldata)
        ent = isoform_entropy_per_cell_gene(
            tx_ad,
            counts_layer=counts_layer,
            gene_groups=gene_groups,
            min_total_count=min_total_count,
            genes=list(gene_ad.var_names),
        )
        gene_ad.layers[entropy_layer_added] = ent.to_numpy(dtype=np.float32)

    return ldata if copy else None
