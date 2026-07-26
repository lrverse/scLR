"""LongData-native transcript-derived gene state.

Identifies the dominant transcript per gene and writes the minimal
metadata needed by downstream coordination / switch / RBP tools.

This module owns no statistics of its own: every number it stores comes
from :mod:`sclr._stats._usage`, the shared usage kernel that
:func:`sclr.tl.coordinated_splicing`, :func:`sclr.tl.switch` and
:func:`sclr.tl.splicing_variability` also call. What this module adds is
the *container* layer — resolving the transcript modality and its
``gene_id`` grouping, gating the counts input, persisting the result in
the canonical ``uns`` payload shape, and mirroring the per-gene summary
onto ``mod["gene"].var``.

Two different senses of "dominant" appear below; do not conflate them:

- **Pooled** (``dominant_tx``, ``mod["gene"].var``) — the winner is
  decided once per gene on counts summed over *all* cells, so every cell
  is scored against the same reference isoform.
- **Per-cell** (``layer_added``) — the fraction that the *pooled* winner
  takes in each individual cell. A cell in which some other isoform
  dominates simply shows a low fraction; the layer never re-picks a
  per-cell winner.

Canonical, always-written outputs:

- ``ldata.mod["transcript"].uns['isoform_state']`` — payload with ``params``,
  ``schema_version``, ``source_modality='transcript'``,
  ``feature_axis='gene'``, ``tables``:
    - ``dominant_tx``  (gene_id-indexed: dominant_tx_id,
      dominant_tx_pos, pooled_count, pooled_total, pooled_margin,
      n_isoforms)
    - ``coverage``     (gene_id-indexed coverage cascade statistics;
      present only when ``coordination_filter=True``)
- ``ldata.mod["gene"].var['dominant_tx_id']`` — per-gene dominant transcript id
- ``ldata.mod["gene"].var['dominant_tx_margin']`` — top1 vs top2 pooled-count
  margin as a fraction of the gene's pooled total (1.0 for a single-isoform
  gene); NaN for genes with no transcript in the transcript modality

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

from lrdata import LongData

from sclr._resolvers import (
    gene_modality,
    mirror_feature_summary,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    write_uns_payload,
)
from sclr._stats._usage import (
    dominant_fraction_matrix,
    dominant_tx_per_gene,
    gene_passes_coordination_filter,
    isoform_entropy_per_cell_gene,
)


__all__ = ["isoform_state"]


def isoform_state(
    ldata: LongData,
    *,
    counts_layer: Optional[str] = None,
    allow_fractional_counts: bool = False,
    min_total_count: int = 3,
    coordination_filter: bool = False,
    key_added: str = "isoform_state",
    layer_added: Optional[str] = None,
    entropy_layer_added: Optional[str] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Compute transcript-derived gene state on a :class:`LongData`.

    The dominant transcript is chosen **pooled over all cells** (counts
    summed across the cell axis), so it is a per-gene property, not a
    per-cell one. ``layer_added`` then reports, per cell, the fraction
    that this one pooled winner takes within its gene — it does not
    re-pick a winner cell by cell. For a per-cell dominance *flip*, use
    :func:`sclr.tl.switch` / :func:`sclr.tl.traj_switch`.

    Parameters
    ----------
    ldata
        Container. Must have a ``transcript`` modality with
        ``var['gene_id']`` and a ``gene`` modality. gene_ids referenced
        from ``transcript.var['gene_id']`` that are absent from
        ``ldata.mod["gene"].var_names`` raise :class:`ValueError` if
        ``layer_added`` or ``entropy_layer_added`` is set (the
        cells × genes layers must align to ``gene.var_names``).
    counts_layer
        ``None`` (default) reads ``tx.X``; a string reads
        ``tx.layers[counts_layer]``. Validated as count-like by
        :func:`sclr._resolvers.resolve_counts_matrix` — passing a
        proportion / log1p / clr layer raises.
    allow_fractional_counts
        Accept non-integer counts. Off by default, so a normalised layer
        is caught rather than summarised. Turn it on for EM output
        (oarfish / lr_kallisto ``em_counts``): every statistic here —
        dominant transcript, its fraction, the entropy — is a ratio of
        sums and is well defined on non-negative reals.
    min_total_count
        Per-(cell, gene) count threshold below which the cell is NaN
        in the dominant-fraction / entropy matrices. It gates only those
        opt-in layers — the pooled ``dominant_tx`` table is computed on
        every cell regardless.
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
        ``ldata.mod["gene"].layers[layer_added]`` as dense ``float32``.
        Default ``None`` writes no dense layer at all — the coordination
        tools recompute this matrix transiently when they need it, so
        materializing it here only pays off if *you* read it repeatedly.
    entropy_layer_added
        Same, for the per-(cell, gene) Shannon entropy of the isoform
        proportions (nats).
    copy
        Standard scLR semantics; ``False`` mutates in place.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None`` (in-place mutation).
    """
    if copy:
        ldata = ldata.copy()

    tx_ad = resolve_modality(ldata, "transcript")
    gene_ad = gene_modality(ldata)

    # Gate the input: dominant-tx counting is only meaningful on raw
    # counts, so reject proportion / log1p / clr layers up front. The
    # dense matrix itself is not needed here — _usage reads the AnnData.
    resolve_counts_matrix(
        tx_ad, counts_layer, caller="pp.isoform_state",
        require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts,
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
            "allow_fractional_counts": allow_fractional_counts,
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

    if layer_added is None and entropy_layer_added is None:
        return ldata if copy else None

    # Both dense layers are laid out on gene.var_names, so a gene_id the
    # transcript modality knows about but the gene modality does not
    # would silently vanish from them. Refuse instead.
    missing = dominant_tx.index.difference(gene_ad.var_names)
    if len(missing):
        raise ValueError(
            f"pp.isoform_state: layer_added={layer_added!r} / "
            f"entropy_layer_added={entropy_layer_added!r} requested but "
            f"{len(missing)} gene_id(s) from the transcript modality are "
            f"absent from gene.var_names (e.g. {list(missing[:3])}). "
            "Run pp.aggregate_tx_to_gene to refresh gene.var_names, or "
            "drop the layer arguments if you do not need the dense cache."
        )
    genes = list(gene_ad.var_names)

    if layer_added is not None:
        dfm = dominant_fraction_matrix(
            tx_ad,
            counts_layer=counts_layer,
            gene_groups=gene_groups,
            dominant_tx=dominant_tx,
            min_total_count=min_total_count,
            genes=genes,
        )
        gene_ad.layers[layer_added] = dfm.to_numpy(dtype=np.float32)

    if entropy_layer_added is not None:
        ent = isoform_entropy_per_cell_gene(
            tx_ad,
            counts_layer=counts_layer,
            gene_groups=gene_groups,
            min_total_count=min_total_count,
            genes=genes,
        )
        gene_ad.layers[entropy_layer_added] = ent.to_numpy(dtype=np.float32)

    return ldata if copy else None
