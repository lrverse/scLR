"""Per-cluster transcript / event marker discovery.

Thin wrapper over :func:`scanpy.tl.rank_genes_groups` applied to a
chosen modality. Routes the ``groupby`` column from
``ldata.gene.obs`` to the modality's obs (so users don't have to
``pp.sync`` first), then runs scanpy's standard ranking and stores
the result under ``ldata.mod[modality].uns[key_added]``.
"""

from __future__ import annotations

from typing import Literal, Optional

import scanpy as sc

from sclr._constants import EVENT, GENE, JUNCTION, TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData


def markers(
    ldata: LongData,
    groupby: str,
    *,
    modality: Literal["gene", "transcript", "junction", "event"] = TRANSCRIPT,
    method: str = "wilcoxon",
    n_top: int = 50,
    key_added: str = "markers",
    use_raw: bool = False,
    layer: Optional[str] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Find marker transcripts / events per cluster.

    Parameters
    ----------
    groupby
        Column in ``ldata.gene.obs``. Auto-copied to the target
        modality's obs before delegating.
    modality
        Where to look for markers. Default ``"transcript"``; ``"gene"``
        is a sanity-check redirect to standard scanpy gene markers.
    method
        Forwarded to scanpy. Common: ``"wilcoxon"`` (default), ``"t-test"``.
    n_top
        How many top markers per group to keep.
    key_added
        Result lives at ``ldata.mod[modality].uns[key_added]``.
    use_raw, layer
        Forwarded to scanpy. ``use_raw=False`` + ``layer=None`` reads
        ``.X`` (which is typically normalized after pp.normalize_total).
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(modality, _caller="tl.markers")
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.markers: groupby={groupby!r} not in gene.obs.columns."
        )

    ad = ldata.mod[modality]
    # Copy groupby column to the modality (cell-aligned)
    ad.obs[groupby] = ldata.gene.obs[groupby].reindex(ad.obs_names).to_numpy()

    sc.tl.rank_genes_groups(
        ad, groupby=groupby, method=method, n_genes=n_top,
        key_added=key_added, use_raw=use_raw, layer=layer,
    )

    return ldata if copy else None
