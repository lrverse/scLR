"""Per-cluster transcript / event marker discovery.

Thin adapter over :func:`scanpy.tl.rank_genes_groups`. Everything it
adds over calling scanpy yourself is the container plumbing: it
resolves the modality by name, copies the ``groupby`` column from
``ldata.mod['gene'].obs`` onto the target modality (aligning by cell
name and preserving a Categorical's level order), and leaves the
result under ``ldata.mod[modality].uns[key_added]``. All statistics
are scanpy's.
"""

from __future__ import annotations

from typing import Optional


from sclr._resolvers import resolve_modality
from lrdata import LongData


__all__ = ["markers"]


def markers(
    ldata: LongData,
    groupby: str,
    *,
    modality: str = "transcript",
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
    ldata
        Target container; the ranking runs on the named modality.
    groupby
        Column in ``ldata.mod['gene'].obs``. **Copied onto**
        ``ldata.mod[modality].obs`` under the same name before
        delegating (scanpy needs it there); an existing column of that
        name on the target modality is overwritten. Categorical dtype
        and level order survive the copy, so the group order in the
        result matches the gene modality.
    modality
        Any key in ``ldata.mod``. Default ``"transcript"``; ``"gene"``
        is a sanity-check redirect to standard scanpy gene markers.
    method
        Forwarded to scanpy. Common: ``"wilcoxon"`` (default), ``"t-test"``.
    n_top
        How many top markers per group to keep — scanpy's ``n_genes``.
    key_added
        Result lives at ``ldata.mod[modality].uns[key_added]``, in
        scanpy's ``rank_genes_groups`` record-array layout (``names``,
        ``scores``, ``pvals``, ``pvals_adj``, ``logfoldchanges``), not
        scLR's ``write_uns_payload`` table shape.
    use_raw, layer
        Forwarded to scanpy. ``use_raw=False`` + ``layer=None`` reads
        ``.X`` (which is typically normalized after pp.normalize_total).
    copy
        Standard scLR semantics.

    Raises
    ------
    ValueError
        ``modality`` absent from ``ldata.mod``; ``groupby`` not a
        column of ``ldata.mod['gene'].obs``.
    """
    import scanpy as sc
    if copy:
        ldata = ldata.copy()

    ad = resolve_modality(ldata, modality)
    gene = resolve_modality(ldata, "gene")
    if groupby not in gene.obs.columns:
        raise ValueError(
            f"tl.markers: groupby={groupby!r} not in gene.obs.columns."
        )

    # Assigning the Series (not a bare ndarray) aligns on obs_names and
    # keeps a Categorical categorical — scanpy would otherwise re-derive
    # the levels alphabetically and silently reorder the output groups.
    ad.obs[groupby] = gene.obs[groupby]

    sc.tl.rank_genes_groups(
        ad, groupby=groupby, method=method, n_genes=n_top,
        key_added=key_added, use_raw=use_raw, layer=layer,
    )

    return ldata if copy else None
