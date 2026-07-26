"""Cross-modality alignment and obs propagation."""

from __future__ import annotations

from typing import Iterable, Optional

import mudata

from lrdata import LongData
from sclr._resolvers import gene_modality


def sync(
    ldata: LongData,
    *,
    obs_keys: Optional[Iterable[str]] = None,
    var_align: bool = False,
) -> None:
    """Force re-alignment of all modalities to ``ldata.mod["gene"].obs_names``.

    After filtering operations (especially when an external workflow has
    mutated a single modality), modalities can fall out of cell-order
    sync. ``sync`` brings everyone back to ``gene.obs_names`` (the
    canonical cell index for a :class:`LongData`).

    Parameters
    ----------
    obs_keys
        If given, also copy these columns from ``gene.obs`` to every
        other modality's ``obs``. Typical use: propagate cluster labels
        (e.g. ``["leiden"]``) so downstream isoform-level plots can color
        by cluster.

        Missing keys are silently skipped; pre-existing columns on the
        target modality are overwritten. Column dtype is preserved, so a
        categorical ``leiden`` stays categorical on every modality.
    var_align
        If ``True``, drop transcripts / junctions whose ``var['gene_id']``
        is no longer in ``ldata.mod["gene"].var_names`` (e.g. after filtering
        out empty genes). Default ``False`` (leave var alone).

    Notes
    -----
    Mutates in place; no ``copy=`` parameter — sync is the alignment
    primitive other ``pp`` functions can call when they need a clean
    state, and creating a new container at every call would be wasteful.

    Reordered modalities are written straight into ``.mod`` and reconciled
    by a single closing ``ldata.update()``. ``AlignedModDict.__setitem__``
    cannot do this job: it aligns to whichever modality comes *first* in
    ``.mod`` rather than to ``gene``, and it refuses to act at all while
    the existing modalities disagree with each other — which is precisely
    the state ``sync`` exists to repair. Sync is the repair primitive, so
    it works one level below the invariant and re-establishes it on the
    way out. The set check below is the same validation assignment would
    have run, so nothing is lost.

    Raises
    ------
    ValueError
        Some modality has cell barcodes that don't exist on ``gene``;
        this is a genuine data problem (not just an ordering issue) and
        we can't fix it silently.
    """
    gene = gene_modality(ldata)
    ref = list(gene.obs_names)
    ref_set = set(ref)

    with mudata.set_options(pull_on_update=False):
        for name, ad in list(ldata.mod.items()):
            if name == "gene":
                continue
            cur = list(ad.obs_names)
            if set(cur) != ref_set:
                only_in_mod = set(cur) - ref_set
                raise ValueError(
                    f"sync: modality {name!r} has {len(only_in_mod)} cells "
                    f"not in gene; cannot align silently. Re-run the upstream "
                    f"reader, or call `pp.harmonize_barcodes` first."
                )
            if cur != ref:
                dict.__setitem__(ldata.mod, name, ad[ref].copy())

        if obs_keys is not None:
            for key in obs_keys:
                if key not in gene.obs.columns:
                    continue
                col = gene.obs[key]
                for name, ad in ldata.mod.items():
                    if name == "gene":
                        continue
                    ad.obs[key] = col.reindex(ad.obs_names)

        if var_align:
            gene_set = set(gene.var_names)
            for name, ad in list(ldata.mod.items()):
                if name == "gene":
                    continue
                if "gene_id" not in ad.var.columns:
                    continue
                keep = ad.var["gene_id"].isin(gene_set).to_numpy()
                if not keep.all():
                    ad._inplace_subset_var(keep)

        ldata.update()
