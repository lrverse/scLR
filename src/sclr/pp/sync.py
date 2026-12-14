"""Cross-modality cell-order repair."""

from __future__ import annotations

from lrdata import LongData

from sclr.pp._mudata_utils import _slice_axis_map, _slice_pairwise_map


def sync(ldata: LongData) -> None:
    """Reorder every modality (and global ``obs``/``obsm``/``obsp``) to ``mod["gene"]``'s cell order, in place.

    Raises ``ValueError`` when a modality holds cells absent from ``gene``.
    """
    ref_ad = ldata.require("gene")
    ref_idx = ref_ad.obs_names
    ref_set = set(ref_idx)

    # Validate cell sets across all modalities before touching anything.
    for name, ad in ldata.mod.items():
        cur_set = set(ad.obs_names)
        if cur_set != ref_set:
            msg = (
                f"sync: modality {name!r} has {len(cur_set - ref_set)} cell(s) not in 'gene' "
                f"and {len(ref_set - cur_set)} missing; repair barcodes upstream first."
            )
            raise ValueError(msg)

    mods_aligned = all(ad.obs_names.equals(ref_idx) for ad in ldata.mod.values())
    global_aligned = ldata.obs_names.equals(ref_idx)
    if mods_aligned and global_aligned:
        return

    obs_idx = None if global_aligned else ldata.obs_names.get_indexer(ref_idx)
    if obs_idx is not None and (obs_idx < 0).any():
        obs_idx = None

    mod_keys = set(ldata.mod.keys())
    saved_obsm = {k: ldata.obsm.pop(k) for k in list(ldata.obsm.keys()) if k not in mod_keys}
    saved_obsp = {k: ldata.obsp.pop(k) for k in list(ldata.obsp.keys())}

    if obs_idx is not None:
        ldata._obs = ldata._obs.iloc[obs_idx].copy()

    ldata.align_to("gene")

    for k, v in saved_obsm.items():
        ldata.obsm[k] = v if obs_idx is None else _slice_axis_map(v, obs_idx)
    for k, v in saved_obsp.items():
        ldata.obsp[k] = v if obs_idx is None else _slice_pairwise_map(v, obs_idx)
