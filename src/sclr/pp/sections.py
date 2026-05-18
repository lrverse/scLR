"""Multi-section spatial operations.

DESIGN §6.5:
  - :func:`mirror_obsm` — replicate one modality's obsm[key] across
    all modalities. (Also exposed as :meth:`LongData.mirror_obsm`.)
  - :func:`concat_sections` — outer/inner concat of multiple LongData
    objects with a section batch_key + optional coord offset along an
    axis so panels don't overlap visually.
  - :func:`align_sections` — cross-section coord registration. Methods:
    ``image`` (uses scalefactors), ``min_distance`` (centroid centering),
    ``paste`` (delegated to ext.paste_align — raises NotImplementedError
    until that wrapper lands).
"""

from __future__ import annotations

from typing import Iterable, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from anndata import AnnData

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData


# ---------------------------------------------------------------------------
# mirror_obsm
# ---------------------------------------------------------------------------


def mirror_obsm(ldata: LongData, key: str = "spatial") -> None:
    """Replicate ``ldata.gene.obsm[key]`` across all modalities, in place.

    Functional twin of :meth:`LongData.mirror_obsm`. Useful for chained
    pp pipelines where the user wants the method on ``pp``. Silently
    no-ops when ``key`` is absent from ``gene.obsm`` (the underlying
    method's contract).
    """
    ldata.mirror_obsm(key=key)


# ---------------------------------------------------------------------------
# concat_sections
# ---------------------------------------------------------------------------


def concat_sections(
    sections: Sequence[LongData] | dict[str, LongData],
    *,
    batch_key: str = "section",
    join: Literal["inner", "outer"] = "outer",
    reset_coords: bool = True,
    coord_offset_axis: Literal["x", "y"] = "x",
    coord_offset_gap: float = 0.05,
    spatial_key: str = "spatial",
) -> LongData:
    """Concatenate multiple spatial :class:`LongData` along the cell axis.

    Parameters
    ----------
    sections
        Either an ordered iterable of :class:`LongData` (in which case
        ``batch_key`` values are ``"S0", "S1", ...``) OR a mapping
        ``{label: LongData}`` (labels become the batch values).
    batch_key
        Column added to each modality's ``obs`` carrying the section
        label. Required for downstream stratification.
    join
        ``"outer"`` (default) — union of variables across sections; missing
        entries become 0. ``"inner"`` — keep only variables present in
        EVERY section.
    reset_coords
        When True (default), shift each section's ``obsm[spatial_key]``
        along ``coord_offset_axis`` so the per-section bounding boxes
        don't overlap on the display. The shift is the cumulative
        extent of preceding sections plus ``coord_offset_gap * extent``.
        When False, the original coords survive unchanged (sections
        will overlap visually).
    coord_offset_axis
        ``"x"`` (default) — lay sections out left-to-right.
        ``"y"`` — top-to-bottom.
    coord_offset_gap
        Inter-section padding as a fraction of the per-section extent
        on the layout axis. Default 0.05 (5%).
    spatial_key
        Key into ``obsm`` carrying coords. Default ``"spatial"``.

    Returns
    -------
    LongData
        Concatenated object. ``obs[batch_key]`` carries the section
        labels; obs_names get a per-section suffix ``"-{label}"`` to
        avoid collisions.

    Raises
    ------
    ValidationError
        Sections have different modality sets (we refuse to silently
        ignore modalities present in only some sections — that's
        almost always a bug).
    """
    sections_map = _normalize_sections(sections)
    if not sections_map:
        raise ValidationError("concat_sections: no sections provided.")
    labels = list(sections_map.keys())

    # Validate modality alignment up-front.
    ref_mods = set(sections_map[labels[0]].mod.keys())
    for lab, sec in sections_map.items():
        if set(sec.mod.keys()) != ref_mods:
            extra = set(sec.mod.keys()) - ref_mods
            missing = ref_mods - set(sec.mod.keys())
            raise ValidationError(
                f"concat_sections: section {lab!r} has modality set "
                f"{sorted(sec.mod.keys())!r}; first section has "
                f"{sorted(ref_mods)!r}. Missing: {sorted(missing)!r}; "
                f"extra: {sorted(extra)!r}. Sections must share modalities."
            )

    # Apply coord offsets BEFORE concat (cheaper than after).
    if reset_coords:
        sections_map = _apply_coord_offsets(
            sections_map,
            axis=coord_offset_axis,
            gap=coord_offset_gap,
            spatial_key=spatial_key,
        )

    # Per-modality concat. We use anndata.concat with the standard
    # outer/inner join semantics; obs_names disambiguated by label suffix.
    out_mods: dict[str, AnnData] = {}
    for mod_name in ref_mods:
        adatas = []
        for lab in labels:
            ad = sections_map[lab].mod[mod_name].copy()
            ad.obs_names = pd.Index(
                [f"{n}-{lab}" for n in ad.obs_names], name=None,
            )
            ad.obs[batch_key] = lab
            adatas.append(ad)
        import anndata as adlib

        merged = adlib.concat(
            adatas, axis=0, join=join, label=None,  # we already wrote batch_key manually
            keys=None, merge="unique", fill_value=0,
        )
        out_mods[mod_name] = merged

    # All modalities must agree on obs_names — anndata.concat gives the
    # same row order for each, so we just assemble.
    new_ld = LongData(out_mods)

    # Preserve uns from the first section + a section-roster.
    first = sections_map[labels[0]]
    for k, v in first.uns.items():
        new_ld.uns[k] = v
    new_ld.uns["sections"] = list(labels)
    return new_ld


def _normalize_sections(
    sections: Sequence[LongData] | dict[str, LongData],
) -> dict[str, LongData]:
    if isinstance(sections, dict):
        out = {str(k): v for k, v in sections.items()}
    else:
        seq = list(sections)
        out = {f"S{i}": ld for i, ld in enumerate(seq)}
    for lab, ld in out.items():
        if not isinstance(ld, LongData):
            raise ValidationError(
                f"concat_sections: section {lab!r} is "
                f"{type(ld).__name__}, expected LongData."
            )
    return out


def _apply_coord_offsets(
    sections_map: dict[str, LongData],
    *,
    axis: Literal["x", "y"],
    gap: float,
    spatial_key: str,
) -> dict[str, LongData]:
    """Shift each section's coords along ``axis`` so bounding boxes don't overlap.

    Operates on copies; caller's LongData objects are unchanged.
    """
    if axis not in ("x", "y"):
        raise ValidationError(
            f"_apply_coord_offsets: axis={axis!r}; expected 'x' or 'y'."
        )
    if gap < 0:
        raise ValidationError(
            f"_apply_coord_offsets: gap must be ≥ 0 (got {gap!r})."
        )
    axis_idx = 0 if axis == "x" else 1
    out: dict[str, LongData] = {}
    cursor = 0.0
    for lab, ld in sections_map.items():
        new_ld = ld.copy()
        coords = new_ld.gene.obsm.get(spatial_key)
        if coords is None:
            out[lab] = new_ld
            continue
        coords = np.asarray(coords, dtype=np.float64).copy()
        # Shift so the minimum on the axis becomes `cursor`.
        ax_min = float(coords[:, axis_idx].min())
        ax_max = float(coords[:, axis_idx].max())
        extent = ax_max - ax_min
        coords[:, axis_idx] += (cursor - ax_min)
        new_ld.gene.obsm[spatial_key] = coords
        new_ld.mirror_obsm(spatial_key)
        cursor += extent * (1.0 + gap)
        out[lab] = new_ld
    return out


# ---------------------------------------------------------------------------
# align_sections
# ---------------------------------------------------------------------------


def align_sections(
    ldata: LongData,
    *,
    batch_key: str = "section",
    method: Literal["image", "paste", "min_distance"] = "min_distance",
    reference: str | None = None,
    spatial_key: str = "spatial",
    copy: bool = False,
) -> LongData | None:
    """Cross-section coord registration.

    Methods
    -------
    ``"min_distance"`` (default)
        Translate each section's centroid to the reference section's
        centroid. The simplest faithful registration: doesn't rotate
        / scale, just centers. Works on any data shape.

    ``"image"``
        Use the per-section scalefactors stashed under
        ``uns["spatial"][library_id]["scalefactors"]`` (Visium
        convention) to bring coords to a shared image-pixel space.
        Requires the same library to be present in every section's
        ``uns["spatial"]``; raises if not.

    ``"paste"``
        Delegate to PASTE (Zeira et al. Nat Methods 2022) — a true
        pairwise probabilistic alignment with optional rotation /
        non-rigid warping. Stub until ``ext.paste_align`` ships;
        currently raises :class:`NotImplementedError` with a hint.

    Parameters
    ----------
    ldata
        Multi-section :class:`LongData` (produced by
        :func:`concat_sections` or built manually with the same
        ``batch_key``).
    batch_key
        Column on ``ldata.gene.obs`` carrying section labels.
    reference
        Label of the section to align everything else TO. ``None``
        (default) → first section in obs order.
    spatial_key
        ``obsm`` key with coords (default ``"spatial"``).
    copy
        Standard semantics.

    Returns
    -------
    LongData | None
        ``None`` when ``copy=False`` (in-place); the deep-copy when
        ``copy=True``.
    """
    if copy:
        ldata = ldata.copy()
    if batch_key not in ldata.gene.obs.columns:
        raise ValidationError(
            f"align_sections: gene.obs has no column {batch_key!r}. "
            f"Did you forget to run pp.concat_sections first?"
        )
    if spatial_key not in ldata.gene.obsm:
        raise ValidationError(
            f"align_sections: gene.obsm has no key {spatial_key!r}."
        )
    labels = ldata.gene.obs[batch_key].astype(str)
    distinct = list(pd.unique(labels))
    if not distinct:
        raise ValidationError("align_sections: no sections present.")
    if reference is None:
        reference = distinct[0]
    if reference not in distinct:
        raise ValidationError(
            f"align_sections: reference={reference!r} not in sections "
            f"{distinct!r}."
        )

    if method == "min_distance":
        _align_min_distance(
            ldata, labels=labels, reference=reference, spatial_key=spatial_key,
        )
    elif method == "image":
        _align_image(
            ldata, labels=labels, reference=reference, spatial_key=spatial_key,
        )
    elif method == "paste":
        raise NotImplementedError(
            "align_sections: method='paste' is delegated to "
            "ext.paste_align (PASTE Zeira et al. Nat Methods 2022). "
            "That wrapper has not landed yet — see DESIGN §10. "
            "Use method='min_distance' or method='image' for now."
        )
    else:
        raise ValidationError(
            f"align_sections: method={method!r}; "
            f"expected 'image', 'paste', or 'min_distance'."
        )
    return ldata if copy else None


def _align_min_distance(
    ldata: LongData,
    *,
    labels: pd.Series,
    reference: str,
    spatial_key: str,
) -> None:
    """Translate each non-ref section so its centroid lands on the ref's."""
    coords = np.asarray(ldata.gene.obsm[spatial_key], dtype=np.float64).copy()
    ref_mask = (labels == reference).to_numpy()
    if not ref_mask.any():
        raise ValidationError(
            f"_align_min_distance: reference {reference!r} has no cells."
        )
    ref_centroid = coords[ref_mask].mean(axis=0)
    for lab in pd.unique(labels):
        if lab == reference:
            continue
        m = (labels == lab).to_numpy()
        if not m.any():
            continue
        section_centroid = coords[m].mean(axis=0)
        coords[m] += (ref_centroid - section_centroid)
    ldata.gene.obsm[spatial_key] = coords
    ldata.mirror_obsm(spatial_key)


def _align_image(
    ldata: LongData,
    *,
    labels: pd.Series,
    reference: str,
    spatial_key: str,
) -> None:
    """Use Visium scalefactors to map every section into the ref image space.

    Each section's coords are stored in image-pixel coords of its OWN
    image (per scanpy.read_visium contract). To bring them onto the
    reference image, scale by ``ref_hires / section_hires`` (i.e. the
    ratio of hires scale factors).
    """
    uns_spatial = ldata.uns.get("spatial")
    if not uns_spatial:
        raise ValidationError(
            "_align_image: no uns['spatial'] block. method='image' is "
            "only meaningful when each section has Visium scalefactors."
        )
    sf = {}
    for lib_id, block in uns_spatial.items():
        sb = block.get("scalefactors")
        if isinstance(sb, dict) and "tissue_hires_scalef" in sb:
            sf[str(lib_id)] = float(sb["tissue_hires_scalef"])
    if reference not in sf:
        raise ValidationError(
            f"_align_image: reference section {reference!r} has no "
            f"tissue_hires_scalef in uns['spatial']."
        )
    ref_scale = sf[reference]
    coords = np.asarray(ldata.gene.obsm[spatial_key], dtype=np.float64).copy()
    for lab in pd.unique(labels):
        if lab == reference:
            continue
        if lab not in sf:
            raise ValidationError(
                f"_align_image: section {lab!r} has no tissue_hires_scalef. "
                f"Either set it on uns['spatial'][{lab!r}] or use a "
                f"different method."
            )
        scale = sf[lab]
        m = (labels == lab).to_numpy()
        coords[m] *= (ref_scale / scale)
    ldata.gene.obsm[spatial_key] = coords
    ldata.mirror_obsm(spatial_key)
