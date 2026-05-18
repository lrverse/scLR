"""Spatial isoform-usage plots.

DESIGN §9.5. Two functions:

  - :func:`spatial_isoform`: faceted scatter, one panel per isoform
    (or per section / per region). Each panel colors spots by counts
    or within-gene PSI. Optional tissue image background.

  - :func:`spatial_isoform_pie`: per-spot scatterpie of isoform
    proportions. Each spot is rendered as a small pie chart whose
    slices encode the within-gene proportion of each transcript.
    Top-K isoforms shown; remaining proportions pooled into an "other"
    slice.

Both functions assume the LongData has ``obsm["spatial"]`` set on
``mod["transcript"]`` (or whichever ``modality`` is used). Build it
via the joint readers (:func:`read_visium_lr`, etc.) or call
:func:`pp.mirror_obsm` after manually attaching coords.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Wedge

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import PaletteSpec, resolve_palette
from sclr.pl._utils import _finalize_ax, _finalize_fig, require_catalog


Normalize = Literal["counts", "psi"]
Facet = Literal["isoform", "section", "region"]


# ---------------------------------------------------------------------------
# spatial_isoform: one panel per isoform / section / region
# ---------------------------------------------------------------------------


def spatial_isoform(
    ldata: LongData,
    gene: str,
    *,
    modality: str = TRANSCRIPT,
    transcripts: Optional[Sequence[str]] = None,
    facet: Facet = "isoform",
    section_key: str = "section",
    region_key: str = "region",
    normalize: Normalize = "counts",
    spatial_key: str = "spatial",
    overlay_image: bool = False,
    image_alpha: float = 0.5,
    ncols: int = 3,
    spot_size: float = 6.0,
    cmap: str = "viridis",
    na_color: str = "#d9d9d9",
    share_color_scale: bool = True,
    colorbar: bool = True,
    invert_y: bool = False,
    scatter_kwargs: Optional[Mapping] = None,
    show: bool = True,
    save: str | Path | None = None,
    fig: Optional[Figure] = None,
) -> Figure:
    """Faceted spatial scatter for a gene's isoforms.

    Parameters
    ----------
    ldata
        :class:`LongData` with ``obsm[spatial_key]`` populated on the
        chosen ``modality``.
    gene
        Gene ID. Used to pick isoforms from
        ``mod[modality].var["gene_id"]`` (or
        ``catalog.transcripts``).
    modality
        Which modality to read counts from. Default ``"transcript"``.
    transcripts
        Explicit isoform list; otherwise all transcripts of ``gene``.
    facet
        - ``"isoform"`` (default): one panel per isoform.
        - ``"section"``: one panel per section (requires ``section_key``
          in ``obs``); each panel shows the sum across all isoforms.
        - ``"region"``: one panel per region (requires ``region_key``);
          each panel shows the gene total within that region.
    section_key, region_key
        ``obs`` columns used by ``facet="section"`` / ``facet="region"``.
    normalize
        ``"counts"`` (default) — raw count per spot.
        ``"psi"`` — within-gene proportion (per spot, isoform_count /
        sum_isoforms_for_that_gene); displayed on a fixed [0, 1] scale.
    overlay_image
        When True, require ``ldata.uns["spatial"]`` to carry a tissue
        image and render it beneath the scatter. Missing or malformed
        image metadata raises instead of being ignored.
    image_alpha
        Alpha for the tissue-image overlay (default 0.5).
    ncols
        Subplot grid width.
    spot_size
        ``s`` arg for matplotlib scatter.
    cmap
        Color map.
    na_color
        Color for spots whose isoform value is NaN.
    share_color_scale
        When True, all panels use the same color range. This makes
        faceted isoform plots comparable instead of auto-scaling each
        isoform independently.
    invert_y
        Invert the y-axis for image-coordinate conventions. Exposed as
        a parameter rather than hard-coded because spatial readers differ.
    show, save
        Standard finalize.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ad = _require_modality(ldata, modality)
    coords = _require_coords(ad, spatial_key)
    tx_ids = _resolve_tx_for_gene(ldata, ad, gene, transcripts)
    if not tx_ids:
        raise ValidationError(
            f"pl.spatial_isoform: gene {gene!r} has no transcripts in "
            f"mod[{modality!r}]."
        )

    counts = _dense_subset(ad, tx_ids)  # cells × n_tx
    if normalize == "psi":
        row_sums = counts.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            values_per_iso = np.where(row_sums > 0, counts / row_sums, 0.0)
        vmin, vmax = 0.0, 1.0
        cbar_label = "Π within gene"
    elif normalize == "counts":
        values_per_iso = counts
        if share_color_scale and np.isfinite(values_per_iso).any():
            vmin, vmax = 0.0, float(np.nanmax(values_per_iso))
            if vmax <= vmin:
                vmax = vmin + 1e-12
        else:
            vmin, vmax = None, None
        cbar_label = "counts"
    else:
        raise ValidationError(
            f"pl.spatial_isoform: normalize={normalize!r}; "
            f"expected 'counts' or 'psi'."
        )

    panels = _panel_definitions(
        ldata=ldata, ad=ad, gene=gene, tx_ids=tx_ids,
        values_per_iso=values_per_iso, coords=coords,
        facet=facet, section_key=section_key, region_key=region_key,
    )
    if not panels:
        raise ValidationError(
            f"pl.spatial_isoform: facet={facet!r} produced no panels."
        )

    n = len(panels)
    nrows = (n + ncols - 1) // ncols
    if fig is None:
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3.5 * ncols, 3.2 * nrows),
            squeeze=False,
        )
    else:
        axes = fig.subplots(nrows, ncols, squeeze=False)
    axes_flat = axes.ravel()

    for i, (title, mask, panel_values) in enumerate(panels):
        ax = axes_flat[i]
        _draw_panel(
            ax=ax,
            coords=coords if mask is None else coords[mask],
            values=panel_values,
            title=title,
            spot_size=spot_size, cmap=cmap, vmin=vmin, vmax=vmax,
            overlay_image=overlay_image, image_alpha=image_alpha,
            spatial_uns=ldata.uns.get("spatial"),
            cbar_label=cbar_label,
            na_color=na_color,
            colorbar=colorbar,
            invert_y=invert_y,
            scatter_kwargs=scatter_kwargs,
        )
    # Hide unused panels.
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_axis_off()
    fig.suptitle(gene, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _finalize_fig(fig, show=show, save=save)


# ---------------------------------------------------------------------------
# spatial_isoform_pie: per-spot scatterpie of isoform proportions
# ---------------------------------------------------------------------------


def spatial_isoform_pie(
    ldata: LongData,
    gene: str,
    *,
    modality: str = TRANSCRIPT,
    transcripts: Optional[Sequence[str]] = None,
    top_n: int = 4,
    spatial_key: str = "spatial",
    pie_scale: float = 0.8,
    overlay_image: bool = False,
    image_alpha: float = 0.5,
    palette: PaletteSpec = "omicverse28",
    invert_y: bool = False,
    background_color: str = "#d9d9d9",
    background_size: float = 2.0,
    legend_max_label_len: int = 28,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: str | Path | None = None,
) -> Axes:
    """Per-spot scatterpie of isoform proportions for a single gene.

    Each spot is rendered as a small pie chart whose slices encode
    the within-gene proportion of each transcript (after restricting
    to the top-K isoforms by total counts across spots; the remaining
    proportion is pooled into an ``_other`` slice).

    Parameters
    ----------
    gene
        Gene ID to plot.
    modality
        Default ``"transcript"``.
    transcripts
        Override the top-K choice with an explicit list.
    top_n
        Cap on isoforms shown. Default 4 — pies with more than ~6
        slices stop being legible.
    pie_scale
        Per-spot pie size; relative to the average inter-spot distance.
        Default 0.8 = pies almost touch.
    overlay_image, image_alpha
        Tissue image overlay (Visium uns['spatial']).
    palette
        Palette for slice colors. The default follows omicverse's
        larger qualitative palette so top-K isoforms remain distinct.
    invert_y
        Invert the y-axis for image-coordinate conventions.
    ax
        Existing axes; otherwise a square figure is created.
    show, save
        Standard finalize.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ad = _require_modality(ldata, modality)
    coords = _require_coords(ad, spatial_key)
    tx_ids = _resolve_tx_for_gene(ldata, ad, gene, transcripts)
    if not tx_ids:
        raise ValidationError(
            f"pl.spatial_isoform_pie: gene {gene!r} has no transcripts."
        )

    counts = _dense_subset(ad, tx_ids)  # cells × n_tx
    pooled = counts.sum(axis=0)
    order = np.argsort(-pooled, kind="stable")
    if top_n is not None and top_n < len(order):
        top_idx = order[: int(top_n)]
        other_idx = order[int(top_n) :]
        top_counts = counts[:, top_idx]
        other_sum = counts[:, other_idx].sum(axis=1, keepdims=True)
        all_counts = np.concatenate([top_counts, other_sum], axis=1)
        slice_labels = [tx_ids[int(i)] for i in top_idx] + ["_other"]
    else:
        all_counts = counts
        slice_labels = list(tx_ids)

    row_sums = all_counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        proportions = np.where(row_sums > 0, all_counts / row_sums, 0.0)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    if overlay_image:
        _maybe_overlay_image(ax, ldata.uns.get("spatial"), image_alpha)

    ax.scatter(
        coords[:, 0], coords[:, 1],
        s=background_size, c=background_color, edgecolors="none",
        rasterized=True, zorder=0,
    )

    color_map = resolve_palette(slice_labels, palette)
    colors = [color_map[label] for label in slice_labels]
    radius = _resolve_pie_radius(coords, pie_scale=pie_scale)

    for (x, y), props in zip(coords, proportions):
        if not np.isfinite(props).all() or float(props.sum()) <= 0:
            continue
        _draw_pie_at(ax, x=float(x), y=float(y),
                     props=props, radius=radius, colors=colors)

    # Equal-aspect scatter axes.
    ax.set_aspect("equal")
    ax.set_xlim(coords[:, 0].min() - radius * 2,
                coords[:, 0].max() + radius * 2)
    ax.set_ylim(coords[:, 1].min() - radius * 2,
                coords[:, 1].max() + radius * 2)
    if invert_y:
        ax.invert_yaxis()
    ax.set_title(gene)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    # Legend.
    handles = [
        plt.Line2D([], [], marker="o", linestyle="",
                   markerfacecolor=c, markeredgecolor="black",
                   markersize=8, label=_truncate_label(name, legend_max_label_len))
        for name, c in zip(slice_labels, colors)
    ]
    ax.legend(handles=handles, fontsize=7, loc="upper right",
              bbox_to_anchor=(1.18, 1.0), frameon=False)
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _require_modality(ldata: LongData, modality: str):
    if modality not in ldata.mod:
        raise ValidationError(
            f"pl.spatial_isoform: modality {modality!r} not in ldata.mod "
            f"(have {sorted(ldata.mod.keys())!r})."
        )
    return ldata.mod[modality]


def _require_coords(ad, spatial_key: str) -> np.ndarray:
    if spatial_key not in ad.obsm:
        raise ValidationError(
            f"pl.spatial_isoform: obsm[{spatial_key!r}] not present on the "
            f"modality. Build with a spatial reader or call "
            f"`pp.mirror_obsm(ldata)` after manually attaching coords."
        )
    coords = np.asarray(ad.obsm[spatial_key], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValidationError(
            f"pl.spatial_isoform: obsm[{spatial_key!r}] must be shape "
            f"(n_obs, ≥2); got {coords.shape}."
        )
    return coords[:, :2]


def _resolve_tx_for_gene(
    ldata: LongData, ad, gene: str, transcripts: Optional[Sequence[str]],
) -> list[str]:
    if transcripts is not None:
        present = [t for t in transcripts if t in ad.var_names]
        if not present:
            raise ValidationError(
                f"pl.spatial_isoform: none of the requested transcripts "
                f"{list(transcripts)!r} are in the modality."
            )
        return present
    # Prefer var['gene_id'] then catalog.transcripts.
    if "gene_id" in ad.var.columns:
        tx_ids = list(ad.var_names[ad.var["gene_id"].astype(str) == gene])
        if tx_ids:
            return tx_ids
    if "catalog" in ldata.uns:
        cat = ldata.uns["catalog"]
        if gene in cat.genes.index:
            tx_ids = list(
                cat.transcripts.index[cat.transcripts["gene_id"] == gene]
            )
            return [t for t in tx_ids if t in ad.var_names]
    return []


def _dense_subset(ad, tx_ids: list[str]) -> np.ndarray:
    cols = ad[:, tx_ids].X
    if sp.issparse(cols):
        cols = cols.toarray()
    return np.asarray(cols, dtype=np.float64)


def _panel_definitions(
    *,
    ldata: LongData,
    ad,
    gene: str,
    tx_ids: list[str],
    values_per_iso: np.ndarray,
    coords: np.ndarray,
    facet: Facet,
    section_key: str,
    region_key: str,
) -> list[tuple[str, Optional[np.ndarray], np.ndarray]]:
    """Build the (title, cell-mask-or-None, per-spot-value) tuples."""
    if facet == "isoform":
        return [
            (tx, None, values_per_iso[:, i])
            for i, tx in enumerate(tx_ids)
        ]
    if facet == "section":
        if section_key not in ldata.gene.obs.columns:
            raise ValidationError(
                f"pl.spatial_isoform: facet='section' needs "
                f"gene.obs[{section_key!r}]."
            )
        labels = ldata.gene.obs[section_key].astype(str).to_numpy()
        total = values_per_iso.sum(axis=1)
        out = []
        for lab in pd.unique(labels):
            mask = (labels == lab)
            out.append((f"{lab}", mask, total[mask]))
        return out
    if facet == "region":
        if region_key not in ldata.gene.obs.columns:
            raise ValidationError(
                f"pl.spatial_isoform: facet='region' needs "
                f"gene.obs[{region_key!r}]."
            )
        labels = ldata.gene.obs[region_key].astype(str).to_numpy()
        total = values_per_iso.sum(axis=1)
        return [
            (f"{lab}", (labels == lab), total[(labels == lab)])
            for lab in pd.unique(labels)
        ]
    raise ValidationError(
        f"pl.spatial_isoform: facet={facet!r}; "
        f"expected 'isoform', 'section', or 'region'."
    )


def _draw_panel(
    *,
    ax: Axes,
    coords: np.ndarray,
    values: np.ndarray,
    title: str,
    spot_size: float, cmap: str,
    vmin: Optional[float], vmax: Optional[float],
    overlay_image: bool, image_alpha: float,
    spatial_uns,
    cbar_label: str,
    na_color: str,
    colorbar: bool,
    invert_y: bool,
    scatter_kwargs: Optional[Mapping],
) -> None:
    if overlay_image:
        _maybe_overlay_image(ax, spatial_uns, image_alpha)

    base_kw: dict = {"s": spot_size, "edgecolors": "none", "rasterized": True}
    if scatter_kwargs:
        base_kw.update(scatter_kwargs)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if (~finite).any():
        ax.scatter(coords[~finite, 0], coords[~finite, 1], c=na_color, **base_kw)
    if finite.any():
        order = np.flatnonzero(finite)
        order = order[np.argsort(values[order], kind="stable")]
        sc = ax.scatter(
            coords[order, 0], coords[order, 1], c=values[order],
            cmap=cmap, vmin=vmin, vmax=vmax, **base_kw,
        )
        if colorbar:
            cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(cbar_label, fontsize=7)
            cbar.ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    if invert_y:
        ax.invert_yaxis()


def _maybe_overlay_image(ax, spatial_uns, alpha: float) -> None:
    """Draw the first available hires/lowres tissue image, or raise."""
    if not spatial_uns:
        raise ValidationError(
            "pl.spatial_isoform: overlay_image=True but ldata.uns['spatial'] "
            "is missing or empty."
        )
    for _lib_id, block in spatial_uns.items():
        images = block.get("images") if isinstance(block, dict) else None
        if not images:
            continue
        img = images.get("hires")
        if img is None:
            img = images.get("lowres")
        if img is None:
            continue
        ax.imshow(img, alpha=alpha, zorder=0)
        return
    raise ValidationError(
        "pl.spatial_isoform: overlay_image=True but no 'hires' or 'lowres' "
        "image was found under ldata.uns['spatial'][*]['images']."
    )


def _resolve_pie_radius(coords: np.ndarray, *, pie_scale: float) -> float:
    """Heuristic pie radius based on the median nearest-neighbor distance."""
    n = len(coords)
    if n < 2:
        return 1.0
    # Cheap O(n²) nearest neighbor — fine up to a few thousand spots.
    # Switch to KDTree if profiling flags this on Visium-scale data.
    if n > 5000:
        # Subsample for the heuristic to keep this O(s²).
        idx = np.random.default_rng(0).choice(n, size=5000, replace=False)
        coords_sub = coords[idx]
    else:
        coords_sub = coords
    d = np.linalg.norm(
        coords_sub[:, None, :] - coords_sub[None, :, :], axis=2,
    )
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return float(np.median(nn) * pie_scale / 2.0)


def _draw_pie_at(
    ax: Axes, *, x: float, y: float, props: np.ndarray,
    radius: float, colors: list,
) -> None:
    theta_start = 0.0
    for p, c in zip(props, colors):
        if p <= 0:
            continue
        theta_end = theta_start + 360.0 * float(p)
        ax.add_patch(Wedge(
            (x, y), radius, theta_start, theta_end,
            facecolor=c, edgecolor="white", linewidth=0.12,
        ))
        theta_start = theta_end


def _truncate_label(label: str, max_len: int) -> str:
    text = str(label)
    if max_len > 1 and len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text
