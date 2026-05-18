"""Spatial scatter overlay for :class:`LongData`.

Auto-routes ``value`` to the right modality (gene / transcript /
junction / event) or to a ``ldata.gene.obs`` column, then draws a 2-D
scatter at ``ldata.gene.obsm[spatial_key]``. When an external
:class:`spatialdata.SpatialData` is supplied via ``sdata=``, the call
is delegated to :func:`squidpy.pl.spatial_scatter` so tissue images,
shapes, and the rich squidpy plotting surface come along. If squidpy
is missing, scLR raises instead of silently dropping the image layer.

Design notes
------------
- ``value`` lookup is symmetric across feature IDs (gene / transcript /
  junction / event) AND obs columns. ``modality=`` is the disambiguator
  when the same string lives in two places.
- Continuous vs categorical is auto-detected from dtype; users can
  control coloring with ``cmap=`` (continuous) and ``palette=``
  (categorical) independently, so the same plot signature renders both.
- The matplotlib fallback covers everything users actually need
  (vmin/vmax/cmap/palette/groups/na_color/colorbar/legend/frameon),
  with every aesthetic exposed as a kwarg rather than buried in
  function-body literals.
- Coordinate convention: spatial obsm is ``(n_cells, 2)`` with
  ``[:, 0] = x`` and ``[:, 1] = y``. Y-axis inversion is opt-in via
  ``invert_y=`` since upstream tools' Y conventions differ; squidpy
  delegation handles its own image alignment.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from sclr._constants import GENE
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._palettes import CmapSpec, PaletteSpec, resolve_cmap, resolve_palette
from sclr.pl._utils import (
    _finalize_ax,
    dispatch_value_to_modality,
    is_categorical,
    prepare_ax,
)


def spatial(
    ldata: LongData,
    value: str,
    *,
    modality: Optional[str] = None,
    spatial_key: str = "spatial",
    sdata: Any = None,
    library_id: Optional[str] = None,
    layer: Optional[str] = None,
    use_squidpy: Optional[bool] = None,
    cmap: CmapSpec = None,
    palette: PaletteSpec = "omicverse28",
    size: float = 30.0,
    alpha: float = 1.0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    vcenter: Optional[float] = None,
    groups: Optional[Sequence[str]] = None,
    na_color: str = "#cccccc",
    colorbar: bool = True,
    colorbar_label: Optional[str] = None,
    colorbar_kwargs: Optional[Mapping] = None,
    legend: bool = True,
    legend_loc: str = "right margin",
    legend_fontsize: Optional[float] = None,
    legend_kwargs: Optional[Mapping] = None,
    scatter_kwargs: Optional[Mapping] = None,
    sort_order: bool = True,
    frameon: bool = False,
    invert_y: bool = False,
    aspect_equal: bool = True,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    figsize: tuple[float, float] = (6, 6),
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Axes:
    """Spatial overlay of one ``value`` across cells.

    Parameters
    ----------
    ldata
        Container. ``ldata.gene.obsm[spatial_key]`` must exist as a
        ``(n_cells, 2)`` array.
    value
        Anything that resolves to a single column of numbers or
        categories: a feature ID (gene / transcript / junction / event)
        or a ``ldata.gene.obs`` column name. Disambiguate with
        ``modality=`` when collisions are possible.
    modality
        Explicit modality lookup. ``None`` (default) auto-routes via
        :func:`sclr.pl._utils.dispatch_value_to_modality`.
    spatial_key
        Key under ``ldata.gene.obsm`` holding the ``(n_cells, 2)``
        coordinate matrix.
    sdata
        Optional :class:`spatialdata.SpatialData` instance for tissue
        image overlay. When provided AND ``squidpy`` is importable,
        ``use_squidpy`` auto-flips to ``True``.
    library_id
        Forwarded to squidpy when delegating; ignored by the matplotlib
        fallback (single section only).
    layer
        Layer to read from when ``value`` resolves to a feature. ``None``
        uses ``.X``.
    use_squidpy
        - ``None`` (default): True iff ``sdata`` is not None AND squidpy
          imports cleanly.
        - ``True``: require squidpy; raise on import failure.
        - ``False``: never delegate; always use matplotlib fallback.
    cmap
        Continuous colormap spec. Forwarded to
        :func:`sclr.pl._palettes.resolve_cmap`. Default is ``"viridis"``.
    palette
        Categorical palette spec. Forwarded to
        :func:`sclr.pl._palettes.resolve_palette`. The default is an
        omicverse-inspired 28-color palette rather than matplotlib's
        small tab10 cycle.
    size, alpha, vmin, vmax
        :meth:`Axes.scatter` parity. ``vmin`` / ``vmax`` clip the
        continuous-value range.
    vcenter
        If given (and value is continuous), uses
        :class:`matplotlib.colors.TwoSlopeNorm` so the colormap is
        anchored at this midpoint. Useful for log-fold-change overlays.
    groups
        Categorical filter: only color cells whose category is in
        ``groups``; the rest get ``na_color``. Ignored for continuous.
    na_color
        Color for NaN values (continuous) and out-of-``groups`` cells
        (categorical).
    colorbar, colorbar_label, colorbar_kwargs
        Continuous-only controls. ``colorbar_label`` defaults to
        ``value`` (or ``f"{layer}({value})"`` when layer is set).
    legend, legend_loc, legend_fontsize, legend_kwargs
        Categorical-only controls. ``legend_loc`` accepts matplotlib
        loc strings *or* ``"right margin"`` (place outside axes).
    scatter_kwargs
        Extra kwargs forwarded to :meth:`Axes.scatter` (e.g.
        ``edgecolor``, ``linewidths``, ``marker``).
    sort_order
        Continuous-only. Draw lower values first so high-expression /
        high-score spots are not hidden by the background cloud. This
        mirrors scanpy / omicverse embedding defaults.
    frameon
        Hide spines + ticks when ``False`` (default — matches
        ``sc.pl.spatial(frameon=False)``).
    invert_y
        Mirror y-axis. Default ``False``; set ``True`` if your
        coordinate system has image-style top-left origin.
    aspect_equal
        Equal aspect ratio. Default ``True`` (spatial coordinates are
        usually isotropic).
    title, xlabel, ylabel
        Auto-derived when ``None``.
    figsize, ax, show, save
        Standard scanpy-style finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes
    """
    coords = _get_spatial_coords(ldata, spatial_key)

    mod_name, source = dispatch_value_to_modality(
        ldata, value, modality_override=modality,
    )

    values, value_is_cat = _extract_values(
        ldata=ldata, value=value, mod_name=mod_name, source=source, layer=layer,
    )

    delegate = _should_delegate(sdata, use_squidpy)
    if delegate:
        return _delegate_to_squidpy(
            ldata=ldata, value=value, mod_name=mod_name, source=source,
            sdata=sdata, library_id=library_id, layer=layer,
            cmap=cmap, palette=palette, ax=ax, show=show, save=save,
            squidpy_kwargs={
                "size": size, "alpha": alpha, "vmin": vmin, "vmax": vmax,
                "groups": list(groups) if groups is not None else None,
                "na_color": na_color, "title": title,
                "legend_fontsize": legend_fontsize, "frameon": frameon,
                "figsize": figsize,
            },
        )

    # Matplotlib fallback
    ax = prepare_ax(
        ax, figsize=figsize, frameon=frameon,
        title=title if title is not None else value,
        xlabel=xlabel if xlabel is not None else (None if not frameon else "spatial x"),
        ylabel=ylabel if ylabel is not None else (None if not frameon else "spatial y"),
    )
    if aspect_equal:
        ax.set_aspect("equal", adjustable="datalim")
    if invert_y:
        ax.invert_yaxis()

    base_kwargs: dict = {"s": size, "alpha": alpha, "edgecolors": "none", "rasterized": True}
    if scatter_kwargs:
        base_kwargs.update(scatter_kwargs)

    if value_is_cat:
        _draw_categorical(
            ax=ax, coords=coords, values=values, palette=palette,
            groups=groups, na_color=na_color,
            base_kwargs=base_kwargs, legend=legend, legend_loc=legend_loc,
            legend_fontsize=legend_fontsize, legend_kwargs=legend_kwargs,
            value_label=value,
        )
    else:
        _draw_continuous(
            ax=ax, coords=coords, values=values, cmap=cmap,
            vmin=vmin, vmax=vmax, vcenter=vcenter, na_color=na_color,
            base_kwargs=base_kwargs, colorbar=colorbar,
            colorbar_label=colorbar_label if colorbar_label is not None
                else (f"{layer}({value})" if layer else value),
            colorbar_kwargs=colorbar_kwargs,
            sort_order=sort_order,
        )

    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Coordinate + value extraction
# ---------------------------------------------------------------------------


def _get_spatial_coords(ldata: LongData, spatial_key: str) -> np.ndarray:
    gene = ldata.mod[GENE]
    if spatial_key not in gene.obsm:
        raise ValidationError(
            f"pl.spatial: ldata.gene.obsm has no key {spatial_key!r}; "
            f"available: {list(gene.obsm)}. Spatial coordinates must be "
            f"populated upstream (e.g. by the reader, or via "
            f"`ldata.gene.obsm[{spatial_key!r}] = coords`)."
        )
    coords = np.asarray(gene.obsm[spatial_key])
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValidationError(
            f"pl.spatial: obsm[{spatial_key!r}] must have shape "
            f"(n_cells, ≥2); got {coords.shape}."
        )
    return coords[:, :2].astype(float)


def _extract_values(
    *,
    ldata: LongData,
    value: str,
    mod_name: Optional[str],
    source: str,
    layer: Optional[str],
) -> tuple[Union[np.ndarray, pd.Series], bool]:
    """Return ``(values, is_cat)``."""
    if source == "obs":
        col = ldata.mod[GENE].obs[value]
        return col.copy(), is_categorical(col)

    # source == "var"
    assert mod_name is not None
    ad = ldata.mod[mod_name]
    idx = ad.var_names.get_loc(value)
    if layer is None:
        mat = ad.X
    else:
        if layer not in ad.layers:
            raise ValidationError(
                f"pl.spatial: layer {layer!r} not found on mod[{mod_name!r}]; "
                f"available: {sorted(ad.layers)}."
            )
        mat = ad.layers[layer]

    if sp.issparse(mat):
        col = np.asarray(mat[:, idx].todense()).ravel()
    else:
        col = np.asarray(mat[:, idx]).ravel()
    return col.astype(float), False  # var data is always numeric


# ---------------------------------------------------------------------------
# squidpy delegation
# ---------------------------------------------------------------------------


def _should_delegate(sdata: Any, use_squidpy: Optional[bool]) -> bool:
    if use_squidpy is False:
        return False
    if use_squidpy is True:
        try:
            import squidpy  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "pl.spatial(use_squidpy=True) requires the `squidpy` package."
            ) from exc
        return True
    if sdata is None:
        return False
    try:
        import squidpy  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "pl.spatial received sdata= but `squidpy` is not installed. "
            "Install squidpy to render SpatialData-backed tissue images, "
            "or pass use_squidpy=False to intentionally draw the plain "
            "matplotlib scatter."
        ) from exc
    return True


def _delegate_to_squidpy(
    *,
    ldata: LongData,
    value: str,
    mod_name: Optional[str],
    source: str,
    sdata: Any,
    library_id: Optional[str],
    layer: Optional[str],
    cmap: CmapSpec,
    palette: PaletteSpec,
    ax: Optional[Axes],
    show: bool,
    save: Union[str, Path, None],
    squidpy_kwargs: Mapping,
) -> Axes:
    """Hand off to ``squidpy.pl.spatial_scatter``.

    squidpy operates on a single AnnData (not MuData). We pass the
    AnnData that owns ``value`` (gene for obs lookups, otherwise the
    matched modality).
    """
    import squidpy as sq

    if source == "obs":
        adata = ldata.mod[GENE]
    else:
        assert mod_name is not None
        adata = ldata.mod[mod_name]

    # squidpy ≥1.4 accepts both `sdata` and per-AnnData calls. We pass
    # the AnnData explicitly so the user controls modality routing; the
    # sdata argument supplies the image / shapes via library_id.
    resolved_cmap = resolve_cmap(cmap) if cmap is not None or _looks_continuous(adata, value, source) else None

    sq_kw: dict = {k: v for k, v in squidpy_kwargs.items() if v is not None}
    if resolved_cmap is not None:
        sq_kw["cmap"] = resolved_cmap

    out = sq.pl.spatial_scatter(
        adata,
        color=value,
        layer=layer if source == "var" else None,
        library_id=library_id,
        ax=ax,
        return_ax=True,
        **sq_kw,
    )

    if save is not None:
        (out.figure if hasattr(out, "figure") else plt.gcf()).savefig(
            str(save), bbox_inches="tight", dpi=150,
        )
    if show:
        plt.show()
    return out if isinstance(out, Axes) else plt.gca()


def _looks_continuous(adata, value: str, source: str) -> bool:
    if source == "var":
        return True
    col = adata.obs[value]
    return not is_categorical(col)


# ---------------------------------------------------------------------------
# Matplotlib drawing
# ---------------------------------------------------------------------------


def _draw_continuous(
    *,
    ax: Axes,
    coords: np.ndarray,
    values: np.ndarray,
    cmap: CmapSpec,
    vmin: Optional[float],
    vmax: Optional[float],
    vcenter: Optional[float],
    na_color: str,
    base_kwargs: dict,
    colorbar: bool,
    colorbar_label: str,
    colorbar_kwargs: Optional[Mapping],
    sort_order: bool,
) -> None:
    """Scatter with continuous coloring + colorbar + NaN handling."""
    values = np.asarray(values, dtype=float)
    nan_mask = ~np.isfinite(values)
    finite = ~nan_mask

    # Draw NaN cells first as a faint background
    if nan_mask.any():
        ax.scatter(
            coords[nan_mask, 0], coords[nan_mask, 1],
            c=na_color, **base_kwargs,
        )

    if not finite.any():
        return

    draw_idx = np.flatnonzero(finite)
    if sort_order:
        draw_idx = draw_idx[np.argsort(values[draw_idx], kind="stable")]

    resolved_cmap = resolve_cmap(cmap)
    norm = _make_continuous_norm(values[finite], vmin=vmin, vmax=vmax, vcenter=vcenter)
    sc = ax.scatter(
        coords[draw_idx, 0], coords[draw_idx, 1],
        c=values[draw_idx], cmap=resolved_cmap, norm=norm,
        **base_kwargs,
    )

    if colorbar:
        cbar_kw: dict = {"fraction": 0.046, "pad": 0.04, "label": colorbar_label}
        if colorbar_kwargs:
            cbar_kw.update(colorbar_kwargs)
        ax.figure.colorbar(sc, ax=ax, **cbar_kw)


def _draw_categorical(
    *,
    ax: Axes,
    coords: np.ndarray,
    values: np.ndarray,
    palette: PaletteSpec,
    groups: Optional[Sequence[str]],
    na_color: str,
    base_kwargs: dict,
    legend: bool,
    legend_loc: str,
    legend_fontsize: Optional[float],
    legend_kwargs: Optional[Mapping],
    value_label: str,
) -> None:
    """Scatter with one color per category + legend + groups filter."""
    s_raw = values.copy() if isinstance(values, pd.Series) else pd.Series(values)
    missing = s_raw.isna().to_numpy()
    s_vals = s_raw.astype(object).astype(str)

    if groups is not None:
        keep_set = set(map(str, groups))
        bg_mask = (~s_vals.isin(keep_set)).to_numpy() | missing
        if bg_mask.any():
            ax.scatter(
                coords[bg_mask, 0], coords[bg_mask, 1],
                c=na_color, **base_kwargs,
            )
        levels = [str(g) for g in groups if str(g) in set(s_vals[~missing])]
    else:
        bg_mask = missing
        if bg_mask.any():
            ax.scatter(
                coords[bg_mask, 0], coords[bg_mask, 1],
                c=na_color, **base_kwargs,
            )
        levels_raw = _ordered_levels(s_raw[~missing])
        levels = [str(lv) for lv in levels_raw]

    color_map = resolve_palette(levels, palette)

    handles = []
    for lv in levels:
        mask = ((s_vals == lv).to_numpy()) & ~missing
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color_map[lv], label=lv, **base_kwargs,
        )
        handles.append(Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor=color_map[lv], markeredgecolor="none",
            markersize=max(4.0, np.sqrt(base_kwargs.get("s", 30.0))),
            label=lv,
        ))

    if legend and handles:
        lkw: dict = {"fontsize": legend_fontsize or 8, "frameon": False, "title": value_label}
        if legend_loc == "right margin":
            lkw.update({"loc": "center left", "bbox_to_anchor": (1.02, 0.5)})
        else:
            lkw["loc"] = legend_loc
        if legend_kwargs:
            lkw.update(legend_kwargs)
        ax.legend(handles=handles, **lkw)


def _ordered_levels(s: pd.Series) -> list[str]:
    """Return level order: use Categorical order if present, else sorted unique."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        present = set(s.dropna().astype(object).tolist())
        return [str(c) for c in s.cat.categories if c in present]
    return [str(c) for c in pd.unique(s.dropna())]


def _make_continuous_norm(
    values: np.ndarray,
    *,
    vmin: Optional[float],
    vmax: Optional[float],
    vcenter: Optional[float],
):
    """Build a Normalize / TwoSlopeNorm given user clipping."""
    import matplotlib.colors as mcolors

    if values.size == 0:
        return None

    lo = float(np.min(values)) if vmin is None else float(vmin)
    hi = float(np.max(values)) if vmax is None else float(vmax)
    if lo == hi:
        hi = lo + 1e-12  # avoid degenerate norm
    if vcenter is not None:
        center = float(vcenter)
        if center <= lo:
            lo = np.nextafter(center, -np.inf)
        if center >= hi:
            hi = np.nextafter(center, np.inf)
        return mcolors.TwoSlopeNorm(vmin=lo, vcenter=center, vmax=hi)
    return mcolors.Normalize(vmin=lo, vmax=hi)
