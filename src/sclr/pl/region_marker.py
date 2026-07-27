"""Region × top-isoforms marker grid.

Consumes :func:`sclr.tl.region_isoform_marker` output and renders a
dotplot whose rows are regions and whose columns are the union of each
region's top-K marker isoforms. Two encodings per cell:

- dot **size** ∝ statistical strength (default ``-log10(p_adj)``);
- dot **colour** ∝ the chosen effect metric — ``"delta_pi"`` (default,
  signed: how much the isoform's gene-internal proportion changes in
  this region vs the comparison partner) or ``"mean_psi"`` (positive,
  the region's mean within-gene proportion for that isoform).

The function understands both output flavours of
:func:`sclr.tl.region_isoform_marker`:

1. **DIE mode** (``method="die"``, the canonical / default path): the
   payload at ``ldata.mod['gene'].uns[key]`` is the addon §2.7 envelope with
   a ``"results"`` :class:`~pandas.DataFrame` indexed by
   ``(gene_id, group_a, group_b)``. The top-K selection runs per
   ``group_a`` (= region) using the most-significant ``(R, *)``
   comparison per gene.

2. **scanpy ranking mode** (``method="wilcoxon"`` / ``"binom"``): the
   payload at ``ldata.mod[modality].uns[key]`` is the standard
   :func:`scanpy.tl.rank_genes_groups` dictionary of recarrays. The
   top-K selection reads each region column directly.

Both flavours are routed to the same dotplot drawing path; the only
asymmetry is that the DIE path knows about ``delta_pi`` (signed effect),
while the scanpy path uses ``logfoldchanges`` for the equivalent role
(it is still signed, but lives at the gene/isoform level via scanpy's
own definition).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pl._palettes import resolve_cmap
from sclr.pl._utils import (
    _finalize_ax,
    get_obs_column,
    truncate_labels,
)

__all__ = ["region_marker_grid"]


ColorBy = Literal["delta_pi", "mean_psi", "logfoldchange"]
SizeMetric = Literal["neg_log_p", "significance", "constant"]


def region_marker_grid(
    ldata: LongData,
    *,
    key: str = "region_isoform_marker",
    modality: str = "transcript",
    region_key: Optional[str] = None,
    top_k: int = 5,
    color_by: ColorBy = "delta_pi",
    size_metric: SizeMetric = "neg_log_p",
    pvalue_col: str = "p_adj",
    significance_thresh: float = 0.05,
    effect_thresh: float = 0.1,
    aggregate_pairs: Literal["best", "first", "mean"] = "best",
    cmap: str = "RdBu_r",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    psi_layer: Optional[str] = None,
    label_with: Literal["isoform_id", "gene_name", "gene_id"] = "gene_name",
    region_order: Optional[Sequence[str]] = None,
    isoform_order: Optional[Sequence[str]] = None,
    transpose: bool = False,
    max_dot_size: float = 240.0,
    min_dot_size: float = 8.0,
    edge_color: str = "black",
    edge_width: float = 0.25,
    show_significance_outline: bool = True,
    significance_outline_color: str = "black",
    significance_outline_width: float = 0.7,
    size_legend_quantiles: Sequence[float] = (0.25, 0.5, 0.9),
    colorbar: bool = True,
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Optional[Axes]:
    """Region × top-isoform dotplot driven by :func:`sclr.tl.region_isoform_marker`.

    Parameters
    ----------
    ldata
        Container; reads either ``ldata.mod['gene'].uns[key]`` (DIE mode) or
        ``ldata.mod[modality].uns[key]`` (scanpy mode), in that order.
    key
        Key used in :func:`sclr.tl.region_isoform_marker`; default
        ``"region_isoform_marker"``.
    modality
        Isoform-bearing modality (default ``"transcript"``). Used for
        scanpy-mode payload lookup and for ``color_by="mean_psi"``.
    region_key
        ``ldata.mod['gene'].obs`` column carrying region labels. Required for
        ``color_by="mean_psi"`` so per-region mean PSI can be computed
        from the modality directly; for other ``color_by`` modes
        the region label comes from the result table (``group_a``).
    top_k
        Number of top markers per region. Their union spans the
        column axis (or row axis when ``transpose=True``).
    color_by
        Cell colour: ``"delta_pi"`` (DIE), ``"logfoldchange"`` (scanpy),
        or ``"mean_psi"`` (computed directly from the modality —
        ignored by the result table's signed direction; always
        non-negative on ``[0, 1]``).
    size_metric
        Cell size: ``"neg_log_p"`` (default — ``-log10(pvalue_col)``,
        clipped at floats above 0), ``"significance"`` (binary: 0 / 1
        based on ``significance_thresh`` & ``effect_thresh``),
        ``"constant"`` (every present cell is the same size).
    pvalue_col
        Column carrying the (possibly adjusted) p-value used by
        ``size_metric="neg_log_p"`` and ``significance_thresh``. Default
        ``"p_adj"`` matches the DIE result table; for the scanpy payload
        path pass ``"pvals_adj"`` (or ``"pvals"`` for unadjusted) — the
        scanpy ``rank_genes_groups`` convention.
    significance_thresh
        ``p_adj`` cutoff used by ``size_metric="significance"`` AND by
        the optional ``show_significance_outline`` ring.
    effect_thresh
        ``|effect|`` cutoff complementing ``significance_thresh``.
    aggregate_pairs
        DIE-mode only. For each gene & region (= ``group_a``), the
        result table can have multiple rows (one per partner
        ``group_b``). This setting picks which row drives the plotted
        cell:

        - ``"best"`` (default) — the row with the smallest
          ``pvalue_col`` (most-significant comparison).
        - ``"first"`` — the first row by index order.
        - ``"mean"`` — the row count is preserved; ``pvalue_col``
          takes the minimum, ``color_by`` takes the mean of effect
          values across rows (sign preserved).
    cmap
        Diverging colormap for ``"delta_pi"`` / ``"logfoldchange"``;
        sequential for ``"mean_psi"``. Default ``"RdBu_r"``. For
        ``"mean_psi"`` you may want ``"viridis"`` — pass it via this
        kwarg.
    vmin, vmax
        Colour scale bounds. Default — symmetric around 0 for
        ``"delta_pi"`` / ``"logfoldchange"`` (``±max(|values|)``);
        ``(0, 1)`` for ``"mean_psi"``.
    psi_layer
        Modality layer to use when ``color_by="mean_psi"``. ``None``
        reads ``.X``; ``"proportion"`` is the natural choice when
        ``pp.normalize_proportion`` has been run.
    label_with
        How to label isoform columns. ``"isoform_id"`` is the raw
        modality var name; ``"gene_name"`` uses
        ``ldata.mod['gene'].var["gene_name"]`` (falling back to ``gene_id``);
        ``"gene_id"`` uses the gene id verbatim.
    region_order, isoform_order
        Override the auto-derived order. Must be permutations of the
        present regions / isoforms.
    transpose
        Flip rows and columns. By default rows=regions, cols=isoforms;
        with ``transpose=True`` rows=isoforms, cols=regions — useful
        when the isoform list is short and regions are many.
    max_dot_size, min_dot_size
        Size scaling for the area-encoding. Cells whose
        ``size_metric`` value is ``0`` are drawn at ``min_dot_size``
        (still visible but small); ``-inf`` / ``NaN`` cells are not
        drawn at all.
    edge_color, edge_width
        Dot outline.
    show_significance_outline
        When True, dots whose row passes ``significance_thresh`` AND
        ``effect_thresh`` get a thicker outline.
    significance_outline_color, significance_outline_width
        Outline tuning.
    size_legend_quantiles
        Three (or more) quantiles in (0, 1] used to populate the size
        legend. Defaults give "small / medium / large" markers.
    colorbar
        Attach a colorbar.
    title
        Override default title.
    figsize
        Auto-derived when ``None``.
    ax, show, save
        Standard scanpy-style finalize hooks.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when ``show=True`` (the default); pass ``show=False``
        to keep it and go on working on the figure.

    Raises
    ------
    ValueError
        Result payload not found in either location; payload shape
        unrecognised; ``color_by="mean_psi"`` but ``region_key`` is
        missing; transposed axis order mismatched, etc.
    """
    if color_by not in ("delta_pi", "mean_psi", "logfoldchange"):
        raise ValueError(
            f"pl.region_marker_grid: color_by={color_by!r}; expected "
            "'delta_pi', 'mean_psi', or 'logfoldchange'."
        )
    if size_metric not in ("neg_log_p", "significance", "constant"):
        raise ValueError(
            f"pl.region_marker_grid: size_metric={size_metric!r}; expected "
            "'neg_log_p', 'significance', or 'constant'."
        )
    if aggregate_pairs not in ("best", "first", "mean"):
        raise ValueError(
            f"pl.region_marker_grid: aggregate_pairs={aggregate_pairs!r}."
        )
    if top_k < 1:
        raise ValueError(
            f"pl.region_marker_grid: top_k must be ≥ 1; got {top_k}."
        )

    cell_table, source_label = _resolve_payload(
        ldata, key=key, modality=modality,
        pvalue_col=pvalue_col,
        color_by=color_by,
        aggregate_pairs=aggregate_pairs,
    )
    # cell_table columns: region, isoform_id, effect, pvalue, n_reads (optional)

    regions_present = list(cell_table["region"].unique())
    selected = _select_top_per_region(
        cell_table, top_k=top_k, pvalue_col="pvalue",
    )
    region_labels = _resolve_axis_order(
        regions_present, region_order, axis="region",
    )
    isoform_ids = _resolve_axis_order(
        list(pd.unique(selected["isoform_id"])),
        isoform_order, axis="isoform",
    )

    # Build per-(region, isoform) effect & pvalue matrices.
    eff_matrix, pval_matrix = _pivot_metrics(
        cell_table, region_labels=region_labels, isoform_ids=isoform_ids,
    )

    if color_by == "mean_psi":
        eff_matrix = _compute_mean_psi_matrix(
            ldata=ldata, modality=modality,
            region_key=region_key,
            region_labels=region_labels, isoform_ids=isoform_ids,
            psi_layer=psi_layer,
        )

    # Sizing
    size_matrix = _size_matrix(
        pvalue_matrix=pval_matrix, effect_matrix=eff_matrix,
        size_metric=size_metric,
        significance_thresh=significance_thresh,
        effect_thresh=effect_thresh,
        min_dot_size=min_dot_size, max_dot_size=max_dot_size,
    )

    # Significance flags
    sig_matrix = (
        (pval_matrix < significance_thresh)
        & (np.abs(eff_matrix) >= effect_thresh)
    )

    # Optionally transpose for the axis swap
    if transpose:
        eff_matrix = eff_matrix.T
        size_matrix = size_matrix.T
        sig_matrix = sig_matrix.T
        row_labels, col_labels = isoform_ids, region_labels
        row_axis_name, col_axis_name = "isoform", "region"
    else:
        row_labels, col_labels = region_labels, isoform_ids
        row_axis_name, col_axis_name = "region", "isoform"

    # Column display labels for isoforms
    if isoform_ids and not transpose:
        col_display = _isoform_labels(
            ldata, isoform_ids,
            modality=modality, label_with=label_with,
        )
    elif isoform_ids and transpose:
        row_display = _isoform_labels(
            ldata, isoform_ids,
            modality=modality, label_with=label_with,
        )
        col_display = list(region_labels)
    else:
        col_display = list(col_labels)
    if not transpose:
        row_display = list(region_labels)

    # Colour normalisation
    norm, cmap_obj = _build_norm(
        eff_matrix, color_by=color_by, vmin=vmin, vmax=vmax, cmap=cmap,
    )

    # Figure
    if ax is None:
        if figsize is None:
            figsize = (
                max(4.0, 0.40 * len(col_labels) + 2.2),
                max(2.6, 0.40 * len(row_labels) + 1.3),
            )
        _, ax = plt.subplots(figsize=figsize)

    ys, xs = np.indices(eff_matrix.shape)
    visible = (size_matrix > 0) & np.isfinite(eff_matrix)
    if not visible.any():
        ax.text(
            0.5, 0.5, "(no marker dots to draw)",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=7, color="gray",
        )
        ax.set_axis_off()
        return _finalize_ax(ax, show=show, save=save)

    colors = cmap_obj(norm(eff_matrix[visible]))
    edge_colors = np.full(int(visible.sum()), edge_color, dtype=object)
    edge_widths = np.full(int(visible.sum()), edge_width, dtype=float)
    if show_significance_outline:
        flat_sig = sig_matrix[visible]
        edge_colors[flat_sig] = significance_outline_color
        edge_widths[flat_sig] = significance_outline_width

    ax.scatter(
        xs[visible], ys[visible],
        s=size_matrix[visible],
        c=colors,
        edgecolor=edge_colors,
        linewidths=edge_widths,
    )

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(
        truncate_labels(col_display, max_len=28),
        rotation=45, ha="right",
    )
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(
        truncate_labels(row_display, max_len=28),
    )
    ax.invert_yaxis()
    ax.set_xlim(-0.5, len(col_labels) - 0.5)
    ax.set_ylim(len(row_labels) - 0.5, -0.5)
    ax.set_xlabel(col_axis_name)
    ax.set_ylabel(row_axis_name)
    ax.set_title(title or _default_title(source_label, color_by))

    if colorbar:
        sm = ScalarMappable(cmap=cmap_obj, norm=norm)
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label(_colorbar_label(color_by), fontsize=7)
        cbar.ax.tick_params(labelsize=6.5)

    _add_size_legend(
        ax=ax,
        size_matrix=size_matrix,
        size_metric=size_metric,
        pvalue_thresh=significance_thresh,
        size_quantiles=size_legend_quantiles,
    )

    ax.figure.tight_layout()
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Payload routing
# ---------------------------------------------------------------------------


def _resolve_payload(
    ldata: LongData,
    *,
    key: str,
    modality: str,
    pvalue_col: str,
    color_by: ColorBy,
    aggregate_pairs: Literal["best", "first", "mean"],
) -> tuple[pd.DataFrame, str]:
    """Return ``(long-form (region, isoform_id, effect, pvalue) table, source label)``.

    Looks for the DIE payload at ``ldata.mod['gene'].uns[key]`` first; falls
    back to scanpy's ``rank_genes_groups`` payload at
    ``ldata.mod[modality].uns[key]``.
    """
    if key in gene_modality(ldata).uns:
        payload = gene_modality(ldata).uns[key]
        if isinstance(payload, Mapping) and "results" in payload:
            df = payload["results"]
            if not isinstance(df, pd.DataFrame):
                raise ValueError(
                    f"pl.region_marker_grid: ldata.mod['gene'].uns[{key!r}]"
                    f"['results'] must be a DataFrame, got "
                    f"{type(df).__name__}."
                )
            return _die_payload_to_long(
                df, color_by=color_by, pvalue_col=pvalue_col,
                aggregate_pairs=aggregate_pairs,
            ), "DIE"
    if modality in ldata.mod and key in ldata.mod[modality].uns:
        payload = ldata.mod[modality].uns[key]
        if isinstance(payload, Mapping):
            return _scanpy_payload_to_long(
                payload, color_by=color_by, pvalue_col=pvalue_col,
            ), "scanpy"
    raise ValueError(
        f"pl.region_marker_grid: no result payload found at "
        f"ldata.mod['gene'].uns[{key!r}] (DIE path) nor at "
        f"ldata.mod[{modality!r}].uns[{key!r}] (scanpy path). Run "
        "sclr.tl.region_isoform_marker(...) first."
    )


def _die_payload_to_long(
    df: pd.DataFrame,
    *,
    color_by: ColorBy,
    pvalue_col: str,
    aggregate_pairs: Literal["best", "first", "mean"],
) -> pd.DataFrame:
    """Project the DIE ``(gene, ga, gb)`` table to one row per (region, isoform).

    The result has columns ``region, isoform_id, effect, pvalue,
    n_reads_a`` (n_reads_a is the cell count under the region's leg of
    the comparison; used as a tie-breaker).
    """
    if "delta_pi" not in df.columns and color_by == "delta_pi":
        raise ValueError(
            "pl.region_marker_grid: DIE results lack a 'delta_pi' column; "
            "re-run tl.region_isoform_marker with method='die'."
        )
    if color_by == "logfoldchange":
        raise ValueError(
            "pl.region_marker_grid: color_by='logfoldchange' is the scanpy "
            "mode; the DIE payload uses 'delta_pi'. Pass color_by='delta_pi' "
            "or rerun region_isoform_marker with method='wilcoxon' / 'binom'."
        )
    if pvalue_col not in df.columns:
        raise ValueError(
            f"pl.region_marker_grid: pvalue_col={pvalue_col!r} not in DIE "
            f"results. Available: {list(df.columns)[:8]}..."
        )
    if "top_isoform_id" not in df.columns:
        raise ValueError(
            "pl.region_marker_grid: DIE results lack 'top_isoform_id' "
            "(was the table written by an older scLR?)."
        )

    needed = [pvalue_col, "top_isoform_id"]
    if color_by != "mean_psi":
        needed.append("delta_pi" if color_by == "delta_pi" else color_by)
    sub = df.reset_index().rename(
        columns={
            "group_a": "region",
            pvalue_col: "pvalue",
            "delta_pi": "effect_raw",
        }
    )
    if "top_isoform_id" in sub.columns:
        sub = sub.rename(columns={"top_isoform_id": "isoform_id"})

    sub["pvalue"] = sub["pvalue"].astype(float)
    sub["effect_raw"] = sub["effect_raw"].astype(float)

    keep = sub["isoform_id"].notna() & sub["region"].notna()
    sub = sub.loc[keep].copy()
    if sub.empty:
        raise ValueError(
            "pl.region_marker_grid: DIE results contain no rows with a "
            "non-null (region, top_isoform_id)."
        )

    sub = sub.assign(
        _abs_eff=sub["effect_raw"].abs(),
    )
    grouped = sub.groupby(["region", "isoform_id"], dropna=False)
    if aggregate_pairs == "best":
        idx = grouped["pvalue"].idxmin()
        agg = sub.loc[idx, ["region", "isoform_id", "pvalue", "effect_raw"]]
    elif aggregate_pairs == "first":
        agg = grouped.first().reset_index()[
            ["region", "isoform_id", "pvalue", "effect_raw"]
        ]
    else:
        # mean
        eff_mean = grouped["effect_raw"].mean()
        p_min = grouped["pvalue"].min()
        agg = pd.concat([eff_mean, p_min], axis=1).reset_index()
        agg = agg.rename(columns={"effect_raw": "effect_raw"})
    agg = agg.rename(columns={"effect_raw": "effect"})
    agg["region"] = agg["region"].astype(str)
    agg["isoform_id"] = agg["isoform_id"].astype(str)
    return agg[["region", "isoform_id", "effect", "pvalue"]].reset_index(drop=True)


def _scanpy_payload_to_long(
    payload: Mapping,
    *,
    color_by: ColorBy,
    pvalue_col: str,
) -> pd.DataFrame:
    """Flatten scanpy's rank_genes_groups recarray dict to long form.

    ``pvalue_col`` must be a top-level key of the payload (e.g.
    ``"pvals_adj"`` or ``"pvals"``); no silent fallback to a different
    column is performed — picking the right p-value family is a
    user-facing decision.
    """
    names = payload.get("names")
    pvals = payload.get(pvalue_col)
    eff_key = "logfoldchanges" if color_by != "mean_psi" else "scores"
    eff = payload.get(eff_key)
    if names is None or pvals is None or eff is None:
        raise ValueError(
            "pl.region_marker_grid: scanpy payload missing 'names' / "
            f"{pvalue_col!r} / {eff_key!r}. Got keys: "
            f"{sorted(payload.keys())[:8]}..."
        )
    # Each is a structured ndarray with one column per group.
    columns = list(names.dtype.names)
    rows: list[dict] = []
    for region in columns:
        n_iso = len(names[region])
        for i in range(n_iso):
            isoform_id = names[region][i]
            if isoform_id is None or (
                isinstance(isoform_id, float) and np.isnan(isoform_id)
            ):
                continue
            rows.append({
                "region": str(region),
                "isoform_id": str(isoform_id),
                "effect": float(eff[region][i]),
                "pvalue": float(pvals[region][i]),
            })
    if not rows:
        raise ValueError(
            "pl.region_marker_grid: scanpy payload yielded no usable rows."
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Selection + pivot
# ---------------------------------------------------------------------------


def _select_top_per_region(
    long_df: pd.DataFrame, *, top_k: int, pvalue_col: str,
) -> pd.DataFrame:
    """Top-K rows per region sorted by ``pvalue`` ascending, ``|effect|`` desc."""
    df = long_df.assign(_abs_eff=long_df["effect"].abs())
    df = df.sort_values(
        by=[pvalue_col, "_abs_eff"], ascending=[True, False],
    )
    selected = df.groupby("region", sort=False).head(top_k)
    return selected.drop(columns=["_abs_eff"]).reset_index(drop=True)


def _pivot_metrics(
    long_df: pd.DataFrame,
    *,
    region_labels: list[str],
    isoform_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(effect_matrix, pvalue_matrix)`` in ``(region, isoform)`` order."""
    eff = pd.DataFrame(
        np.nan,
        index=region_labels, columns=isoform_ids, dtype=float,
    )
    pval = pd.DataFrame(
        np.nan,
        index=region_labels, columns=isoform_ids, dtype=float,
    )
    for _, row in long_df.iterrows():
        r = str(row["region"])
        i = str(row["isoform_id"])
        if r in eff.index and i in eff.columns:
            eff.loc[r, i] = float(row["effect"])
            pval.loc[r, i] = float(row["pvalue"])
    return eff.to_numpy(), pval.to_numpy()


def _resolve_axis_order(
    present: list[str],
    user_order: Optional[Sequence[str]],
    *,
    axis: str,
) -> list[str]:
    """Return ``user_order`` filtered to the present labels, or ``present`` itself.

    Raises :class:`ValueError` if ``user_order`` omits any value
    present in the data — the user explicitly requested an order, so a
    silent drop would be misleading.
    """
    if user_order is None:
        return list(present)
    present_set = set(present)
    missing = [v for v in present if v not in user_order]
    if missing:
        raise ValueError(
            f"pl.region_marker_grid: {axis}_order omits {len(missing)} "
            f"present value(s); first few: {missing[:5]!r}."
        )
    return [v for v in user_order if v in present_set]


# ---------------------------------------------------------------------------
# Sizing + colour
# ---------------------------------------------------------------------------


def _size_matrix(
    *,
    pvalue_matrix: np.ndarray,
    effect_matrix: np.ndarray,
    size_metric: SizeMetric,
    significance_thresh: float,
    effect_thresh: float,
    min_dot_size: float,
    max_dot_size: float,
) -> np.ndarray:
    """Map (pvalue, effect) → marker area in points². 0 == not drawn."""
    out = np.zeros_like(pvalue_matrix, dtype=float)
    if size_metric == "constant":
        out[~np.isnan(pvalue_matrix)] = max_dot_size
        return out
    if size_metric == "significance":
        sig = (pvalue_matrix < significance_thresh) & (
            np.abs(effect_matrix) >= effect_thresh
        )
        out[sig] = max_dot_size
        # Make below-threshold but present cells visible-but-small.
        present = ~np.isnan(pvalue_matrix) & ~sig
        out[present] = min_dot_size
        return out
    # neg_log_p
    finite = ~np.isnan(pvalue_matrix) & (pvalue_matrix > 0)
    if not finite.any():
        return out
    vals = np.full_like(pvalue_matrix, np.nan, dtype=float)
    vals[finite] = -np.log10(pvalue_matrix[finite])
    # Cap at a sensible upper bound (200 = p < 10^-200) so a single
    # super-significant cell doesn't squash everything else to zero.
    vals_clip = np.clip(vals, 0.0, 200.0)
    lo, hi = np.nanmin(vals_clip), np.nanmax(vals_clip)
    if hi <= lo + 1e-9:
        out[finite] = max_dot_size
        return out
    frac = (vals_clip - lo) / (hi - lo)
    out[finite] = min_dot_size + frac[finite] * (max_dot_size - min_dot_size)
    return out


def _build_norm(
    eff_matrix: np.ndarray,
    *,
    color_by: ColorBy,
    vmin: Optional[float], vmax: Optional[float],
    cmap: str,
) -> tuple[Normalize, "object"]:
    """Build ``(norm, cmap_obj)`` for the cell colour mapping.

    For signed effects (``"delta_pi"`` / ``"logfoldchange"``) the default
    is a symmetric :class:`TwoSlopeNorm` around 0 (so the colormap mid
    point reads ``effect = 0``); for ``"mean_psi"`` a plain ``[0, 1]``
    :class:`Normalize` is used.
    """
    cmap_obj = resolve_cmap(cmap)
    finite = eff_matrix[np.isfinite(eff_matrix)]
    if color_by == "mean_psi":
        vmin = 0.0 if vmin is None else vmin
        vmax = 1.0 if vmax is None else vmax
        return Normalize(vmin=vmin, vmax=vmax), cmap_obj
    # Diverging — symmetric default
    if finite.size == 0:
        bound = 1.0
    else:
        bound = float(np.nanmax(np.abs(finite)))
        if bound == 0:
            bound = 1.0
    vmin = -bound if vmin is None else vmin
    vmax = bound if vmax is None else vmax
    if vmin < 0 < vmax:
        return TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax), cmap_obj
    return Normalize(vmin=vmin, vmax=vmax), cmap_obj


def _compute_mean_psi_matrix(
    *,
    ldata: LongData,
    modality: str,
    region_key: Optional[str],
    region_labels: list[str],
    isoform_ids: list[str],
    psi_layer: Optional[str],
) -> np.ndarray:
    """Per-(region, isoform) mean PSI of the chosen ``modality``."""
    if region_key is None:
        raise ValueError(
            "pl.region_marker_grid(color_by='mean_psi'): pass region_key= to "
            "tell the function which obs column to group cells by."
        )
    if modality not in ldata.mod:
        raise ValueError(
            f"pl.region_marker_grid: modality {modality!r} not in ldata.mod."
        )
    ad = ldata.mod[modality]
    missing_iso = [i for i in isoform_ids if i not in ad.var_names]
    if missing_iso:
        raise ValueError(
            f"pl.region_marker_grid: {len(missing_iso)} isoforms from the "
            f"result table are not in mod[{modality!r}].var_names; first "
            f"few: {missing_iso[:5]!r}."
        )
    iso_idx = [ad.var_names.get_loc(i) for i in isoform_ids]
    if psi_layer is None:
        X = ad.X
    else:
        if psi_layer not in ad.layers:
            raise ValueError(
                f"pl.region_marker_grid: layer {psi_layer!r} not on "
                f"mod[{modality!r}]. Available: {sorted(ad.layers)}."
            )
        X = ad.layers[psi_layer]
    sub = X[:, iso_idx]
    sub = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
    sub = sub.astype(np.float64, copy=False)
    regions = get_obs_column(ldata, region_key, kwarg_name="region_key").to_numpy()
    out = np.full((len(region_labels), len(isoform_ids)), np.nan, dtype=float)
    for i, r in enumerate(region_labels):
        mask = (regions == r)
        if not mask.any():
            continue
        out[i] = np.nanmean(sub[mask], axis=0)
    return out


# ---------------------------------------------------------------------------
# Labels + legend
# ---------------------------------------------------------------------------


def _isoform_labels(
    ldata: LongData,
    isoform_ids: list[str],
    *,
    modality: str,
    label_with: str,
) -> list[str]:
    """Resolve display labels for ``isoform_ids`` per the ``label_with`` mode.

    Falls back to ``isoform_id`` (and then to ``gene_id``) when the
    requested mapping isn't available — documented behaviour of the
    public ``label_with`` kwarg.
    """
    if label_with == "isoform_id":
        return list(isoform_ids)
    ad = ldata.mod[modality] if modality in ldata.mod else None
    if ad is None or "gene_id" not in ad.var.columns:
        # Cannot resolve to gene_name without gene_id mapping; fall back.
        return list(isoform_ids)
    gene_ids = ad.var.loc[isoform_ids, "gene_id"].astype(str).tolist()
    if label_with == "gene_id":
        return gene_ids
    # gene_name
    gene_ad = gene_modality(ldata)
    if "gene_name" not in gene_ad.var.columns:
        return gene_ids
    out: list[str] = []
    for iso, gid in zip(isoform_ids, gene_ids):
        if gid in gene_ad.var.index and pd.notna(gene_ad.var.loc[gid, "gene_name"]):
            out.append(f"{str(gene_ad.var.loc[gid, 'gene_name'])}:{iso}")
        else:
            out.append(f"{gid}:{iso}")
    return out


def _add_size_legend(
    *,
    ax: Axes,
    size_matrix: np.ndarray,
    size_metric: SizeMetric,
    pvalue_thresh: float,
    size_quantiles: Sequence[float],
) -> None:
    """Attach a sample-size legend showing the dot-area gradient."""
    finite = size_matrix[size_matrix > 0]
    if finite.size == 0:
        return
    if size_metric == "constant":
        return  # No meaningful gradient
    qs = np.quantile(finite, list(size_quantiles))
    handles: list[Line2D] = []
    if size_metric == "neg_log_p":
        labels = [f"≈ {q:.0f} pts²" for q in qs]
    else:
        labels = ["below cutoff", "at cutoff", "above cutoff"][:len(qs)]
    for s, lab in zip(qs, labels):
        handles.append(Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor="lightgray", markeredgecolor="black",
            markersize=np.sqrt(s), label=lab,
        ))
    title = (
        "−log10(p) (relative size)"
        if size_metric == "neg_log_p"
        else f"significance (p < {pvalue_thresh:g})"
    )
    ax.legend(
        handles=handles, title=title, fontsize=6.5,
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        frameon=False,
    )


def _default_title(source: str, color_by: ColorBy) -> str:
    """Auto title of the form ``"Region marker grid (<source> · colour: <pretty>)"``."""
    nice = {
        "delta_pi": "Δπ",
        "mean_psi": "mean PSI",
        "logfoldchange": "log fold-change",
    }[color_by]
    return f"Region marker grid ({source} · colour: {nice})"


def _colorbar_label(color_by: ColorBy) -> str:
    """Pretty colorbar label for the chosen ``color_by`` quantity."""
    return {
        "delta_pi": "Δπ",
        "mean_psi": "mean PSI within gene",
        "logfoldchange": "log2 fold change",
    }[color_by]
