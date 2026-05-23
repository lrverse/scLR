"""Per-gene heatmap of within-molecule splicing-event coupling.

Companion plot for :func:`sclr.bam.intra_read_coupling`. Reads the
addon §2.7 payload from ``ldata.uns[key]`` (default key
``"intra_read_coupling"``) and renders, for one ``gene_id``, the
event × event matrix of one of:

  - ``"phi"``       — Matthews correlation coefficient ∈ [-1, +1]
                      (default; diverging colormap centred at 0)
  - ``"log_or"``    — log odds ratio (uncentred, ±∞ on degenerate
                      tables → clipped to a finite display range)
  - ``"mi"``        — mutual information in bits (≥ 0)

Significance overlay (asterisks) is drawn on cells with ``p_adj``
below ``sig_threshold``.

Optional **read-level raster** below the heatmap: for the same gene
walk the BAM(s) once more and emit a (molecules × events) binary
heatmap, rows clustered by event-vector hamming distance — this is
the canonical "splicing haplotype" figure that makes intra-molecule
co-splicing visible at a glance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.pl._utils import _finalize_ax, _finalize_fig


__all__ = ["intra_read_coupling_heatmap"]


_VALUE_TO_LABEL = {
    "phi": "phi (Matthews correlation)",
    "log_or": "log odds ratio",
    "mi": "mutual information (bits)",
}
_VALUE_TO_COLUMN = {
    "phi": "phi",
    "log_or": "log_odds_ratio",
    "mi": "mutual_information",
}


def intra_read_coupling_heatmap(
    ldata: LongData,
    gene_id: str,
    *,
    key: str = "intra_read_coupling",
    value: Literal["phi", "log_or", "mi"] = "phi",
    sig_threshold: float = 0.05,
    annotate: bool = True,
    cmap_diverging: str = "RdBu_r",
    cmap_sequential: str = "viridis",
    log_or_clip: float = 5.0,
    show_read_raster: bool = False,
    bam_paths: Optional[
        "str | Path | dict[str, str | Path] | Iterable[str | Path]"
    ] = None,
    max_reads_in_raster: int = 200,
    figsize: Optional[tuple[float, float]] = None,
    ax: Optional[Axes] = None,
    show: bool = True,
    save: Union[str, Path, None] = None,
) -> Union[Axes, Figure]:
    """Render the per-gene intra-read coupling heatmap.

    Parameters
    ----------
    ldata
        :class:`LongData` whose ``uns[key]`` carries the payload written
        by :func:`sclr.bam.intra_read_coupling`.
    gene_id
        Gene to plot. Must appear in the result table's ``gene_id``
        index level; raises if absent.
    key
        ``ldata.uns`` key under which the coupling payload was written.
    value
        Which per-pair statistic to colour:

        - ``"phi"`` (default): Matthews correlation, diverging colormap
          centred at 0.
        - ``"log_or"``: log odds ratio, diverging colormap; ``±inf`` is
          clipped to ``±log_or_clip`` for display.
        - ``"mi"``: mutual information in bits, sequential colormap
          (≥ 0). Requires the payload to carry the ``mutual_information``
          column (i.e. ``compute_mi=True`` at compute time).
    sig_threshold
        ``p_adj`` cutoff for the significance overlay (asterisk on the
        cell). Set to ``None`` to skip overlay.
    annotate
        When True (default), write the numeric value inside each cell.
    cmap_diverging, cmap_sequential
        Matplotlib colormap names. ``cmap_diverging`` is used for
        ``phi`` / ``log_or``; ``cmap_sequential`` for ``mi``.
    log_or_clip
        Clip ``±inf`` log-odds-ratio cells to ``±log_or_clip`` for
        rendering. Default 5.0.
    show_read_raster
        When True, also render the (molecules × events) binary
        evidence raster below the heatmap. Requires ``bam_paths``.
    bam_paths
        BAM file(s) for the read raster. Same shape as
        :func:`sclr.bam.intra_read_coupling`'s ``bam_paths``. Ignored
        when ``show_read_raster=False``.
    max_reads_in_raster
        Cap on rows in the raster (random subsample); avoids unreadable
        thousands-of-rows displays. Default 200.
    figsize, ax, show, save
        Standard scLR plot knobs. When ``show_read_raster=True``, the
        function returns the :class:`~matplotlib.figure.Figure` (two
        stacked panels) and ``ax=`` is ignored.

    Returns
    -------
    matplotlib.axes.Axes or matplotlib.figure.Figure
        Single heatmap → :class:`Axes`; with read raster → :class:`Figure`.

    Raises
    ------
    ValidationError
        ``key`` not in ``ldata.uns``; ``gene_id`` absent; ``value`` not
        supported; raster requested without ``bam_paths``; ``value="mi"``
        but the payload has no ``mutual_information`` column.
    """
    if value not in _VALUE_TO_COLUMN:
        raise ValidationError(
            f"intra_read_coupling_heatmap: value={value!r}; expected one "
            f"of {sorted(_VALUE_TO_COLUMN)}."
        )

    payload = ldata.uns.get(key)
    if payload is None:
        raise ValidationError(
            f"intra_read_coupling_heatmap: ldata.uns[{key!r}] not found. "
            f"Run `sclr.bam.intra_read_coupling(ldata, bam_paths=...)` first."
        )

    df = _extract_results_table(payload)
    if "gene_id" not in (df.index.names or []):
        raise ValidationError(
            f"intra_read_coupling_heatmap: results table index has names "
            f"{df.index.names!r}; expected at least a 'gene_id' level."
        )

    try:
        gene_block = df.xs(gene_id, level="gene_id", drop_level=False)
    except KeyError:
        sample = list(dict.fromkeys(df.index.get_level_values("gene_id")))[:5]
        raise ValidationError(
            f"intra_read_coupling_heatmap: gene_id {gene_id!r} not in "
            f"results (sample available: {sample!r})."
        )

    val_col = _VALUE_TO_COLUMN[value]
    if val_col not in gene_block.columns:
        raise ValidationError(
            f"intra_read_coupling_heatmap: column {val_col!r} not in "
            f"results table (have: {list(gene_block.columns)!r}). For "
            f"value='mi', re-run intra_read_coupling with compute_mi=True."
        )

    matrix, events, p_adj_matrix = _gene_block_to_matrix(
        gene_block, val_col=val_col, log_or_clip=log_or_clip,
        value_kind=value,
    )

    if show_read_raster:
        if bam_paths is None:
            raise ValidationError(
                "intra_read_coupling_heatmap: show_read_raster=True "
                "requires bam_paths=."
            )
        return _render_with_raster(
            ldata=ldata, gene_id=gene_id, matrix=matrix, events=events,
            p_adj_matrix=p_adj_matrix, payload=payload,
            value=value, val_col=val_col, sig_threshold=sig_threshold,
            annotate=annotate, cmap_diverging=cmap_diverging,
            cmap_sequential=cmap_sequential,
            bam_paths=bam_paths,
            max_reads_in_raster=max_reads_in_raster,
            figsize=figsize, show=show, save=save,
        )

    if ax is None:
        n = len(events)
        if figsize is None:
            figsize = (max(3.0, 0.6 * n + 2), max(2.5, 0.5 * n + 1.5))
        _, ax = plt.subplots(figsize=figsize)

    _draw_heatmap(
        ax, matrix, events, p_adj_matrix,
        value=value, val_col=val_col,
        annotate=annotate, sig_threshold=sig_threshold,
        cmap_diverging=cmap_diverging, cmap_sequential=cmap_sequential,
    )
    ax.set_title(f"Intra-read coupling — {gene_id}")
    return _finalize_ax(ax, show=show, save=save)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _extract_results_table(payload) -> pd.DataFrame:
    """Pull a results DataFrame from the §2.7 payload structure."""
    if isinstance(payload, pd.DataFrame):
        return payload
    if not isinstance(payload, dict):
        raise ValidationError(
            f"intra_read_coupling_heatmap: ldata.uns payload has type "
            f"{type(payload).__name__}; expected dict or DataFrame."
        )
    # Prefer payload['results'] (top-level handle), then payload['tables']['results'].
    if "results" in payload and isinstance(payload["results"], pd.DataFrame):
        return payload["results"]
    tables = payload.get("tables", {})
    if isinstance(tables, dict) and isinstance(tables.get("results"), pd.DataFrame):
        return tables["results"]
    raise ValidationError(
        "intra_read_coupling_heatmap: payload has no 'results' DataFrame."
    )


def _gene_block_to_matrix(
    gene_block: pd.DataFrame,
    *,
    val_col: str,
    log_or_clip: float,
    value_kind: str,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Reshape long-form per-pair rows → symmetric N×N matrix.

    Returns (matrix, event_ids, p_adj_matrix). ``p_adj_matrix`` is NaN
    where no test was run for that pair (sub-threshold n_observed).
    """
    # Collect unique event IDs from the index (event_i + event_j).
    eis = gene_block.index.get_level_values("event_i").astype(str)
    ejs = gene_block.index.get_level_values("event_j").astype(str)
    events = sorted(set(eis) | set(ejs))
    n = len(events)
    idx = {e: k for k, e in enumerate(events)}

    matrix = np.full((n, n), np.nan, dtype=np.float64)
    p_adj_m = np.full((n, n), np.nan, dtype=np.float64)
    for (_, i_ev, j_ev), row in gene_block.iterrows():
        ki = idx[str(i_ev)]
        kj = idx[str(j_ev)]
        v = row[val_col]
        if value_kind == "log_or":
            if not np.isfinite(v):
                v = float(np.sign(v) * log_or_clip) if v != 0 else 0.0
            else:
                v = float(np.clip(v, -log_or_clip, log_or_clip))
        matrix[ki, kj] = v
        matrix[kj, ki] = v
        if "p_adj" in row.index:
            p = float(row["p_adj"])
            p_adj_m[ki, kj] = p
            p_adj_m[kj, ki] = p

    # Diagonal: 1 for phi, 0 for log_or / mi (a feature compared with
    # itself trivially has phi = 1, OR = inf, MI = entropy of feature —
    # we just leave NaN on the diagonal to keep the colour scale honest).
    return matrix, events, p_adj_m


def _draw_heatmap(
    ax: Axes,
    matrix: np.ndarray,
    events: list[str],
    p_adj_matrix: np.ndarray,
    *,
    value: str,
    val_col: str,
    annotate: bool,
    sig_threshold: Optional[float],
    cmap_diverging: str,
    cmap_sequential: str,
) -> None:
    n = len(events)
    if value == "mi":
        cmap = cmap_sequential
        finite = matrix[np.isfinite(matrix)]
        vmax = float(finite.max()) if finite.size else 1.0
        vmin = 0.0
    else:  # phi / log_or — diverging at 0
        cmap = cmap_diverging
        finite = matrix[np.isfinite(matrix)]
        m = float(np.nanmax(np.abs(finite))) if finite.size else 1.0
        vmin, vmax = -m, m

    # Render. NaN cells are left as the axes background (no patch).
    im = ax.imshow(
        matrix, cmap=cmap, vmin=vmin, vmax=vmax,
        interpolation="nearest", aspect="equal",
    )
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label(_VALUE_TO_LABEL[value])

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(_short_event_labels(events), rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(_short_event_labels(events), fontsize=7)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Annotate cells with value + significance asterisks.
    if annotate or sig_threshold is not None:
        for i in range(n):
            for j in range(n):
                if i == j or not np.isfinite(matrix[i, j]):
                    continue
                txt_parts: list[str] = []
                if annotate:
                    txt_parts.append(f"{matrix[i, j]:.2f}")
                if (
                    sig_threshold is not None
                    and np.isfinite(p_adj_matrix[i, j])
                    and p_adj_matrix[i, j] < sig_threshold
                ):
                    txt_parts.append("*")
                if not txt_parts:
                    continue
                # Pick text colour by background luminance.
                bg = im.cmap(im.norm(matrix[i, j]))
                lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
                color = "white" if lum < 0.5 else "black"
                ax.text(
                    j, i, " ".join(txt_parts),
                    ha="center", va="center", fontsize=6.5, color=color,
                )


def _short_event_labels(events: list[str]) -> list[str]:
    """Strip the gene_id prefix for compact axis labels.

    SUPPA2 event IDs have shape ``<gene_id>;TYPE:<chrom>:<coords>:<strand>``.
    Keep ``TYPE:<short_coords>`` for display.
    """
    out = []
    for e in events:
        s = e.split(";", 1)[-1] if ";" in e else e
        # Type + first coord cluster is plenty for in-figure labelling.
        parts = s.split(":")
        if len(parts) >= 3:
            short = ":".join([parts[0], parts[2]])  # TYPE:<first-span>
        else:
            short = s
        if len(short) > 28:
            short = short[:26] + "…"
        out.append(short)
    return out


# ---------------------------------------------------------------------------
# Read raster (optional)
# ---------------------------------------------------------------------------


def _render_with_raster(
    *,
    ldata: LongData,
    gene_id: str,
    matrix: np.ndarray,
    events: list[str],
    p_adj_matrix: np.ndarray,
    payload: dict,
    value: str,
    val_col: str,
    sig_threshold: Optional[float],
    annotate: bool,
    cmap_diverging: str,
    cmap_sequential: str,
    bam_paths,
    max_reads_in_raster: int,
    figsize: Optional[tuple[float, float]],
    show: bool,
    save: Union[str, Path, None],
) -> Figure:
    raster, raster_event_ids = _collect_read_raster(
        ldata=ldata, gene_id=gene_id, events=events,
        bam_paths=bam_paths, payload_params=payload.get("params", {}),
    )
    # Subsample rows for readability.
    if raster.shape[0] > max_reads_in_raster:
        rng = np.random.default_rng(0)
        keep = rng.choice(raster.shape[0], size=max_reads_in_raster, replace=False)
        raster = raster[np.sort(keep)]

    # Cluster rows by event-vector hamming distance for a clean look.
    if raster.shape[0] >= 2 and raster.shape[1] >= 2:
        raster = _hamming_order_rows(raster)

    if figsize is None:
        n = len(events)
        figsize = (
            max(4.0, 0.6 * n + 2),
            max(4.0, 0.5 * n + 1.5) + 2.5,
        )
    fig, (ax_h, ax_r) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [max(2.5, 0.5 * len(events) + 0.5), 3.0]},
    )

    _draw_heatmap(
        ax_h, matrix, events, p_adj_matrix,
        value=value, val_col=val_col,
        annotate=annotate, sig_threshold=sig_threshold,
        cmap_diverging=cmap_diverging, cmap_sequential=cmap_sequential,
    )
    ax_h.set_title(f"Intra-read coupling — {gene_id}")

    _draw_raster(ax_r, raster, raster_event_ids)
    fig.tight_layout()
    return _finalize_fig(fig, show=show, save=save)


def _draw_raster(ax: Axes, raster: np.ndarray, event_ids: list[str]) -> None:
    """Render the (molecules × events) raster.

    Color code: NaN → light grey, 0 (exclusion) → blue, 1 (inclusion) → red.
    """
    n_rows, n_cols = raster.shape
    # Map: NaN -> 0.5, excl -> 0.0, incl -> 1.0
    display = np.where(np.isnan(raster), 0.5, raster.astype(float))
    cmap = plt.get_cmap("coolwarm")
    ax.imshow(
        display, cmap=cmap, vmin=0.0, vmax=1.0,
        interpolation="nearest", aspect="auto",
    )
    # Grey-mask the NaN cells for visual disambiguation
    nan_mask = np.isnan(raster)
    if nan_mask.any():
        grey_layer = np.full((n_rows, n_cols, 4), 0.0)
        grey_layer[..., :3] = 0.85
        grey_layer[..., 3] = nan_mask.astype(float)
        ax.imshow(grey_layer, interpolation="nearest", aspect="auto")
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(_short_event_labels(event_ids), rotation=45, ha="right", fontsize=7)
    ax.set_yticks([])
    ax.set_ylabel(f"{n_rows} molecules")
    ax.set_xlabel("Event")
    ax.set_title("Per-molecule event vector (red=incl, blue=excl, grey=NA)")


def _hamming_order_rows(raster: np.ndarray) -> np.ndarray:
    """Sort rows by event-vector hamming distance (lexicographic on
    inclusion pattern, NaN treated as 2). Cheap, deterministic, and
    enough to make the patches visible without scipy.cluster."""
    # Map NaN → 2 so sort keeps observed rows together by 1/0 pattern.
    # Cast to int via an intermediate float copy with NaN→2 substitution;
    # casting NaN→int directly raises a RuntimeWarning.
    filled = np.where(np.isnan(raster), 2.0, raster).astype(np.int64)
    # lexsort wants keys ordered from last to first column.
    order = np.lexsort(filled.T[::-1])
    return raster[order]


def _collect_read_raster(
    *,
    ldata: LongData,
    gene_id: str,
    events: list[str],
    bam_paths,
    payload_params: dict,
) -> tuple[np.ndarray, list[str]]:
    """Re-walk the BAM(s) for one gene only to collect the per-molecule
    event vector.

    Re-uses the same intent and filters as
    :func:`sclr.bam.intra_read_coupling`; values are encoded as
    1.0 (inclusion), 0.0 (exclusion), or NaN (not observable /
    conflicting). Returns ``(matrix, event_id_order)``.
    """
    from sclr.bam.intra_read_coupling import (
        _STATUS_CONFLICT, _STATUS_EXCL, _STATUS_INCL, _STATUS_NA,
        _build_event_specs, _coerce_bam_paths, _score_event,
    )
    from sclr.bam._bc import build_bam_bc_to_cell
    from sclr.bam._io import open_bam
    from sclr.bam.junction import _iter_introns

    cat = ldata.catalog
    if cat.events is None:
        raise ValidationError(
            "intra_read_coupling_heatmap: catalog has no events table."
        )
    events_sub = cat.events.loc[cat.events.index.isin(events)]
    # Preserve the same event order as the heatmap (so columns match).
    events_sub = events_sub.reindex(events)

    coord_to_jid = {
        (str(c), int(s), int(e)): str(jid)
        for jid, c, s, e in zip(
            cat.junctions.index.astype(str),
            cat.junctions["chrom"], cat.junctions["start"], cat.junctions["end"],
        )
    }

    chrom_user = str(cat.genes.loc[gene_id, "chrom"])
    gene_start_1b = int(cat.genes.loc[gene_id, "start"])
    gene_end_1b = int(cat.genes.loc[gene_id, "end"])

    cb_tag = payload_params.get("cb_tag", "CB")
    ub_tag = payload_params.get("ub_tag", "UB")
    bc_strip_regex = payload_params.get("bc_strip_regex", r"-\d+$")
    min_mapq = int(payload_params.get("min_mapq", 0))
    min_intron_size = int(payload_params.get("min_intron_size", 30))

    bam_bc_to_cell = build_bam_bc_to_cell(
        list(ldata.gene.obs_names), strip_regex=bc_strip_regex,
    )

    paths = _coerce_bam_paths(bam_paths)
    rows: list[np.ndarray] = []
    for bam_path in paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            bam_chrom = bh.chrom_map({chrom_user}).get(chrom_user)
            if bam_chrom is None:
                continue
            specs = _build_event_specs(events_sub, chrom_user, coord_to_jid)
            seen_umi: set[tuple[str, str]] = set()
            af = bh.af
            for read in af.fetch(
                bam_chrom, max(0, gene_start_1b - 1), gene_end_1b,
            ):
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    continue
                if read.mapping_quality < min_mapq:
                    continue
                try:
                    bc_raw = read.get_tag(cb_tag)
                except KeyError:
                    continue
                cell = bam_bc_to_cell.get(bc_raw)
                if cell is None:
                    continue
                try:
                    umi = read.get_tag(ub_tag)
                except KeyError:
                    umi = ""
                if umi:
                    key = (cell, umi)
                    if key in seen_umi:
                        continue
                    seen_umi.add(key)

                read_introns_1b: set[tuple[int, int]] = set()
                for s_0b, e_0b_excl, _ in _iter_introns(read, min_intron_size):
                    read_introns_1b.add((s_0b + 1, e_0b_excl))
                blocks = read.get_blocks() or []

                vec = np.full(len(specs), np.nan, dtype=np.float64)
                for k, spec in enumerate(specs):
                    s = _score_event(spec, read_introns_1b, blocks)
                    if s == _STATUS_INCL:
                        vec[k] = 1.0
                    elif s == _STATUS_EXCL:
                        vec[k] = 0.0
                    # NA / CONFLICT → stays NaN
                if np.any(~np.isnan(vec)):
                    rows.append(vec)

    if not rows:
        return np.zeros((0, len(events)), dtype=np.float64), events
    return np.vstack(rows), events
