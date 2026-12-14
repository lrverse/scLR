"""Allele-stratified mirrored genome browser and genome-wide allelic-imbalance profile."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import ggplot2_py as gg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ggtracks import (
    PUB_BASE_SIZE,
    GenomicMapper,
    Track,
    geom_coverage,
    geom_junction,
    plot_tracks,
)
from lrdata import LongData

from sclr._resolvers import read_uns_payload, resolve_obs_groups
from sclr.bam._variants import parse_single_variant, resolve_gene_locus
from sclr.bam.molecules import extract_molecules
from sclr.pl._coords import mapper_from_gene
from sclr.pl._utils import _finalize, ordered_categories
from sclr.pl.browser import _gene_model_track
from sclr.tl.allelic import _chrom_sort_key, _group_allele_sums, _require_allele_modality

__all__ = ["allelic_browser", "allelic_imbalance"]


def _parse_mol_blocks(series: pd.Series) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = []
    for item in series:
        if isinstance(item, list):
            out.append([(int(a), int(b)) for a, b in item])
        elif isinstance(item, str) and item:
            out.append([tuple(int(v) for v in part.split("-")) for part in item.split(";")])
        else:
            out.append([])
    return out


def _depth_array(blocks_list: list[list[tuple[int, int]]], lo: int, hi: int) -> np.ndarray:
    span = hi - lo + 1
    if span <= 0:
        return np.zeros(1, dtype=float)
    diff = np.zeros(span + 1, dtype=float)
    for mol in blocks_list:
        for a, b in mol:
            s = max(a, lo)
            e = min(b, hi)
            if s <= e:
                diff[s - lo] += 1.0
                diff[e - lo + 1] -= 1.0
    return np.cumsum(diff)[:-1]


def _coverage_step_df(
    depth: np.ndarray,
    lo: int,
    hi: int,
    *,
    denom: float,
    sign: float,
    track: str,
) -> pd.DataFrame:
    if len(depth) == 0 or float(depth.max()) <= 0.0:
        return pd.DataFrame({"xstart": [float(lo)], "xend": [float(hi + 1)], "y": [0.0], "track": [track]})
    changes = np.flatnonzero(np.diff(depth)) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(depth)]
    vals = sign * (depth[starts] / max(float(denom), 1.0))
    return pd.DataFrame(
        {
            "xstart": (starts + lo).astype(float),
            "xend": (ends + lo).astype(float),
            "y": vals,
            "track": track,
        }
    )


def _arc_df(
    blocks_list: list[list[tuple[int, int]]],
    lo: int,
    hi: int,
    *,
    arcs: Sequence[tuple[int, int]] | None,
    min_junction_reads: int,
    max_arcs: int,
    y_anchor: float,
    track: str,
) -> pd.DataFrame:
    counts: Counter[tuple[int, int]] = Counter()
    for mol in blocks_list:
        for a, b in pairwise(mol):
            js, je = a[1] + 1, b[0] - 1
            if js >= lo and je <= hi:
                counts[(js, je)] += 1
    if arcs is not None:
        selected = [((int(js), int(je)), counts.get((int(js), int(je)), 0)) for js, je in arcs]
        selected = [(j, c) for j, c in selected if c > 0]
    else:
        selected = [(j, c) for j, c in counts.most_common() if c >= min_junction_reads][:max_arcs]
    if not selected:
        return pd.DataFrame(columns=["xstart", "xend", "y", "count", "track"])
    return pd.DataFrame(
        [
            {"xstart": float(js), "xend": float(je + 1), "y": float(y_anchor), "count": int(c), "track": track}
            for (js, je), c in selected
        ]
    )


def allelic_browser(  # noqa: PLR0913
    ldata: LongData,
    gene: str,
    variant: tuple[str, int, str, str],
    *,
    molecules: pd.DataFrame | None = None,
    groupby: str | None = None,
    groups: Sequence[str] | None = None,
    arcs: Sequence[tuple[int, int]] | None = None,
    mirror: bool = True,
    show_gene_model: bool = True,
    colors: tuple[str, str] = ("#1F577B", "#CB3E35"),
    min_junction_reads: int = 3,
    max_arcs: int = 12,
    mapper: GenomicMapper | None = None,
    min_mapq: int = 20,
    base_size: float = PUB_BASE_SIZE,
    sample_col: str = "sample_name",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    save: str | Path | None = None,
):
    """Draw mirrored ref-above / alt-below coverage, junction arcs, and gene model for one variant.

    Parameters
    ----------
    ldata
        Container with ``ldata.catalog`` (and ``ldata.bams`` when ``molecules``
        is ``None``). Strictly read-only.
    gene
        Catalog ``gene_id`` or unique ``catalog.genes["name"]`` symbol.
    variant
        ``(chrom, pos_1based, ref, alt)`` variant (SNV, MNV, or short indel).
    molecules
        Optional pre-extracted DataFrame from :func:`sclr.bam.extract_molecules`
        with ``blocks`` and ``allele`` columns (avoids re-reading BAMs).
    groupby, groups
        Optional ``obs`` column splitting cells into tracks and optional
        ordered subset of categories to display.
    arcs
        Optional explicit list of 1-based inclusive ``(junc_start, junc_end)``
        junction arcs to display; ``None`` shows the top ``max_arcs`` junctions
        with ``>= min_junction_reads``.
    mirror
        If ``True``, render ref upward ``[0, +1]`` with top arcs and alt
        downward ``[0, -1]`` with bottom arcs on a shared maximum scale;
        otherwise render separate positive ref and alt tracks per group.
    show_gene_model
        Append the catalog gene-model track at the bottom.
    colors
        ``(ref_color, alt_color)`` pair.
    min_junction_reads, max_arcs, mapper, min_mapq, base_size, sample_col, cb_tag, ub_tag, save
        Junction, coordinate-compression, BAM, and figure-export controls.

    Returns
    -------
    ggplot2_py.ggplot
    """
    if ldata.catalog is None:
        msg = "ldata.catalog is required for sclr.pl.allelic_browser"
        raise ValueError(msg)
    gene_id, _chrom, _start, _end, _strand = resolve_gene_locus(ldata.catalog, gene)
    norm_var = parse_single_variant(variant)
    v_pos1 = float(norm_var.start0 + 1)

    if molecules is None:
        mol_df = extract_molecules(
            ldata,
            gene_id,
            variant=variant,
            sample_col=sample_col,
            min_mapq=min_mapq,
            cb_tag=cb_tag,
            ub_tag=ub_tag,
        )
    else:
        missing_cols = [c for c in ("blocks", "allele") if c not in molecules.columns]
        if missing_cols:
            msg = f"`molecules` is missing required column(s) {missing_cols!r}"
            raise ValueError(msg)
        mol_df = molecules.copy()

    mol_df = mol_df[mol_df["allele"].isin(["ref", "alt"])].copy()

    if groupby is not None:
        if groupby in mol_df.columns:
            grp_series = mol_df[groupby].astype(str)
            avail = list(dict.fromkeys(grp_series.dropna()))
        else:
            if "cell" not in mol_df.columns:
                msg = "`molecules` must carry a 'cell' column when `groupby` is resolved from ldata.obs"
                raise ValueError(msg)
            obs_grp = resolve_obs_groups(ldata, groupby, modality=None)
            avail = [str(c) for c in ordered_categories(obs_grp)]
            grp_map = obs_grp.dropna().astype(str).to_dict()
            grp_series = mol_df["cell"].astype(str).map(grp_map)
        mol_df["_grp"] = grp_series
        mol_df = mol_df.dropna(subset=["_grp"])
        if groups is not None:
            group_list = [str(g) for g in groups]
            missing_g = [g for g in group_list if g not in set(avail)]
            if missing_g:
                msg = f"groups contains unknown label(s) {missing_g!r} (available: {avail!r})"
                raise ValueError(msg)
        else:
            group_list = avail
    else:
        mol_df["_grp"] = str(gene)
        group_list = [str(gene)]

    if mapper is None:
        mapper = mapper_from_gene(ldata.catalog, gene_id, pad=50)
    g_start, g_end = mapper.genomic_extent
    lo, hi = int(g_start), int(g_end) - 1

    ref_col, alt_col = colors
    arc_h = 0.55
    y_top = 1.0 + arc_h + 0.25
    tracks: list[Track] = []

    for label in group_list:
        sub = mol_df[mol_df["_grp"] == label]
        ref_blks = _parse_mol_blocks(sub.loc[sub["allele"] == "ref", "blocks"])
        alt_blks = _parse_mol_blocks(sub.loc[sub["allele"] == "alt", "blocks"])
        d_ref = _depth_array(ref_blks, lo, hi)
        d_alt = _depth_array(alt_blks, lo, hi)
        shared_max = max(float(d_ref.max()) if len(d_ref) else 0.0, float(d_alt.max()) if len(d_alt) else 0.0, 1.0)

        if mirror:
            cov_r = _coverage_step_df(d_ref, lo, hi, denom=shared_max, sign=1.0, track=label)
            cov_a = _coverage_step_df(d_alt, lo, hi, denom=shared_max, sign=-1.0, track=label)
            layers = [
                geom_coverage(gg.aes(xstart="xstart", xend="xend", y="y"), data=cov_r, fill=ref_col, colour=ref_col, alpha=0.88),
                geom_coverage(gg.aes(xstart="xstart", xend="xend", y="y"), data=cov_a, fill=alt_col, colour=alt_col, alpha=0.88),
                gg.geom_hline(
                    gg.aes(yintercept="y"),
                    data=pd.DataFrame({"y": [0.0], "track": [label]}),
                    colour="#4C5A66",
                    linewidth=0.35,
                ),
            ]
            arc_r = _arc_df(
                ref_blks, lo, hi, arcs=arcs, min_junction_reads=min_junction_reads,
                max_arcs=max_arcs, y_anchor=1.0, track=label,
            )
            arc_a = _arc_df(
                alt_blks, lo, hi, arcs=arcs, min_junction_reads=min_junction_reads,
                max_arcs=max_arcs, y_anchor=-1.0, track=label,
            )
            if len(arc_r):
                layers.append(
                    geom_junction(
                        gg.aes(xstart="xstart", xend="xend", y="y", count="count"),
                        data=arc_r, height_by="count", arc_height_max=arc_h,
                        orientation="top", colour=ref_col, linewidth=0.65,
                    )
                )
            if len(arc_a):
                layers.append(
                    geom_junction(
                        gg.aes(xstart="xstart", xend="xend", y="y", count="count"),
                        data=arc_a, height_by="count", arc_height_max=arc_h,
                        orientation="bottom", colour=alt_col, linewidth=0.65,
                    )
                )
            tracks.append(
                Track(label, layers, height=0.85, y_limits=(-y_top, y_top), y_breaks=[0.0], y_labels=[""])
            )
        else:
            for allele_name, d_arr, blks, col in (
                ("ref", d_ref, ref_blks, ref_col),
                ("alt", d_alt, alt_blks, alt_col),
            ):
                t_name = f"{label} ({allele_name})"
                cov = _coverage_step_df(d_arr, lo, hi, denom=shared_max, sign=1.0, track=t_name)
                layers = [
                    geom_coverage(gg.aes(xstart="xstart", xend="xend", y="y"), data=cov, fill=col, colour=col, alpha=0.88),
                ]
                arc_df = _arc_df(
                    blks, lo, hi, arcs=arcs, min_junction_reads=min_junction_reads,
                    max_arcs=max_arcs, y_anchor=1.0, track=t_name,
                )
                if len(arc_df):
                    layers.append(
                        geom_junction(
                            gg.aes(xstart="xstart", xend="xend", y="y", count="count"),
                            data=arc_df, height_by="count", arc_height_max=arc_h,
                            orientation="top", colour=col, linewidth=0.65,
                        )
                    )
                tracks.append(
                    Track(t_name, layers, height=0.55, y_limits=(0.0, y_top), y_breaks=[0.0], y_labels=[""])
                )

    if show_gene_model:
        model_layers, model_h = _gene_model_track(ldata.catalog, gene_id)
        tracks.append(
            Track("gene model", model_layers, height=model_h, new_scale="fill" if tracks else None)
        )

    title = f"{gene} ({variant[0]}:{variant[1]} {variant[2]}>{variant[3]})"
    bg = [gg.geom_vline(xintercept=v_pos1, colour="#1E2328", linetype="dashed", linewidth=0.45)]
    return plot_tracks(tracks, mapper, title=title, background=bg, base_size=base_size, save=save)


def allelic_imbalance(
    ldata: LongData,
    *,
    groups: Sequence[str] | None = None,
    chroms: Sequence[str] | None = None,
    modality: str = "allele",
    imbalance_key: str = "allelic_imbalance",
    min_snp_molecules: int = 4,
    show_regions: bool = True,
    figsize: tuple[float, float] | None = None,
    show: bool = True,
    save: str | Path | None = None,
):
    """Plot genome-wide BAF scatter and symmetric HMM allelic-imbalance segments.

    Parameters
    ----------
    ldata
        Container with ``mod[modality]`` and
        ``mod[modality].uns[imbalance_key]`` produced by
        :func:`sclr.tl.segment_allelic_imbalance`.
    groups
        Ordered subset of target groups to plot (default: all segmented target
        groups).
    chroms
        Optional subset of chromosomes to display.
    modality, imbalance_key
        Allele modality and segmentation payload key.
    min_snp_molecules
        Minimum molecules in a group for a variant dot to be drawn.
    show_regions
        Shade consolidated imbalanced regions behind the BAF track.
    figsize, show, save
        Standard matplotlib figure sizing and output controls.

    Returns
    -------
    matplotlib.axes.Axes or list[matplotlib.axes.Axes] or None
    """
    ad, ref_csr, alt_csr = _require_allele_modality(ldata, modality)
    payload, seg_df = read_uns_payload(
        ldata,
        imbalance_key,
        modality=modality,
        table="segments",
        require=True,
        producer="sclr.tl.segment_allelic_imbalance",
    )
    reg_df = payload.get("tables", {}).get("regions", pd.DataFrame())
    params = payload.get("params", {})
    groupby = params["groupby"]
    ref_groups = list(params["reference_group"])
    t_groups = list(params["target_groups"]) if groups is None else [str(g) for g in groups]

    labels = resolve_obs_groups(ldata, groupby, modality=modality)
    valid_labels = set(labels.dropna().astype(str))
    unknown = [g for g in t_groups if g not in valid_labels]
    if unknown:
        msg = f"groups contains unknown label(s) {unknown!r}"
        raise ValueError(msg)

    all_grps = list(dict.fromkeys(ref_groups + t_groups))
    r_sum, a_sum = _group_allele_sums(labels, all_grps, ref_csr, alt_csr)
    g_pos = {g: i for i, g in enumerate(all_grps)}

    ref_idx = [g_pos[g] for g in ref_groups]
    ref_n = r_sum[ref_idx].sum(axis=0) + a_sum[ref_idx].sum(axis=0)
    ref_a = a_sum[ref_idx].sum(axis=0)
    min_ref = int(params.get("min_ref_molecules", 10))
    baf_lo, baf_hi = params.get("ref_baf_range", (0.25, 0.75))
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_baf = np.where(ref_n > 0, ref_a / ref_n, np.nan)
    het_mask = (ref_n >= min_ref) & (ref_baf >= baf_lo) & (ref_baf <= baf_hi)

    chrom_arr = ad.var["chrom"].astype(str).to_numpy()
    pos_arr = ad.var["pos"].to_numpy(dtype=np.int64)
    avail_chroms = sorted(dict.fromkeys(chrom_arr[het_mask]), key=_chrom_sort_key)
    if chroms is not None:
        wanted = [str(c) for c in chroms]
        plot_chroms = [c for c in wanted if c in set(avail_chroms)]
        if not plot_chroms:
            msg = f"none of chroms={wanted!r} have heterozygous variants"
            raise ValueError(msg)
    else:
        plot_chroms = avail_chroms
    if not plot_chroms:
        msg = "no heterozygous variants available to plot"
        raise ValueError(msg)

    # Cumulative genomic coordinate offsets per chromosome.
    offsets: dict[str, float] = {}
    spans: list[tuple[str, float, float]] = []
    cursor = 0.0
    for ch in plot_chroms:
        mask_c = het_mask & (chrom_arr == ch)
        c_max = float(pos_arr[mask_c].max())
        c_min = float(pos_arr[mask_c].min())
        width = max(c_max - c_min, 1.0)
        offsets[ch] = cursor - c_min
        spans.append((ch, cursor, cursor + width))
        cursor += width * 1.03

    n_panels = len(t_groups)
    if figsize is None:
        figsize = (10.0, max(1.8 * n_panels, 2.4))
    fig, axes_raw = plt.subplots(n_panels, 1, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    axes = list(axes_raw.ravel())

    imbalance_thr = float(params.get("imbalance_state", 0.6))
    for ax, grp in zip(axes, t_groups, strict=False):
        # Alternating chromosome shading
        for ci, (_ch, x0, x1) in enumerate(spans):
            if ci % 2 == 1:
                ax.axvspan(x0, x1, color="#F2F4F7", lw=0, zorder=0)
        ax.axhline(0.5, color="#9AA5B0", ls="--", lw=0.7, zorder=1)

        if show_regions and not reg_df.empty and "imbalanced_groups" in reg_df.columns:
            for r in reg_df.itertuples(index=False):
                ch = str(r.chrom)
                if ch not in offsets:
                    continue
                imb_set = {x for x in str(r.imbalanced_groups).split(";") if x}
                if grp in imb_set:
                    off = offsets[ch]
                    ax.axvspan(float(r.start) + off, float(r.end) + off, color="#FADBD8", alpha=0.35, lw=0, zorder=1)

        # Scatter per-SNP BAF
        rg = r_sum[g_pos[grp]]
        ag = a_sum[g_pos[grp]]
        ng = rg + ag
        xs_list: list[np.ndarray] = []
        ys_list: list[np.ndarray] = []
        for ch in plot_chroms:
            m = het_mask & (chrom_arr == ch) & (ng >= min_snp_molecules)
            if np.any(m):
                xs_list.append(pos_arr[m].astype(float) + offsets[ch])
                ys_list.append(ag[m] / ng[m])
        if xs_list:
            ax.scatter(
                np.concatenate(xs_list), np.concatenate(ys_list),
                s=6.0, color="#4C5A66", alpha=0.45, linewidths=0, zorder=2,
            )

        # HMM segment overlays (mirrored f and 1-f)
        sub_seg = seg_df[seg_df["group"].astype(str) == grp]
        for s in sub_seg.itertuples(index=False):
            ch = str(s.chrom)
            if ch not in offsets:
                continue
            off = offsets[ch]
            x0, x1 = float(s.start) + off, float(s.end) + off
            f_val = float(s.state_f)
            col = "#CB3E35" if f_val >= imbalance_thr else "#1F577B"
            ax.plot([x0, x1], [f_val, f_val], color=col, lw=1.6, zorder=3)
            if not np.isclose(f_val, 0.5):
                ax.plot([x0, x1], [1.0 - f_val, 1.0 - f_val], color=col, lw=1.6, zorder=3)

        ax.set_ylabel(f"{grp}\nBAF", fontsize=9)
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    centers = [0.5 * (x0 + x1) for _ch, x0, x1 in spans]
    axes[-1].set_xticks(centers)
    axes[-1].set_xticklabels([ch.removeprefix("chr") for ch, _, _ in spans], fontsize=8)
    axes[-1].set_xlabel("Chromosome")
    axes[-1].set_xlim(0.0, max(cursor / 1.03, 1.0))
    fig.tight_layout()
    return _finalize(axes[0], show=show, save=save, ret=axes if len(axes) > 1 else axes[0])
