"""Per-transcript gene-body coverage profile (FLAMESv2-equivalent).

DESIGN §7.1 + §9.6. For every transcript with ``≥ min_counts`` reads
in the BAM, bin reads along the transcript's 5'→3' axis into
``n_bins`` (default 100) bins. Aggregate across transcripts by length
quantile to produce the classic "5'→3' bias" QC curve.

We bin reads ALONG the transcript (mRNA coordinates), not along the
genome — this is what makes the resulting curve sensitive to 3' bias
of poly-A primed protocols. Reads that don't fall inside a known
transcript exon don't contribute.

The output is a long-form ``pandas.DataFrame`` so the plot function
:func:`sclr.pl.gene_body_coverage` can re-aggregate freely without
re-walking the BAM.

Optional ``remove_UTR=True`` excludes 5' and 3' UTR positions, leaving
only the CDS — useful when comparing across genes of different
lengths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from sclr._exceptions import ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.core.longdata import LongData


def coverage_profile(
    ldata: LongData,
    bam_paths: str | Path | Iterable[str | Path],
    *,
    transcripts: Optional[Iterable[str]] = None,
    n_bins: int = 100,
    min_counts: int = 10,
    remove_UTR: bool = False,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    write: bool = True,
    key_added: str = "coverage_profile",
) -> pd.DataFrame:
    """Compute per-transcript binned coverage profile from a BAM.

    Parameters
    ----------
    ldata
        :class:`LongData` with a catalog containing exon coordinates
        (required) and optionally a CDS table (for ``remove_UTR``).
    bam_paths
        Single BAM path or iterable of paths. When multiple, the
        per-transcript bin counts are SUMMED.
    transcripts
        Subset of transcript IDs to profile. ``None`` (default) =
        every transcript in the catalog. With large catalogs you'll
        want to restrict — even 100 bins × 50k transcripts is plenty
        of memory.
    n_bins
        Bins per transcript. Default 100 matches FLAMESv2 / Allos.
    min_counts
        Skip transcripts with fewer than this many reads. Default 10
        — below this the curve is too noisy to interpret.
    remove_UTR
        When True, exclude UTR-only bins from the curve. Requires
        ``catalog.cds``; raises if absent.
    cb_tag, ub_tag, bc_strip_regex, min_mapq
        Standard BAM-reader knobs.
    write
        When True, attach the result table to ``ldata.uns[key_added]``.
        Always returns the DataFrame.

    Returns
    -------
    pandas.DataFrame
        Long-form with columns ``tx_id``, ``bin`` (0..n_bins-1),
        ``count``, ``length_quartile`` (1..4 by transcript length).
        Use :func:`sclr.pl.gene_body_coverage` to plot.
    """
    require_pysam()
    if "catalog" not in ldata.uns:
        raise ValidationError(
            "pp.coverage_profile: ldata has no catalog. Build one with "
            "`TranscriptCatalog.from_gtf(...)` and assign to "
            "`ldata.catalog`."
        )
    cat = ldata.catalog
    if transcripts is None:
        tx_subset = list(cat.transcripts.index.astype(str))
    else:
        tx_subset = [str(t) for t in transcripts]
        unknown = [t for t in tx_subset if t not in cat.transcripts.index]
        if unknown:
            raise ValidationError(
                f"pp.coverage_profile: {len(unknown)} unknown transcripts "
                f"(first: {unknown[:3]!r})."
            )
    if remove_UTR and (cat.cds is None or cat.cds.empty):
        raise ValidationError(
            "pp.coverage_profile: remove_UTR=True needs catalog.cds, "
            "but the catalog has no CDS table."
        )

    # Per-tx geometry: (chrom, strand, sorted exon segments, mrna_len)
    geo = _build_tx_geometry(cat, tx_subset, remove_UTR=remove_UTR)

    # Per-tx counts, summed across BAMs.
    counts_per_tx: dict[str, np.ndarray] = {
        tx: np.zeros(n_bins, dtype=np.int64) for tx in tx_subset
    }
    paths = _coerce_bam_paths(bam_paths)

    # Build the BC lookup once.
    bam_bc_to_cell = build_bam_bc_to_cell(
        list(ldata.gene.obs_names), strip_regex=bc_strip_regex,
    )

    for bam_path in paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_user_set = {g["chrom"] for g in geo.values()}
            chrom_map = bh.chrom_map(chrom_user_set)
            _walk_one_bam(
                bh=bh,
                geometry=geo,
                chrom_map=chrom_map,
                bam_bc_to_cell=bam_bc_to_cell,
                cb_tag=cb_tag, ub_tag=ub_tag,
                min_mapq=min_mapq,
                n_bins=n_bins,
                counts_per_tx=counts_per_tx,
            )

    # Apply min_counts filter and tabulate.
    keep_rows: list[dict] = []
    lengths = {
        tx: g["mrna_len"] for tx, g in geo.items() if counts_per_tx[tx].sum() >= min_counts
    }
    if not lengths:
        empty = pd.DataFrame(columns=["tx_id", "bin", "count", "length_quartile"])
        if write:
            ldata.uns[key_added] = empty
        return empty
    # pd.qcut with custom integer labels requires the number of labels
    # to match the number of resulting bins AFTER duplicates="drop";
    # with very few transcripts (typical in tests / on small genes) the
    # 4 default quantile edges collapse to fewer unique edges.  Drop the
    # custom labels and re-label by integer rank afterward.
    lens_series = pd.Series(lengths)
    if len(lens_series) <= 1 or lens_series.nunique() <= 1:
        qs = pd.Series(1, index=lens_series.index, dtype=int)
    else:
        cut = pd.qcut(lens_series, q=4, duplicates="drop")
        # Map each interval to a 1-based integer rank for compactness.
        unique_intervals = cut.cat.categories
        rank = {iv: i + 1 for i, iv in enumerate(unique_intervals)}
        qs = cut.map(rank).astype(int)
    for tx, arr in counts_per_tx.items():
        total = int(arr.sum())
        if total < min_counts:
            continue
        q = int(qs.loc[tx]) if tx in qs.index else 0
        for bin_idx, c in enumerate(arr):
            keep_rows.append({
                "tx_id": tx,
                "bin": bin_idx,
                "count": int(c),
                "length_quartile": q,
            })
    df = pd.DataFrame(keep_rows)
    if write:
        ldata.uns[key_added] = df
    return df


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _coerce_bam_paths(bam_paths) -> list[Path]:
    if isinstance(bam_paths, (str, Path)):
        return [Path(bam_paths)]
    out = [Path(p) for p in bam_paths]
    if not out:
        raise ValidationError("pp.coverage_profile: bam_paths is empty.")
    return out


def _build_tx_geometry(catalog, tx_ids: list[str], *, remove_UTR: bool) -> dict[str, dict]:
    """Per-tx: chrom / strand / sorted exon segments (CDS-only if remove_UTR) / mrna_len."""
    out: dict[str, dict] = {}
    exons_by_tx = {
        str(k): v.sort_values("start")
        for k, v in catalog.exons.groupby("tx_id", sort=False)
    }
    if remove_UTR and catalog.cds is not None:
        cds_by_tx = {
            str(k): v.sort_values("start")
            for k, v in catalog.cds.groupby("tx_id", sort=False)
        }
    else:
        cds_by_tx = {}
    for tx in tx_ids:
        df = exons_by_tx.get(tx)
        if df is None:
            continue
        if remove_UTR and tx in cds_by_tx:
            df = cds_by_tx[tx]
        starts = df["start"].astype(int).to_numpy()
        ends = df["end"].astype(int).to_numpy()
        strand = str(df.iloc[0]["strand"])
        chrom = str(df.iloc[0]["chrom"])
        # Sort exons by genomic position (already is).
        segments = list(zip(starts.tolist(), ends.tolist()))
        if strand == "-":
            segments = list(reversed(segments))
        mrna_len = sum(e - s + 1 for s, e in segments)
        if mrna_len <= 0:
            continue
        out[tx] = {
            "chrom": chrom,
            "strand": strand,
            "segments": segments,
            "mrna_len": mrna_len,
        }
    return out


def _walk_one_bam(
    *,
    bh,
    geometry: dict[str, dict],
    chrom_map: dict[str, Optional[str]],
    bam_bc_to_cell: dict[str, str],
    cb_tag: str, ub_tag: str,
    min_mapq: int,
    n_bins: int,
    counts_per_tx: dict[str, np.ndarray],
) -> None:
    """Per-tx, count reads spanning the transcript's exons; bin by mRNA midpoint."""
    af = bh.af
    seen_umi: set[tuple[str, str, str]] = set()  # (tx_id, cell, umi)
    # Process per-tx to keep memory bounded (don't accumulate all reads
    # in memory at once for large catalogs).
    for tx, g in geometry.items():
        bam_chrom = chrom_map.get(g["chrom"])
        if bam_chrom is None:
            continue
        seg_starts = [s for s, _ in g["segments"]]
        seg_ends = [e for _, e in g["segments"]]
        # Genomic span to fetch.
        fetch_start = min(seg_starts) - 1
        fetch_end = max(seg_ends)
        for read in af.fetch(bam_chrom, max(0, fetch_start), fetch_end):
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
                key = (tx, cell, umi)
                if key in seen_umi:
                    continue
                seen_umi.add(key)
            # Read's center on mRNA coords for this tx.
            blocks = read.get_blocks()
            if not blocks:
                continue
            read_start = min(b[0] for b in blocks)
            read_end = max(b[1] for b in blocks)
            mid = (read_start + read_end - 1) // 2
            mrna_pos = _genomic_to_mrna(mid, g["segments"], g["strand"])
            if mrna_pos is None:
                continue
            bin_idx = int(mrna_pos / g["mrna_len"] * n_bins)
            if bin_idx >= n_bins:
                bin_idx = n_bins - 1
            counts_per_tx[tx][bin_idx] += 1


def _genomic_to_mrna(pos: int, segments, strand: str) -> Optional[int]:
    """Convert a genomic position to mRNA-relative position (0 = 5' end).

    Returns None if the position is not within any exon segment.
    """
    cum = 0
    for s, e in segments:
        if s <= pos <= e:
            if strand == "+":
                return cum + (pos - s)
            else:
                return cum + (e - pos)
        cum += (e - s + 1)
    return None
