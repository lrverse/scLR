"""Per-transcript gene-body coverage profile (FLAMES base-depth-equivalent).

Mirrors FLAMES :R:`get_coverage` + :R:`sample_coverage`
(``mritchielab/FLAMES`` ``R/model_decay.R``) on the math:

  1. For every transcript with ``>= min_counts`` reads in the BAM,
     accumulate per-base read depth along the transcript's 5'→3' mRNA
     axis. Each CIGAR-block / exon overlap contributes ``+1`` to every
     mRNA position it covers (NOT a midpoint).
  2. Sample the depth vector at ``n_bins`` equally-spaced mRNA
     positions: ``round(linspace(0, mrna_len - 1, n_bins))``. This
     matches FLAMES ``round(seq(1, length(x), length.out = 100), 0)``
     up to the 0- vs 1-based axis.
  3. Divide sampled depth by per-transcript read count (matches
     FLAMES ``cover / read_counts``), producing values in ``[0, 1]``.

The scLR-specific adaptation over FLAMES: per-``(tx, cell, UMI)``
deduplication, since scLR consumes the raw single-cell BAM (with CB
/ UB tags) rather than the pre-deduped transcriptome BAM FLAMES uses.
Each unique molecule contributes ``+1`` to depth across the positions
it spans, regardless of PCR duplicates.

Optional ``remove_UTR=True`` excludes 5' and 3' UTR positions from the
mRNA axis, leaving only CDS — useful when comparing across genes of
different lengths.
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
        per-transcript depth contributions are SUMMED (and the read
        count totals are summed in lockstep, so normalized depth stays
        comparable across multi-BAM samples).
    transcripts
        Subset of transcript IDs to profile. ``None`` (default) =
        every transcript in the catalog. With large catalogs you'll
        want to restrict — 100 bins × 50k transcripts is plenty
        of memory.
    n_bins
        Number of equally-spaced mRNA positions to sample. Default 100
        matches FLAMES :R:`sample_coverage` (``length.out = 100``).
    min_counts
        Skip transcripts with fewer than this many unique
        ``(cell, UMI)`` molecules. Default 10 — below this the curve
        is too noisy to interpret.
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
        ``depth`` (float32 in ``[0, 1]``: sampled per-base depth divided
        by per-tx molecule count), ``length_quartile`` (1..4 by
        transcript length). Use :func:`sclr.pl.gene_body_coverage` to
        plot.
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
    if n_bins < 2:
        raise ValidationError(
            f"pp.coverage_profile: n_bins={n_bins}; expected ≥ 2."
        )

    geo = _build_tx_geometry(cat, tx_subset, remove_UTR=remove_UTR)

    depth_per_tx: dict[str, np.ndarray] = {
        tx: np.zeros(g["mrna_len"], dtype=np.int32)
        for tx, g in geo.items()
    }
    reads_per_tx: dict[str, int] = {tx: 0 for tx in geo}
    paths = _coerce_bam_paths(bam_paths)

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
                depth_per_tx=depth_per_tx,
                reads_per_tx=reads_per_tx,
            )

    # Sample at n_bins equally-spaced mRNA positions (FLAMES sample_coverage).
    keep_rows: list[dict] = []
    lengths = {
        tx: g["mrna_len"]
        for tx, g in geo.items()
        if reads_per_tx[tx] >= min_counts
    }
    if not lengths:
        empty = pd.DataFrame(columns=["tx_id", "bin", "depth", "length_quartile"])
        if write:
            ldata.uns[key_added] = empty
        return empty

    lens_series = pd.Series(lengths)
    if len(lens_series) <= 1 or lens_series.nunique() <= 1:
        qs = pd.Series(1, index=lens_series.index, dtype=int)
    else:
        cut = pd.qcut(lens_series, q=4, duplicates="drop")
        unique_intervals = cut.cat.categories
        rank = {iv: i + 1 for i, iv in enumerate(unique_intervals)}
        qs = cut.map(rank).astype(int)

    for tx, depth in depth_per_tx.items():
        n_reads = reads_per_tx[tx]
        if n_reads < min_counts:
            continue
        mrna_len = geo[tx]["mrna_len"]
        positions = np.round(np.linspace(0, mrna_len - 1, n_bins)).astype(np.int64)
        sampled = depth[positions].astype(np.float32) / float(n_reads)
        q = int(qs.loc[tx]) if tx in qs.index else 0
        for bin_idx, val in enumerate(sampled):
            keep_rows.append({
                "tx_id": tx,
                "bin": bin_idx,
                "depth": float(val),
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
    """Per-tx: chrom / strand / sorted exon segments (CDS-only if remove_UTR) / mrna_len.

    ``segments`` are stored in mRNA order (5'→3'): ascending by genomic
    start on the + strand, reversed on the - strand. Coordinates are
    GTF 1-based inclusive.
    """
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
        segments = list(zip(starts.tolist(), ends.tolist()))
        if strand == "-":
            segments = list(reversed(segments))
        # GTF 1-based inclusive coords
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
    depth_per_tx: dict[str, np.ndarray],
    reads_per_tx: dict[str, int],
) -> None:
    """Per-tx: accumulate per-base read depth from CIGAR blocks.

    Each unique ``(tx, cell, UMI)`` molecule contributes ``+1`` to depth
    at every mRNA position covered by its CIGAR blocks. Reads outside
    the transcript's exons (within the fetch window) contribute 0.
    """
    af = bh.af
    for tx, g in geometry.items():
        bam_chrom = chrom_map.get(g["chrom"])
        if bam_chrom is None:
            continue
        segments = g["segments"]
        strand = g["strand"]
        depth = depth_per_tx[tx]
        # Pre-compute per-segment 0-based-half-open genomic range + the
        # cumulative mRNA offset of the segment's 5' end (in mRNA order).
        segs_for_overlap: list[tuple[int, int, int, str, int, int]] = []
        cum = 0
        for s_gtf, e_gtf in segments:
            seg_g_lo = s_gtf - 1            # 0-based start
            seg_g_hi = e_gtf                 # 0-based exclusive end
            seg_len = e_gtf - s_gtf + 1
            # For - strand we still iterate segments in mRNA order, but
            # mRNA-position math flips.
            segs_for_overlap.append((seg_g_lo, seg_g_hi, cum, strand, s_gtf, e_gtf))
            cum += seg_len

        fetch_start = min(s for s, _ in segments) - 1
        fetch_end = max(e for _, e in segments)
        seen_umi: set[tuple[str, str]] = set()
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
                key = (cell, umi)
                if key in seen_umi:
                    continue
                seen_umi.add(key)
            blocks = read.get_blocks()
            if not blocks:
                continue
            molecule_contributed = False
            for b_start, b_end in blocks:
                # b is 0-based half-open
                for seg_g_lo, seg_g_hi, cum_mrna, st, s_gtf, e_gtf in segs_for_overlap:
                    lo = max(b_start, seg_g_lo)
                    hi = min(b_end, seg_g_hi)
                    if lo >= hi:
                        continue
                    # Overlap [lo, hi) in 0-based half-open genomic.
                    if st == "+":
                        # mRNA pos for genomic position p (0-based) =
                        #   cum_mrna + (p - seg_g_lo)
                        m_lo = cum_mrna + (lo - seg_g_lo)
                        m_hi = cum_mrna + (hi - seg_g_lo)  # exclusive
                        depth[m_lo:m_hi] += 1
                    else:
                        # - strand: segments are in mRNA order (5' first
                        # = largest genomic start). For genomic position
                        # p, mRNA pos = cum_mrna + (seg_g_hi - 1 - p).
                        # Overlap genomic [lo, hi) reverses to mRNA
                        # [cum_mrna + (seg_g_hi - hi), cum_mrna + (seg_g_hi - lo)).
                        m_lo = cum_mrna + (seg_g_hi - hi)
                        m_hi = cum_mrna + (seg_g_hi - lo)
                        depth[m_lo:m_hi] += 1
                    molecule_contributed = True
            if molecule_contributed:
                reads_per_tx[tx] += 1
