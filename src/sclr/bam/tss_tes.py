"""Per-(cell, TSS-or-TES peak) molecule counts from an upstream BAM.

Each molecule's 5' (or 3') end is the furthest that any of its reads
reaches toward that end of the gene: the reads of one UMI are copies of
one cDNA, and a read can stop short of its molecule's ends but not run
past them. Peaks are called de novo, densest first, each holding the ends
within ``cluster_window // 2`` bases of its position, or molecules are
assigned to annotated sites. The 5' end of a 3'-anchored library (10x,
Visium) is a truncation point, so use ``sites="annotated"`` for
``end="5p"`` on such data.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._stats._usage import proportion_within_gene
from sclr.bam._blocks import aligned_blocks
from sclr.bam._io import (
    _end_is_left,
    _end_position,
    check_read_strand,
    iter_gene_reads,
    require_gene_strands,
)
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids

VAR_TSS_COLS: tuple[str, ...] = (
    "gene_id", "chrom", "tss_position", "strand", "peak_start", "peak_end",
    "n_supporting_reads", "distance_to_annotated_tss",
)
VAR_TES_COLS: tuple[str, ...] = tuple(c.replace("tss", "tes") for c in VAR_TSS_COLS)

__all__ = ["VAR_TES_COLS", "VAR_TSS_COLS", "recover_tss_tes_from_bam"]

_END_MODE = Literal["5p", "3p"]


def recover_tss_tes_from_bam(  # noqa: PLR0913
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    end: _END_MODE = "5p",
    sites: pd.DataFrame | Literal["annotated"] | None = None,
    cluster_window: int = 50,
    min_reads_per_peak: int = 5,
    min_reads_per_umi: int = 1,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    genes: Sequence[str] | None = None,
    strand: Literal["forward", "reverse"] | None = "forward",
    write: bool = True,
) -> AnnData:
    """Count molecules per transcript-end peak and build ``mod["tss"]`` / ``mod["tes"]``.

    Parameters
    ----------
    ldata
        Container with a catalog and BAM provenance; cells are ``ldata.obs.index``.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    end
        ``"5p"`` recovers transcription start sites into ``mod["tss"]``,
        ``"3p"`` transcription end sites into ``mod["tes"]``. Which genomic
        end that is follows the gene's strand; a gene without a ``+`` /
        ``-`` strand raises.
    sites
        ``None`` calls peaks de novo: the position with the most molecule
        ends within ``cluster_window // 2`` bases either side is a peak
        holding those ends, and the densest such window of the remaining
        ends is the next, while one holds ``min_reads_per_peak``. A DataFrame
        with ``gene_id`` / ``chrom`` / ``position`` (1-based) assigns each
        molecule to the nearest listed site of its gene within
        ``cluster_window // 2``. ``"annotated"`` builds the sites from the
        catalog's transcript starts (or ends).
    cluster_window
        Twice the capture radius (bp).
    min_reads_per_peak
        Minimum molecules per de novo peak; annotated sites are kept at any support.
    min_reads_per_umi
        Minimum reads per molecule.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor.
    genes
        Catalog gene ids to process (default: all).
    strand
        Orientation of the reads relative to their transcript: ``"forward"``,
        ``"reverse"``, or ``None`` (both).
    write
        Attach the result as ``ldata.mod["tss"]`` / ``["tes"]``.

    Returns
    -------
    AnnData
        Cells x peaks, int32 ``X`` (also ``layers["counts"]``), per-gene
        ``layers["proportion"]``, ``var`` per :data:`VAR_TSS_COLS` /
        :data:`VAR_TES_COLS` and ``uns["recover_metrics"]``.
    """
    if end not in ("5p", "3p"):
        msg = f"end={end!r}; expected '5p' or '3p'"
        raise ValueError(msg)
    for name, value, floor in (("cluster_window", cluster_window, 1), ("min_reads_per_peak", min_reads_per_peak, 1),
                               ("min_reads_per_umi", min_reads_per_umi, 1), ("min_mapq", min_mapq, 0)):
        if value < floor:
            msg = f"{name}={value}; must be >= {floor}"
            raise ValueError(msg)
    require_pysam()
    if ldata.catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    cat = ldata.catalog
    key = "tss" if end == "5p" else "tes"
    gene_list = resolve_gene_ids(cat, genes)

    check_read_strand(strand)
    genes_df = cat.genes.loc[gene_list].sort_values(["chrom", "start"], kind="mergesort")
    require_gene_strands(genes_df, reason="such a gene has no 5' or 3' end")
    half = cluster_window // 2

    # Pre-index catalog transcript ends once across all genes (avoids O(G * T) scans).
    annotated_by_gene = _index_annotated_ends(cat, genes_df, end=end)

    site_peaks_by_gene: dict[str, list[dict]] | None = None
    if isinstance(sites, str):
        if sites != "annotated":
            msg = f"sites={sites!r}; expected a DataFrame, the string 'annotated', or None"
            raise ValueError(msg)
        sites_df = _catalog_sites_table(genes_df, annotated_by_gene, cluster_window=cluster_window)
        site_peaks_by_gene = _index_site_peaks(sites_df)
    elif sites is not None:
        missing = [c for c in ("gene_id", "chrom", "position") if c not in sites.columns]
        if missing:
            msg = f"annotated `sites` is missing column(s) {missing!r}"
            raise ValueError(msg)
        position = sites["position"].astype(int)
        sites_df = sites.assign(window_start=position - half, window_end=position + half)
        site_peaks_by_gene = _index_site_peaks(sites_df)

    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    strand_of = genes_df["strand"].astype(str).to_dict()
    chrom_of = genes_df["chrom"].astype(str).to_dict()
    span_of = {
        str(gid): (int(s) - 1, int(e))
        for gid, s, e in zip(genes_df.index, genes_df["start"], genes_df["end"], strict=True)
    }
    metrics: dict[str, int] = defaultdict(int)

    pos_col, dist_col = f"{key}_position", f"distance_to_annotated_{key}"
    rows, cols, data, var_records = [], [], [], []
    reads = iter_gene_reads(
        ctx, genes_df, strand=strand, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
        drop_no_umi=True, metrics=metrics,
    )
    for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
        chrom, gene_strand = chrom_of[gene_id], strand_of[gene_id]
        g_start0, g_end0 = span_of[gene_id]
        # the molecule's end is its read reaching furthest toward that end of the gene
        furthest = min if _end_is_left(gene_strand, end) else max
        molecules: dict[tuple[str, str], list[int]] = {}       # (cell, UMI) -> [reads, furthest end]
        for _gene, read, cell, umi in gene_reads:
            # Only reads spanning strictly across both ends of [g_start0, g_end0) can jump over
            # a nested gene solely via a CIGAR N intron skip (skips CIGAR decode on >99.9% of reads).
            if read.reference_start < g_start0 and read.reference_end > g_end0:
                blocks = aligned_blocks(read)
                if not any(b0 < g_end0 and b1 > g_start0 for b0, b1 in blocks):
                    metrics["reads_intron_skip_only"] += 1
                    continue
            pos = _end_position(read, strand=gene_strand, end=end)
            mol = molecules.get((cell, umi))
            if mol is None:
                molecules[(cell, umi)] = [1, pos]
            else:
                mol[0] += 1
                mol[1] = furthest(mol[1], pos)
        metrics["reads_kept"] += sum(n for n, _p in molecules.values())
        consensus: list[tuple[str, int]] = []
        for (cell, _umi), (n_reads, pos) in molecules.items():
            if n_reads < min_reads_per_umi:
                metrics["umi_below_min_reads"] += 1
            else:
                consensus.append((cell, pos))
        if not consensus:
            continue
        annotated = annotated_by_gene.get(gene_id, [])
        if site_peaks_by_gene is None:
            peaks = _call_peaks([p for _, p in consensus], half=half, min_reads_per_peak=min_reads_per_peak)
        else:
            peaks = site_peaks_by_gene.get(gene_id, [])
        if not peaks:
            metrics["molecule_outside_peaks"] += len(consensus)
            continue
        peak_starts = [p["start"] for p in peaks]
        per_peak: list[dict[str, int]] = [defaultdict(int) for _ in peaks]
        for cell, pos in consensus:
            k = _assign_to_peak(pos, peaks, peak_starts)
            if k is None:
                metrics["molecule_outside_peaks"] += 1
            else:
                per_peak[k][cell] += 1
        for peak, cell_counts in zip(peaks, per_peak, strict=True):
            if not cell_counts:
                continue
            col = len(var_records)
            var_records.append({
                "site_id": f"{gene_id}:{key}:{peak['center']}:{gene_strand}",
                "gene_id": gene_id, "chrom": chrom, pos_col: int(peak["center"]), "strand": gene_strand,
                "peak_start": int(peak["start"]), "peak_end": int(peak["end"]),
                "n_supporting_reads": int(sum(cell_counts.values())),
                dist_col: _nearest_distance(peak["center"], annotated),
            })
            for cell, c in cell_counts.items():
                rows.append(ctx.cell_to_idx[cell])
                cols.append(col)
                data.append(c)

    contract = list(VAR_TSS_COLS if end == "5p" else VAR_TES_COLS)
    if var_records:
        var = pd.DataFrame(var_records).set_index("site_id")
        var.index.name = None
    else:
        var = pd.DataFrame(columns=contract, index=pd.Index([], dtype=str))
    X = sp.coo_matrix((data, (rows, cols)), shape=(ctx.n_cells, len(var)), dtype=np.int32).tocsr()
    ad = AnnData(
        X=X,
        obs=pd.DataFrame(index=ctx.cells),
        var=var,
        layers={"counts": X.copy(), "proportion": proportion_within_gene(X, var["gene_id"].to_numpy())},
    )
    ad.uns["recover_metrics"] = dict(metrics)
    if write:
        ldata.mod[key] = ad
    return ad


def _index_annotated_ends(catalog, genes_df: pd.DataFrame, *, end: _END_MODE) -> dict[str, list[int]]:
    """Build ``{gene_id: sorted distinct 1-based transcript ends}`` in a single O(T) pass."""
    tx = catalog.transcripts
    if tx.empty:
        return {}
    strand_of = genes_df["strand"].astype(str).to_dict()
    gids = tx["gene_id"].astype(str).to_numpy()
    starts = tx["start"].astype(int).to_numpy()
    ends = tx["end"].astype(int).to_numpy()
    buckets: dict[str, set[int]] = defaultdict(set)
    for gid, s, e in zip(gids, starts, ends, strict=True):
        st = strand_of.get(gid)
        if st is None:
            continue
        buckets[gid].add(int(s) if _end_is_left(st, end) else int(e))
    return {gid: sorted(vals) for gid, vals in buckets.items()}


def _index_site_peaks(sites: pd.DataFrame) -> dict[str, list[dict]]:
    """Group site capture windows by ``gene_id`` once, sorted by window start."""
    out: dict[str, list[dict]] = defaultdict(list)
    for gid, a, b, p in zip(
        sites["gene_id"].astype(str),
        sites["window_start"].astype(int),
        sites["window_end"].astype(int),
        sites["position"].astype(int),
        strict=True,
    ):
        out[gid].append({"start": int(a), "end": int(b), "center": int(p)})
    for peaks in out.values():
        peaks.sort(key=itemgetter("start"))
    return dict(out)


def _catalog_sites_table(
    genes_df: pd.DataFrame,
    annotated_by_gene: dict[str, list[int]],
    *,
    cluster_window: int,
) -> pd.DataFrame:
    """Annotated sites: each gene's transcript ends no more than ``cluster_window`` apart, one per cluster."""
    half = cluster_window // 2
    rows: list[dict] = []
    for gene_id, chrom, strand in zip(
        genes_df.index.astype(str),
        genes_df["chrom"].astype(str),
        genes_df["strand"].astype(str),
        strict=True,
    ):
        clusters: list[list[int]] = []
        for pos in annotated_by_gene.get(gene_id, ()):
            if clusters and pos - clusters[-1][-1] <= cluster_window:
                clusters[-1].append(pos)
            else:
                clusters.append([pos])
        for c in clusters:
            rows.append({
                "gene_id": gene_id, "chrom": chrom,
                "position": round(float(np.median(c))), "strand": strand,
                "n_annotated_ends": len(c), "window_start": c[0] - half, "window_end": c[-1] + half,
            })
    return pd.DataFrame(rows, columns=["gene_id", "chrom", "position", "strand", "n_annotated_ends",
                                       "window_start", "window_end"])


def _call_peaks(positions: list[int], *, half: int, min_reads_per_peak: int) -> list[dict]:
    """Fixed-width peaks, densest first.

    The position whose ``[p - half, p + half]`` window holds the most of the
    remaining ends becomes a peak with the ends in that window — among
    equally full windows, the position holding the most ends itself, then
    the leftmost; repeat while a window holds ``min_reads_per_peak``. A
    peak never spans more than ``2 * half`` bases, whatever the depth, so
    neighbouring sites do not chain into one.
    """
    uniq, counts = np.unique(np.asarray(positions, dtype=np.int64), return_counts=True)
    lo = np.searchsorted(uniq, uniq - half, side="left")
    hi = np.searchsorted(uniq, uniq + half, side="right")
    left = counts.copy()
    peaks: list[dict] = []
    while True:
        csum = np.concatenate([[0], np.cumsum(left)])
        window = np.where(left > 0, csum[hi] - csum[lo], 0)
        top = window.max()
        if top < min_reads_per_peak:
            break
        tied = np.flatnonzero(window == top)
        k = int(tied[np.argmax(left[tied])])
        members = np.flatnonzero(left[lo[k]:hi[k]]) + lo[k]
        peaks.append({"start": int(uniq[members[0]]), "end": int(uniq[members[-1]]), "center": int(uniq[k])})
        left[lo[k]:hi[k]] = 0
    return sorted(peaks, key=lambda p: p["start"])


def _assign_to_peak(pos: int, peaks: list[dict], peak_starts: list[int] | None = None) -> int | None:
    """Return the peak whose window holds ``pos``: the nearest centre (then the first) when several do."""
    limit = bisect_right(peak_starts, pos) if peak_starts is not None else len(peaks)
    best, best_d = None, None
    for i in range(limit - 1, -1, -1):
        peak = peaks[i]
        if peak["start"] <= pos <= peak["end"]:
            d = abs(pos - peak["center"])
            if best_d is None or d < best_d or (d == best_d and (best is None or i < best)):
                best, best_d = i, d
    return best


def _nearest_distance(pos: int, annotated: list[int]) -> float:
    """Signed bp from ``pos`` to the nearest annotated position; NaN without annotation."""
    if not annotated:
        return float("nan")
    return float(min((pos - a for a in annotated), key=abs))
