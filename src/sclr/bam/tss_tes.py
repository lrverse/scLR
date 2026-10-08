"""Per-(cell, TSS-or-TES peak) molecule counts from an upstream BAM.

Each molecule's 5' (or 3') end is the median over its reads of the
strand-appropriate alignment end; peaks are called de novo by greedy
clustering or assigned to annotated sites. The 5' end of a 3'-anchored
library (10x, Visium) is a truncation point, so use ``sites="annotated"``
for ``end="5p"`` on such data.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr.bam._io import iter_gene_reads
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids
from sclr.bam.apa import _proportion_within_gene

VAR_TSS_COLS: tuple[str, ...] = (
    "gene_id", "chrom", "tss_position", "strand", "peak_start", "peak_end",
    "n_supporting_reads", "distance_to_annotated_tss",
)
VAR_TES_COLS: tuple[str, ...] = tuple(c.replace("tss", "tes") for c in VAR_TSS_COLS)

__all__ = ["recover_tss_tes_from_bam"]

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
    write: bool = True,
) -> AnnData:
    """Count molecules per transcript-end peak and build ``mod["tss"]`` / ``mod["tes"]``.

    Parameters
    ----------
    ldata
        Container with a catalog and BAM provenance; cells are
        ``ldata.mod["gene"].obs_names``.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    end
        ``"5p"`` recovers transcription start sites into ``mod["tss"]``,
        ``"3p"`` transcription end sites into ``mod["tes"]``. The genomic
        end is chosen from the gene's strand, not the read's orientation.
    sites
        ``None`` calls peaks de novo. A DataFrame with ``gene_id`` /
        ``chrom`` / ``position`` (1-based) assigns molecules to the
        nearest listed site of their gene within ``cluster_window``;
        ``"annotated"`` builds that table from the catalog's transcript
        starts (or ends), clustered within ``cluster_window``.
    cluster_window
        Maximum gap (bp) between consecutive molecule ends in one de novo
        peak, or the capture radius of an annotated site.
    min_reads_per_peak
        Minimum molecules per de novo peak; annotated sites are kept at any support.
    min_reads_per_umi
        Minimum reads per molecule.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor.
    genes
        Catalog gene ids to process (default: all).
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
                               ("min_reads_per_umi", min_reads_per_umi, 1)):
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

    if isinstance(sites, str):
        if sites != "annotated":
            msg = f"sites={sites!r}; expected a DataFrame, the string 'annotated', or None"
            raise ValueError(msg)
        sites = _catalog_sites_table(cat, gene_list, end=end, cluster_window=cluster_window)
    elif sites is not None:
        missing = [c for c in ("gene_id", "chrom", "position") if c not in sites.columns]
        if missing:
            msg = f"annotated `sites` is missing column(s) {missing!r}"
            raise ValueError(msg)

    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    genes_df = cat.genes.loc[gene_list]
    strand_of = genes_df["strand"].astype(str).to_dict()
    chrom_of = genes_df["chrom"].astype(str).to_dict()
    metrics: dict[str, int] = defaultdict(int)

    # (gene, cell, UMI) -> end positions of its reads
    positions: dict[str, dict[tuple[str, str], list[int]]] = defaultdict(lambda: defaultdict(list))
    for gene_id, read, cell, umi in iter_gene_reads(
        ctx, genes_df, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
        dedupe_umi=False, drop_no_umi=True, metrics=metrics,
    ):
        positions[gene_id][(cell, umi)].append(_end_position(read, strand=strand_of[gene_id], end=end))
        metrics["reads_kept"] += 1

    pos_col, dist_col = f"{key}_position", f"distance_to_annotated_{key}"
    rows, cols, data, var_records = [], [], [], []
    for gene_id in gene_list:
        consensus: list[tuple[str, int]] = []
        for (cell, _umi), ends in positions.get(gene_id, {}).items():
            if len(ends) < min_reads_per_umi:
                metrics["umi_below_min_reads"] += 1
            else:
                consensus.append((cell, int(np.median(ends))))
        if not consensus:
            continue
        chrom, strand = chrom_of[gene_id], strand_of[gene_id]
        annotated = _annotated_end_positions(cat, gene_id, end=end)
        if sites is None:
            peaks = _greedy_peaks([p for _, p in consensus], cluster_window=cluster_window,
                                  min_reads_per_peak=min_reads_per_peak)
        else:
            peaks = _annotated_peaks_for_gene(sites, gene_id, cluster_window=cluster_window)
        per_peak: list[dict[str, int]] = [defaultdict(int) for _ in peaks]
        for cell, pos in consensus:
            k = _assign_to_peak(pos, peaks)
            if k is None:
                metrics["molecule_outside_peaks"] += 1
            else:
                per_peak[k][cell] += 1
        for peak, cell_counts in zip(peaks, per_peak, strict=False):
            if not cell_counts:
                continue
            col = len(var_records)
            var_records.append({
                "site_id": f"{gene_id}:{key}:{peak['center']}:{strand}",
                "gene_id": gene_id, "chrom": chrom, pos_col: int(peak["center"]), "strand": strand,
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
        layers={"counts": X.copy(), "proportion": _proportion_within_gene(X, var["gene_id"].astype(str).to_numpy())},
    )
    ad.uns["recover_metrics"] = dict(metrics)
    if write:
        ldata.mod[key] = ad
    return ad


def _catalog_sites_table(catalog, gene_list: Sequence[str], *, end: _END_MODE, cluster_window: int) -> pd.DataFrame:
    """Annotated sites from the catalog: each gene's transcript starts (or ends), clustered within ``cluster_window``."""
    rows: list[dict] = []
    for gene_id in gene_list:
        clusters: list[list[int]] = []
        for pos in _annotated_end_positions(catalog, gene_id, end=end):
            if clusters and pos - clusters[-1][-1] <= cluster_window:
                clusters[-1].append(pos)
            else:
                clusters.append([pos])
        for c in clusters:
            rows.append({
                "gene_id": gene_id, "chrom": str(catalog.genes.loc[gene_id, "chrom"]),
                "position": round(float(np.median(c))), "strand": str(catalog.genes.loc[gene_id, "strand"]),
                "n_annotated_ends": len(c),
            })
    return pd.DataFrame(rows, columns=["gene_id", "chrom", "position", "strand", "n_annotated_ends"])


def _end_position(read, *, strand: str, end: _END_MODE) -> int:
    """1-based genomic position of the molecule's chosen end: the first aligned base when the end is on the left."""
    if (end == "5p" and strand == "+") or (end == "3p" and strand == "-"):
        return int(read.reference_start) + 1
    return int(read.reference_end)


def _greedy_peaks(positions: list[int], *, cluster_window: int, min_reads_per_peak: int) -> list[dict]:
    """Sorted positions split where consecutive ones are more than ``cluster_window`` apart."""
    peaks: list[dict] = []
    cluster: list[int] = []
    for p in sorted(positions):
        if cluster and p - cluster[-1] > cluster_window:
            peaks.append(cluster)
            cluster = []
        cluster.append(p)
    if cluster:
        peaks.append(cluster)
    return [
        {"start": int(min(c)), "end": int(max(c)), "center": int(np.median(c))}
        for c in peaks if len(c) >= min_reads_per_peak
    ]


def _annotated_peaks_for_gene(sites: pd.DataFrame, gene_id: str, *, cluster_window: int) -> list[dict]:
    """One peak of radius ``cluster_window // 2`` around each listed site of ``gene_id``."""
    half = cluster_window // 2
    pos = sites.loc[sites["gene_id"].astype(str) == str(gene_id), "position"].astype(int)
    return [{"start": p - half, "end": p + half, "center": p} for p in pos]


def _assign_to_peak(pos: int, peaks: list[dict]) -> int | None:
    for i, peak in enumerate(peaks):
        if peak["start"] <= pos <= peak["end"]:
            return i
    return None


def _annotated_end_positions(catalog, gene_id: str, *, end: _END_MODE) -> list[int]:
    """Sorted distinct transcript starts (or ends) of ``gene_id``, 1-based."""
    tx = catalog.transcripts
    sub = tx[tx["gene_id"].astype(str) == str(gene_id)]
    if sub.empty:
        return []
    strand = str(catalog.genes.loc[gene_id, "strand"])
    col = "start" if (end == "5p" and strand == "+") or (end == "3p" and strand == "-") else "end"
    return sorted(set(sub[col].astype(int).tolist()))


def _nearest_distance(pos: int, annotated: list[int]) -> float:
    """Signed bp from ``pos`` to the nearest annotated position; NaN without annotation."""
    if not annotated:
        return float("nan")
    return float(min((pos - a for a in annotated), key=abs))
