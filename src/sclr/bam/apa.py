"""Per-(cell, polyA site) molecule counts from an upstream BAM.

A read votes for the site nearest its 3' alignment end (within the site's
window); votes are collapsed per (cell, UMI) by majority.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr.bam._io import BamHandle, iter_reads, open_bam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._umi import collect_umi_evidence, umi_majority_vote

VAR_APA_COLS: tuple[str, ...] = ("gene_id", "chrom", "polya_position", "strand", "utr_length", "ip_motif")


def recover_apa_from_bam(
    ldata: LongData,
    sites: pd.DataFrame,
    *,
    sample_col: str = "sample_name",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_reads_per_umi: int = 1,
    window: int = 25,
    write: bool = True,
) -> AnnData:
    """Count molecules per polyA site and build ``mod["apa"]``.

    Parameters
    ----------
    ldata
        Container with BAM provenance; cells are ``ldata.mod["gene"].obs_names``.
    sites
        Columns ``chrom`` / ``polya_position`` (1-based cleavage
        coordinate) / ``strand``; optional ``gene_id``, ``utr_length``,
        ``ip_motif`` and a per-site ``window``. The index becomes
        ``var_names`` (``"<chrom>:<pos>:<strand>"`` when not unique).
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    cb_tag, ub_tag, min_mapq, min_reads_per_umi
        BAM tags, MAPQ floor and minimum reads per molecule.
    window
        Tolerance (bp) between a read's 3' end and a site.
    write
        Attach the result as ``ldata.mod["apa"]``.

    Returns
    -------
    AnnData
        Cells x sites, int32 ``X`` (also ``layers["counts"]``), per-gene
        ``layers["proportion"]`` and ``uns["recover_metrics"]``.
    """
    if sites.empty:
        msg = "`sites` is empty"
        raise ValueError(msg)
    sites = _normalize_apa_sites(sites)
    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    n_sites = len(sites)

    per_site_window = (
        sites["window"].astype(int).to_numpy() if "window" in sites.columns
        else np.full(n_sites, int(window), dtype=int)
    )
    by_chrom_strand: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for i, (ch, pos, st) in enumerate(zip(sites["chrom"], sites["polya_position"], sites["strand"], strict=False)):
        by_chrom_strand[(ch, st)].append((int(pos), i))
    for bucket in by_chrom_strand.values():
        bucket.sort()

    counts = sp.lil_matrix((ctx.n_cells, n_sites), dtype=np.int32)
    metrics: dict[str, int] = defaultdict(int)
    for bam_path in ctx.paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_map = bh.chrom_map(sites["chrom"].unique().tolist())
            for user_chrom, bam_chrom in chrom_map.items():
                if bam_chrom is not None:
                    _process_apa_chrom(
                        bh, bam_chrom=bam_chrom, user_chrom=user_chrom,
                        sites_by_chrom_strand=by_chrom_strand, per_site_window=per_site_window,
                        bam_bc_to_cell=ctx.bc_map_for(bam_path), cell_to_idx=ctx.cell_to_idx,
                        min_mapq=min_mapq, min_reads_per_umi=min_reads_per_umi,
                        counts=counts, metrics=metrics,
                    )

    counts_csr = sp.csr_matrix(counts)
    var = _build_apa_var(sites)
    adata = AnnData(
        X=counts_csr,
        obs=pd.DataFrame(index=pd.Index(ctx.cells, name=None)),
        var=var,
        layers={
            "counts": counts_csr.copy(),
            "proportion": _proportion_within_gene(counts_csr, var["gene_id"].astype(str).to_numpy()),
        },
    )
    adata.uns["recover_metrics"] = dict(metrics)
    if write:
        ldata.mod["apa"] = adata
    return adata


def _normalize_apa_sites(sites: pd.DataFrame) -> pd.DataFrame:
    sites = sites.copy()
    missing = [c for c in ("chrom", "polya_position", "strand") if c not in sites.columns]
    if missing:
        msg = f"`sites` is missing required column(s) {missing!r}"
        raise ValueError(msg)
    sites["chrom"] = sites["chrom"].astype(str)
    sites["polya_position"] = sites["polya_position"].astype(int)
    sites["strand"] = sites["strand"].astype(str)
    bad = ~sites["strand"].isin(["+", "-"])
    if bad.any():
        msg = f"{int(bad.sum())} site(s) have an unparseable strand (expected '+' or '-')"
        raise ValueError(msg)
    if not sites.index.is_unique:
        sites.index = pd.Index(
            [f"{c}:{p}:{s}" for c, p, s in zip(sites["chrom"], sites["polya_position"], sites["strand"], strict=False)], name=None,
        )
        if not sites.index.is_unique:
            msg = "(chrom, polya_position, strand) tuples are not unique; deduplicate `sites` first"
            raise ValueError(msg)
    return sites


def _build_apa_var(sites: pd.DataFrame) -> pd.DataFrame:
    var = pd.DataFrame(index=pd.Index(sites.index, name=None))
    var["gene_id"] = sites["gene_id"].to_numpy() if "gene_id" in sites.columns else ""
    for col in ("chrom", "polya_position", "strand"):
        var[col] = sites[col].to_numpy()
    var["utr_length"] = pd.to_numeric(sites["utr_length"], errors="coerce").to_numpy() if "utr_length" in sites.columns else np.nan
    var["ip_motif"] = sites["ip_motif"].astype(bool).to_numpy() if "ip_motif" in sites.columns else False
    return var[list(VAR_APA_COLS)]


def _proportion_within_gene(counts: sp.csr_matrix, gene_ids: np.ndarray) -> sp.csr_matrix:
    """Each site's share of its gene's counts per cell; sites without a gene id stay 0."""
    gene_ids = np.asarray(gene_ids, dtype=object)
    has_gene = gene_ids != ""
    if counts.shape[1] == 0 or not has_gene.any():
        return sp.csr_matrix(counts.shape, dtype=np.float32)
    codes, uniques = pd.factorize(gene_ids)
    site_to_gene = sp.csr_matrix(
        (np.ones(len(codes), dtype=np.float32), (np.arange(len(codes)), codes)), shape=(len(codes), len(uniques)),
    )
    gene_totals = (counts.astype(np.float32) @ site_to_gene).toarray()
    coo = counts.tocoo().astype(np.float32)
    denom = gene_totals[coo.row, codes[coo.col]]
    with np.errstate(divide="ignore", invalid="ignore"):
        data = np.where((denom > 0) & has_gene[coo.col], coo.data / denom, 0.0).astype(np.float32)
    return sp.csr_matrix((data, (coo.row, coo.col)), shape=counts.shape, dtype=np.float32)


def _process_apa_chrom(  # noqa: PLR0913
    bh: BamHandle,
    *,
    bam_chrom: str,
    user_chrom: str,
    sites_by_chrom_strand: dict[tuple[str, str], list[tuple[int, int]]],
    per_site_window: np.ndarray,
    bam_bc_to_cell: dict[str, str],
    cell_to_idx: dict[str, int],
    min_mapq: int,
    min_reads_per_umi: int,
    counts: sp.lil_matrix,
    metrics: dict[str, int],
) -> None:
    """One pass over the reads of a contig, voting into ``counts``."""
    by_strand = {}
    for strand in ("+", "-"):
        bucket = sites_by_chrom_strand.get((user_chrom, strand), [])
        if bucket:
            by_strand[strand] = (
                np.array([p for p, _ in bucket], dtype=np.int64), np.array([i for _, i in bucket], dtype=np.int64),
            )
    if not by_strand:
        return
    # fetch() returns every read overlapping the range, so bounding it by the
    # sites' windows loses no vote.
    positions_all = np.concatenate([p for p, _ in by_strand.values()])
    reach = int(per_site_window[np.concatenate([i for _, i in by_strand.values()])].max())
    fetch_start = max(0, int(positions_all.min()) - reach - 1)
    fetch_end = int(positions_all.max()) + reach + 2

    triples: list[tuple[str, str, int]] = []
    for read, cell, umi in iter_reads(
        bh, region=(bam_chrom, fetch_start, fetch_end), bam_bc_to_cell=bam_bc_to_cell,
        min_mapq=min_mapq, drop_no_umi=True, metrics=metrics,
    ):
        # 3' end on the forward reference: last aligned base on +, first on -.
        if read.is_reverse:
            three_prime, strand = read.reference_start, "-"
        else:
            if read.reference_end is None:
                metrics["reads_no_ref_end"] += 1
                continue
            three_prime, strand = read.reference_end - 1, "+"
        if strand not in by_strand:
            metrics["reads_no_site_on_strand"] += 1
            continue
        positions, indices = by_strand[strand]
        ip = int(np.searchsorted(positions, three_prime))
        best_idx, best_d = -1, None
        for cidx in [c for c in (ip, ip - 1) if 0 <= c < len(positions)]:
            site_idx = int(indices[cidx])
            d = abs(three_prime - int(positions[cidx]))
            if d <= int(per_site_window[site_idx]) and (best_d is None or d < best_d):
                best_d, best_idx = d, site_idx
        if best_idx < 0:
            metrics["reads_outside_window"] += 1
            continue
        triples.append((cell, umi, best_idx))

    if not triples:
        return
    vote_counts, vote_metrics = umi_majority_vote(collect_umi_evidence(triples), min_reads_per_umi=min_reads_per_umi)
    for (cell, site_idx), n in vote_counts.items():
        counts[cell_to_idx[cell], int(site_idx)] += n
    for k, v in vote_metrics.items():
        metrics[k] += v
