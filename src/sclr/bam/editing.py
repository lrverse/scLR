"""Per-(cell, site) RNA-editing counts from an upstream BAM.

At each site the reads are grouped by (cell, UMI) and majority-voted A vs
G (T vs C on the minus strand): one molecule, one vote. Only the two target
bases take part in the vote; every read that passed the barcode / MAPQ
filters still counts toward the per-molecule read total.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr.bam._io import BamHandle, iter_reads, open_bam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._umi import umi_majority_vote

VAR_EDITING_COLS: tuple[str, ...] = (
    "chrom", "pos", "strand", "ref_base", "alt_base", "gene_id", "transcript_ids", "region", "coverage_min",
)

# (unedited, edited) base per strand for A-to-I editing.
_AG_STRAND_TO_BASES: dict[str, tuple[str, str]] = {"+": ("A", "G"), "-": ("T", "C")}


def recover_editing_from_bam(
    ldata: LongData,
    sites: pd.DataFrame,
    *,
    sample_col: str = "sample_name",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_reads_per_umi: int = 1,
    min_coverage: int = 1,
    write: bool = True,
) -> AnnData:
    """Count edited / unedited molecules per site and build ``mod["editing"]``.

    Parameters
    ----------
    ldata
        Container with BAM provenance; cells are ``ldata.mod["gene"].obs_names``.
    sites
        Columns ``chrom`` / ``pos`` (1-based) / ``strand``; optional
        ``gene_id``, ``transcript_ids``, ``region``, ``ref_base``,
        ``alt_base`` are carried into ``var``. A non-unique or integer
        index is replaced by ``"<chrom>:<pos>:<strand>:<ref>><alt>"``.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    cb_tag, ub_tag, min_mapq, min_reads_per_umi
        BAM tags, MAPQ floor and minimum reads per molecule.
    min_coverage
        ``X`` is NaN where a cell holds fewer molecules than this at a site.
    write
        Attach the result as ``ldata.mod["editing"]``.

    Returns
    -------
    AnnData
        Cells x sites: ``X`` = edited / (edited + unedited),
        ``layers["edited"]`` / ``["unedited"]`` and ``uns["recover_metrics"]``.
    """
    if sites.empty:
        msg = "`sites` is empty"
        raise ValueError(msg)
    sites = _normalize_sites(sites)
    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    strands = sites["strand"].to_numpy()

    edited = sp.lil_matrix((ctx.n_cells, len(sites)), dtype=np.int32)
    unedited = sp.lil_matrix((ctx.n_cells, len(sites)), dtype=np.int32)
    metrics: dict[str, int] = defaultdict(int)
    for bam_path in ctx.paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            for site_idx, evidence, read_totals, site_metrics in _pileup(
                bh, sites, bam_bc_to_cell=ctx.bc_map_for(bam_path), min_mapq=min_mapq,
            ):
                u_base, e_base = _AG_STRAND_TO_BASES[strands[site_idx]]
                target = {b: {k: n for k, n in o.items() if k in (u_base, e_base)} for b, o in evidence.items()}
                vote_counts, vote_metrics = umi_majority_vote(
                    target, min_reads_per_umi=min_reads_per_umi, umi_read_totals=read_totals,
                )
                for (cell, base), n in vote_counts.items():
                    (unedited if base == u_base else edited)[ctx.cell_to_idx[cell], site_idx] += n
                for k, v in (*vote_metrics.items(), *site_metrics.items()):
                    metrics[k] += v

    edited_csr, unedited_csr = sp.csr_matrix(edited), sp.csr_matrix(unedited)
    total = (edited_csr + unedited_csr).toarray().astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = edited_csr.toarray().astype(np.float32) / total
    ratio[total < float(min_coverage)] = np.nan

    adata = AnnData(
        X=ratio,
        obs=pd.DataFrame(index=pd.Index(ctx.cells, name=None)),
        var=_build_editing_var(sites, edited_csr, unedited_csr),
        layers={"edited": edited_csr, "unedited": unedited_csr},
    )
    adata.uns["recover_metrics"] = dict(metrics)
    if write:
        ldata.mod["editing"] = adata
    return adata


def _normalize_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """Typed ``chrom``/``pos``/``strand``/``ref_base``/``alt_base`` with a unique string index."""
    sites = sites.copy()
    missing = [c for c in ("chrom", "pos", "strand") if c not in sites.columns]
    if missing:
        msg = f"`sites` is missing required column(s) {missing!r}"
        raise ValueError(msg)
    sites["chrom"] = sites["chrom"].astype(str)
    sites["pos"] = sites["pos"].astype(int)
    sites["strand"] = sites["strand"].astype(str)
    bad = ~sites["strand"].isin(list(_AG_STRAND_TO_BASES))
    if bad.any():
        msg = f"{int(bad.sum())} site(s) have an unparseable strand (expected '+' or '-')"
        raise ValueError(msg)
    if "ref_base" not in sites.columns:
        sites["ref_base"] = "A"
    if "alt_base" not in sites.columns:
        sites["alt_base"] = "G"
    if not sites.index.is_unique or sites.index.dtype.kind in "iu":
        sites.index = pd.Index(
            [f"{c}:{p}:{s}:{r}>{a}" for c, p, s, r, a in zip(
                sites["chrom"], sites["pos"], sites["strand"], sites["ref_base"], sites["alt_base"], strict=False,
            )],
            name=None,
        )
        if not sites.index.is_unique:
            msg = "(chrom, pos, strand, ref, alt) tuples are not unique; deduplicate `sites` first"
            raise ValueError(msg)
    return sites


def _build_editing_var(sites: pd.DataFrame, edited: sp.csr_matrix, unedited: sp.csr_matrix) -> pd.DataFrame:
    var = pd.DataFrame(index=pd.Index(sites.index, name=None))
    for col in ("chrom", "pos", "strand", "ref_base", "alt_base"):
        var[col] = sites[col].to_numpy()
    for col in ("gene_id", "transcript_ids", "region"):
        var[col] = sites[col].to_numpy() if col in sites.columns else ""
    # minimum over cells of (edited + unedited): 0 means some cell has no callable molecule
    var["coverage_min"] = (edited.astype(np.int64) + unedited.astype(np.int64)).toarray().min(axis=0)
    return var[list(VAR_EDITING_COLS)]


def _pileup(
    bam: BamHandle,
    sites: pd.DataFrame,
    *,
    bam_bc_to_cell: dict[str, str],
    min_mapq: int = 0,
) -> Iterator[tuple[int, dict, dict, dict]]:
    """Per site: ``(site_idx, {(cell, umi): {base: n}}, {(cell, umi): n_reads}, metrics)``.

    ``n_reads`` counts every read that passed the filters, including reads
    with a deletion or skip at the site, which contribute no base. A site
    whose chromosome has no BAM contig yields empty evidence and
    ``metrics["site_skipped_no_chrom"] = 1``.
    """
    cmap = bam.chrom_map(sites["chrom"].unique().tolist())
    for site_idx, (chrom_user, pos1) in enumerate(zip(sites["chrom"], sites["pos"], strict=False)):
        bam_chrom = cmap.get(chrom_user)
        metrics: dict[str, int] = {}
        if bam_chrom is None:
            metrics["site_skipped_no_chrom"] = 1
            yield site_idx, {}, {}, metrics
            continue
        ref0 = int(pos1) - 1
        evidence: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
        read_totals: dict[tuple[str, str], int] = defaultdict(int)
        for read, cell, umi in iter_reads(
            bam, region=(bam_chrom, ref0, ref0 + 1), bam_bc_to_cell=bam_bc_to_cell,
            min_mapq=min_mapq, drop_no_umi=True, metrics=metrics,
        ):
            read_totals[(cell, umi)] += 1
            base = _base_at_ref_pos(read, ref0)
            if base is None:
                metrics["reads_with_deletion_or_skip"] = metrics.get("reads_with_deletion_or_skip", 0) + 1
                continue
            evidence[(cell, umi)][base] += 1
        yield site_idx, {k: dict(v) for k, v in evidence.items()}, dict(read_totals), metrics


def _base_at_ref_pos(read, ref0: int) -> str | None:
    """Upper-case query base aligned to 0-based ``ref0``; ``None`` at a deletion / skip or outside the read."""
    for qpos, rpos in read.get_aligned_pairs(matches_only=True):
        if rpos == ref0:
            seq = read.query_sequence
            if seq is None or qpos is None or qpos >= len(seq):
                return None
            return seq[qpos].upper()
        if rpos is not None and rpos > ref0:
            return None
    return None
