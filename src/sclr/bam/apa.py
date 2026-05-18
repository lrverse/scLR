"""Recover per-(cell, polyA-site) usage counts from an upstream BAM.

Algorithm (DESIGN §7.2 + Principle 4):

  1. For every read passing CB/UMI/MAPQ filters, take its 3' alignment
     end (the cleavage proxy: ``reference_end - 1`` for + strand,
     ``reference_start`` for − strand — long-read aligners use the
     forward-orientation coords).
  2. For each polyA-site row (``chrom``, ``polya_position``, ``strand``,
     ``window``), assign reads whose 3' end falls inside the window.
     A read can claim AT MOST ONE site — the nearest one in the same
     window (ties → lower ``site_idx``).
  3. Group reads by ``(cell, UMI)``. Majority-vote which site this
     molecule supports. (One molecule supports one cleavage site, but
     reads from the same UMI may map slightly differently due to
     poly-A homopolymer slippage.)
  4. Sum molecule votes per (cell, site) → ``mod["apa"].X``.

The result follows the v0.1.0b1 contract:

  - ``.X``: cells × polyA-sites, sparse int32 counts.
  - ``layers["counts"]``: alias of ``.X`` (scanpy convention).
  - ``layers["proportion"]``: per (cell, gene) normalized fraction —
    each gene's polyA-sites sum to 1 per cell (0/0 → 0).
  - ``var`` columns: ``gene_id``, ``chrom``, ``polya_position``,
    ``strand``, ``utr_length`` (NaN unless catalog supplies),
    ``ip_motif`` (False unless user supplies).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._constants import APA, VAR_APA_COLS
from sclr._exceptions import ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import BamHandle, iter_reads, open_bam
from sclr.bam._umi import collect_umi_evidence, umi_majority_vote
from sclr.core.longdata import LongData


_REQUIRED_SITE_COLS = ("chrom", "polya_position", "strand")


def recover_apa_from_bam(
    ldata: LongData,
    bam_paths: str | Path | dict[str, str | Path] | Iterable[str | Path],
    sites: pd.DataFrame,
    *,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    min_reads_per_umi: int = 1,
    window: int = 25,
    write: bool = True,
) -> AnnData:
    """Walk BAM(s), assign reads to polyA sites, produce ``mod["apa"]``.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. Cells come from ``ldata.gene.obs_names``.
    bam_paths
        Single path, iterable of paths, or ``{label -> path}`` dict.
        Multiple BAMs are SUMMED (per-flowcell aggregation).
    sites
        DataFrame with required columns ``chrom`` / ``polya_position``
        (1-based genomic cleavage coord) / ``strand``. Optional columns
        ``gene_id``, ``utr_length``, ``ip_motif``, ``window`` (per-site
        override of the global ``window``). Row index becomes ``var_names``;
        non-unique indices are replaced by ``"<chrom>:<pos>:<strand>"``.
    cb_tag, ub_tag, bc_strip_regex, min_mapq, min_reads_per_umi
        See :func:`sclr.bam.editing.recover_editing_from_bam`.
    window
        ± bp tolerance for assigning a read's 3' end to a polyA site.
        Reads outside every window are ignored. Default 25 matches the
        SCALPEL / Polyhmm tolerance for ONT cleavage-site assignment.
    write
        Attach result as ``ldata.mod["apa"]`` when True (default).

    Returns
    -------
    AnnData
        Cells × polyA-sites (sparse int32 .X; counts + proportion layers).
    """
    if isinstance(sites, pd.DataFrame) and sites.empty:
        raise ValidationError(
            "recover_apa_from_bam: `sites` DataFrame is empty."
        )
    sites = _normalize_apa_sites(sites)

    paths = _coerce_bam_paths(bam_paths)
    cells = list(ldata.gene.obs_names)
    bam_bc_to_cell = build_bam_bc_to_cell(cells, strip_regex=bc_strip_regex)
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    n_cells = len(cells)
    n_sites = len(sites)

    # Pre-index sites by (bam_chrom, strand) so each read does one
    # bucket lookup, not a full-table scan.
    per_site_window = (
        sites["window"].astype(int).to_numpy()
        if "window" in sites.columns
        else np.full(n_sites, int(window), dtype=int)
    )
    sites_by_chrom_strand: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(
        list
    )
    for i, (ch, pos, st) in enumerate(
        zip(sites["chrom"], sites["polya_position"], sites["strand"])
    ):
        sites_by_chrom_strand[(str(ch), str(st))].append((int(pos), i))
    # Sort each bucket by position for binary-search closest assignment.
    for k in sites_by_chrom_strand:
        sites_by_chrom_strand[k].sort()

    counts = sp.lil_matrix((n_cells, n_sites), dtype=np.int32)
    metrics: dict[str, int] = defaultdict(int)

    for bam_path in paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            # Build chrom map from BAM contigs back to our sites table:
            # we walk reads from chrom-bam, so we need to invert
            # (chrom_user -> chrom_bam) from build_chrom_map.
            distinct_user_chroms = sites["chrom"].astype(str).unique().tolist()
            chrom_map = bh.chrom_map(distinct_user_chroms)
            bam_to_user = {
                v: u for u, v in chrom_map.items() if v is not None
            }
            for bam_chrom in bam_to_user:
                user_chrom = bam_to_user[bam_chrom]
                _process_apa_chrom(
                    bh,
                    bam_chrom=bam_chrom,
                    user_chrom=user_chrom,
                    sites_by_chrom_strand=sites_by_chrom_strand,
                    per_site_window=per_site_window,
                    bam_bc_to_cell=bam_bc_to_cell,
                    cell_to_idx=cell_to_idx,
                    min_mapq=min_mapq,
                    min_reads_per_umi=min_reads_per_umi,
                    counts=counts,
                    metrics=metrics,
                )

    counts_csr = sp.csr_matrix(counts)
    proportion = _normalize_proportion_within_gene(counts_csr, sites)

    var = _build_apa_var(sites)
    obs = pd.DataFrame(index=pd.Index(cells, name=None))
    adata = AnnData(
        X=counts_csr,
        obs=obs,
        var=var,
        layers={"counts": counts_csr.copy(), "proportion": proportion},
    )
    adata.uns["recover_metrics"] = dict(metrics)

    if write:
        ldata.mod[APA] = adata
    return adata


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _coerce_bam_paths(bam_paths) -> list[Path]:
    if isinstance(bam_paths, (str, Path)):
        return [Path(bam_paths)]
    if isinstance(bam_paths, dict):
        if not bam_paths:
            raise ValidationError("recover_apa_from_bam: `bam_paths` dict is empty.")
        return [Path(v) for v in bam_paths.values()]
    out = [Path(p) for p in bam_paths]
    if not out:
        raise ValidationError("recover_apa_from_bam: `bam_paths` iterable is empty.")
    return out


def _normalize_apa_sites(sites: pd.DataFrame) -> pd.DataFrame:
    sites = sites.copy()
    for col in _REQUIRED_SITE_COLS:
        if col not in sites.columns:
            raise ValidationError(
                f"recover_apa_from_bam: `sites` missing required column "
                f"{col!r}. Have: {list(sites.columns)!r}."
            )
    sites["chrom"] = sites["chrom"].astype(str)
    sites["polya_position"] = sites["polya_position"].astype(int)
    sites["strand"] = sites["strand"].astype(str)
    bad = ~sites["strand"].isin(["+", "-"])
    if bad.any():
        raise ValidationError(
            f"recover_apa_from_bam: {int(bad.sum())} sites have unparseable "
            f"strand values (expected '+' or '-'). First offender: "
            f"{sites.loc[bad].iloc[0].to_dict()}"
        )

    if not sites.index.is_unique:
        sites.index = pd.Index(
            [
                f"{c}:{p}:{s}"
                for c, p, s in zip(
                    sites["chrom"], sites["polya_position"], sites["strand"]
                )
            ],
            name=None,
        )
        if not sites.index.is_unique:
            raise ValidationError(
                "recover_apa_from_bam: even (chrom, pos, strand) tuples "
                "are non-unique — deduplicate `sites` first."
            )
    return sites


def _build_apa_var(sites: pd.DataFrame) -> pd.DataFrame:
    var = pd.DataFrame(index=pd.Index(sites.index, name=None))
    var["chrom"] = sites["chrom"].to_numpy()
    var["polya_position"] = sites["polya_position"].to_numpy()
    var["strand"] = sites["strand"].to_numpy()
    var["gene_id"] = sites.get("gene_id", pd.Series([""] * len(sites))).to_numpy()
    if "utr_length" in sites.columns:
        var["utr_length"] = pd.to_numeric(sites["utr_length"], errors="coerce").to_numpy()
    else:
        var["utr_length"] = np.nan
    if "ip_motif" in sites.columns:
        var["ip_motif"] = sites["ip_motif"].astype(bool).to_numpy()
    else:
        var["ip_motif"] = False
    ordered = [c for c in VAR_APA_COLS if c in var.columns]
    return var[ordered]


def _normalize_proportion_within_gene(
    counts: sp.csr_matrix, sites: pd.DataFrame
) -> sp.csr_matrix:
    """Per-cell, per-gene polyA-site proportions (sum to 1 within gene)."""
    if "gene_id" not in sites.columns or sites["gene_id"].eq("").all():
        # No gene grouping → proportions are meaningless; return zeros.
        return sp.csr_matrix(counts.shape, dtype=np.float32)
    gene_ids = sites["gene_id"].astype(str).to_numpy()
    out = np.zeros(counts.shape, dtype=np.float32)
    dense = np.asarray(counts.todense(), dtype=np.float32)
    # Group columns by gene_id.
    by_gene: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(gene_ids):
        if g:
            by_gene[g].append(i)
    for cols in by_gene.values():
        block = dense[:, cols]
        row_sums = block.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            normalized = np.where(row_sums > 0, block / row_sums, 0.0)
        out[:, cols] = normalized
    return sp.csr_matrix(out)


def _process_apa_chrom(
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
    """One pass over reads on a given BAM contig, summing votes into ``counts``."""
    plus_sites = sites_by_chrom_strand.get((user_chrom, "+"), [])
    minus_sites = sites_by_chrom_strand.get((user_chrom, "-"), [])
    if not plus_sites and not minus_sites:
        return

    plus_positions = np.array([p for p, _ in plus_sites], dtype=np.int64) if plus_sites else None
    plus_indices = np.array([i for _, i in plus_sites], dtype=np.int64) if plus_sites else None
    minus_positions = np.array([p for p, _ in minus_sites], dtype=np.int64) if minus_sites else None
    minus_indices = np.array([i for _, i in minus_sites], dtype=np.int64) if minus_sites else None

    triples: list[tuple[str, str, int]] = []
    af = bh.af
    cb_tag = bh.cb_tag
    ub_tag = bh.ub_tag

    for read in af.fetch(bam_chrom):
        metrics["reads_total"] += 1
        if read.is_unmapped or read.is_secondary or read.is_supplementary:
            metrics["reads_skipped_flag"] += 1
            continue
        if read.mapping_quality < min_mapq:
            metrics["reads_skipped_mapq"] += 1
            continue
        try:
            bc_raw = read.get_tag(cb_tag)
        except KeyError:
            metrics["reads_no_bc"] += 1
            continue
        cell = bam_bc_to_cell.get(bc_raw)
        if cell is None:
            metrics["reads_bc_filtered"] += 1
            continue
        try:
            umi = read.get_tag(ub_tag)
        except KeyError:
            metrics["reads_no_umi"] += 1
            continue

        # The read's 3' end on the forward reference:
        #   + strand mRNA: reference_end - 1 (last aligned ref pos)
        #   - strand mRNA: reference_start
        # We trust the orientation tag (read.is_reverse) over the
        # site's strand because the BAM is the ground truth for what
        # the aligner thinks happened.
        if read.is_reverse:
            three_prime = read.reference_start
            positions = minus_positions
            indices = minus_indices
        else:
            ref_end = read.reference_end
            if ref_end is None:
                metrics["reads_no_ref_end"] += 1
                continue
            three_prime = ref_end - 1
            positions = plus_positions
            indices = plus_indices

        if positions is None:
            metrics["reads_no_site_on_strand"] += 1
            continue

        # Binary search: closest site by absolute distance, accept only
        # within per-site window.
        ip = int(np.searchsorted(positions, three_prime))
        candidates: list[int] = []
        if ip < len(positions):
            candidates.append(ip)
        if ip > 0:
            candidates.append(ip - 1)
        # Choose the closest within window.
        best_idx = -1
        best_d = None
        for cidx in candidates:
            site_pos = int(positions[cidx])
            site_idx = int(indices[cidx])
            d = abs(three_prime - site_pos)
            w = int(per_site_window[site_idx])
            if d <= w and (best_d is None or d < best_d):
                best_d = d
                best_idx = site_idx
        if best_idx < 0:
            metrics["reads_outside_window"] += 1
            continue

        triples.append((cell, umi, best_idx))

    if not triples:
        return

    evidence = collect_umi_evidence(triples)
    vote = umi_majority_vote(evidence, min_reads_per_umi=min_reads_per_umi)
    for (cell, site_idx), n in vote.counts.items():
        idx = cell_to_idx.get(cell)
        if idx is None:
            metrics["umi_unknown_cell"] += 1
            continue
        counts[idx, int(site_idx)] += n
    for k, v in vote.metrics.items():
        metrics[k] += v
