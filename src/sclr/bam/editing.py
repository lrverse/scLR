"""Recover per-(cell, site) RNA-editing counts from an upstream BAM.

For each editing site, reads are pileup-collected, grouped by
``(cell, UMI)``, and majority-voted A vs G (or T vs C on the minus
strand) — one molecule, one vote — then summed per (cell, site).

Mirrors SiT's ``extract_editing_ratios.py::process_one_site`` (default
per-UMI path) byte-for-byte: the vote is restricted to the target
``(u_base, e_base)`` pair, so noise bases (N, sequencing-error C/T on a
+ strand A→G site, etc.) do NOT participate in the vote and do NOT
create artificial ties with the target bases. The RN filter still
counts all BC/MAPQ-passed reads (matching sicelore-2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr.bam._bc import build_bam_bc_to_cell_from_obs
from sclr.bam._resolve import resolve_bam_slices
from sclr.bam._io import BamHandle, open_bam
from sclr.bam._umi import umi_majority_vote
from sclr.bam.pileup import pileup
from lrdata import LongData



VAR_EDITING_COLS: tuple[str, ...] = (
    "chrom",
    "pos",
    "strand",
    "ref_base",
    "alt_base",
    "gene_id",
    "transcript_ids",
    "region",
    "coverage_min",
)


# Per-strand (unedited_base, edited_base) for A-to-I editing. APOBEC
# C-to-U editing would use a different pair — when scLR adds C-to-U
# support, wire this off ``sites['ref_base']`` instead of strand alone.
_AG_STRAND_TO_BASES: dict[str, tuple[str, str]] = {
    "+": ("A", "G"),
    "-": ("T", "C"),
}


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
    """Walk the BAM(s) and produce / attach ``mod["editing"]``.

    Algorithm (per :func:`sclr.bam.pileup.pileup` + :func:`umi_majority_vote`):

      1. For each site, fetch overlapping reads.
      2. Group reads by ``(cell, UMI)``. Each cluster votes A vs G
         (or T vs C on minus strand) by majority.
      3. Sum molecule votes per cell → ``edited[cell, site]`` and
         ``unedited[cell, site]``.
      4. Ratio = edited / (edited + unedited); NaN where total < ``min_coverage``.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. Cells come from ``ldata.mod["gene"].obs_names``.
    sites
        DataFrame of editing sites with at least columns ``chrom``,
        ``pos`` (1-based), ``strand``. Optional informational columns
        ``gene_id``, ``transcript_ids``, ``region``, ``ref_base``,
        ``alt_base`` are carried through to ``var``. Row index becomes
        ``var_names``; if missing or non-unique, a canonical
        ``"<chrom>:<pos>:<strand>:<ref>><alt>"`` ID is synthesized.
    cb_tag, ub_tag
        Per-source SAM tag names: ``CB``/``UB`` for 10x;
        ``BC``/``U8`` for sicelore-2.
    min_mapq
        Skip reads below this MAPQ.
    min_reads_per_umi
        Drop (cell, UMI) clusters with fewer than this many reads at
        the site (sicelore-2 RN filter). RN counts ALL reads that
        passed BC/flag/MAPQ filters, including reads with a deletion at
        the editing position — only the *vote* is restricted to reads
        with a callable base.
    min_coverage
        Cells with fewer than this many MOLECULES (edited + unedited)
        at a site get NaN in ``.X``.
    write
        When True (default), attach the resulting AnnData as
        ``ldata.mod["editing"]`` in place. Always returns the AnnData
        regardless.

    Returns
    -------
    AnnData
        The editing modality (cells × sites). Shape ``(ldata.n_obs,
        len(sites))``.

    Raises
    ------
    ValueError
        ``sites`` is missing required columns; BAM provenance is missing;
        cell-barcode collisions in ``ldata.obs["raw_barcode"]``.
    FileNotFoundError
        A BAM path doesn't exist.
    """
    if isinstance(sites, pd.DataFrame) and sites.empty:
        raise ValueError(
            "recover_editing_from_bam: `sites` DataFrame is empty."
        )
    sites = _normalize_sites(sites)

    _slices = resolve_bam_slices(ldata, sample_col=sample_col)

    paths = [_slc.path for _slc in _slices]
    cells = list(ldata.mod["gene"].obs_names)
    bam_bc_to_cell = build_bam_bc_to_cell_from_obs(ldata.obs, cells=cells)
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    n_cells = len(cells)
    n_sites = len(sites)

    # Accumulators across BAM files (per-flowcell summation).
    edited = sp.lil_matrix((n_cells, n_sites), dtype=np.int32)
    unedited = sp.lil_matrix((n_cells, n_sites), dtype=np.int32)
    metrics: dict[str, int] = {}

    for bam_path in paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            for sp_pileup in pileup(
                bh,
                sites,
                bam_bc_to_cell=bam_bc_to_cell,
                min_mapq=min_mapq,
            ):
                _accumulate_site(
                    sp_pileup,
                    edited=edited,
                    unedited=unedited,
                    cell_to_idx=cell_to_idx,
                    min_reads_per_umi=min_reads_per_umi,
                    metrics=metrics,
                )

    edited_csr = sp.csr_matrix(edited)
    unedited_csr = sp.csr_matrix(unedited)
    total = edited_csr.astype(np.float32) + unedited_csr.astype(np.float32)
    total_dense = np.asarray(total.todense(), dtype=np.float32)
    edited_dense = np.asarray(edited_csr.todense(), dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = edited_dense / total_dense
    ratio[total_dense < float(min_coverage)] = np.nan
    ratio = ratio.astype(np.float32, copy=False)

    var = _build_editing_var(sites, edited_csr, unedited_csr)
    obs = pd.DataFrame(index=pd.Index(cells, name=None))

    adata = AnnData(
        X=ratio,
        obs=obs,
        var=var,
        layers={"edited": edited_csr, "unedited": unedited_csr},
    )
    adata.uns["recover_metrics"] = metrics

    if write:
        ldata.mod["editing"] = adata
    return adata


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _normalize_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``sites`` has ``chrom``/``pos``/``strand`` and unique index.

    Synthesizes a canonical ``"<chrom>:<pos>:<strand>:<ref>><alt>"``
    index when the input one is non-unique. Default ref/alt: A>G.
    Does NOT mutate the caller's frame.
    """
    sites = sites.copy()
    for col in ("chrom", "pos", "strand"):
        if col not in sites.columns:
            raise ValueError(
                f"recover_editing_from_bam: `sites` missing required "
                f"column {col!r}. Have: {list(sites.columns)!r}."
            )
    sites["chrom"] = sites["chrom"].astype(str)
    sites["pos"] = sites["pos"].astype(int)
    sites["strand"] = sites["strand"].astype(str)
    if "ref_base" not in sites.columns:
        sites["ref_base"] = "A"
    if "alt_base" not in sites.columns:
        sites["alt_base"] = "G"

    if (not sites.index.is_unique) or sites.index.name == "":
        sites = sites.reset_index(drop=True)
    if not sites.index.is_unique or sites.index.dtype.kind in "iu":
        sites.index = pd.Index(
            [
                f"{c}:{p}:{s}:{r}>{a}"
                for c, p, s, r, a in zip(
                    sites["chrom"],
                    sites["pos"],
                    sites["strand"],
                    sites["ref_base"],
                    sites["alt_base"],
                )
            ],
            name=None,
        )
        if not sites.index.is_unique:
            raise ValueError(
                "recover_editing_from_bam: even the canonical site IDs "
                "are non-unique — your sites table has duplicate "
                "(chrom, pos, strand, ref, alt) tuples. Deduplicate first."
            )
    return sites


def _build_editing_var(
    sites: pd.DataFrame,
    edited: sp.csr_matrix,
    unedited: sp.csr_matrix,
) -> pd.DataFrame:
    """Compose the ``editing.var`` DataFrame from sites + per-site totals."""
    var = pd.DataFrame(index=pd.Index(sites.index, name=None))
    for col in VAR_EDITING_COLS:
        if col in sites.columns:
            var[col] = sites[col].to_numpy()
    var["chrom"] = sites["chrom"].to_numpy()
    var["pos"] = sites["pos"].to_numpy()
    var["strand"] = sites["strand"].to_numpy()
    var["ref_base"] = sites["ref_base"].to_numpy()
    var["alt_base"] = sites["alt_base"].to_numpy()
    if "gene_id" not in var.columns:
        var["gene_id"] = ""
    if "transcript_ids" not in var.columns:
        var["transcript_ids"] = ""
    if "region" not in var.columns:
        var["region"] = ""
    # coverage_min := minimum (across cells) of (edited + unedited) per site.
    # 0 means at least one cell had no callable molecule at this site.
    total = edited.astype(np.int64) + unedited.astype(np.int64)
    total_dense = np.asarray(total.todense(), dtype=np.int64)
    var["coverage_min"] = total_dense.min(axis=0)
    # Preserve column ordering from the contract.
    ordered = [c for c in VAR_EDITING_COLS if c in var.columns]
    return var[ordered]


def _accumulate_site(
    sp_pileup,
    *,
    edited: sp.lil_matrix,
    unedited: sp.lil_matrix,
    cell_to_idx: dict[str, int],
    min_reads_per_umi: int,
    metrics: dict[str, int],
) -> None:
    """Per-site: majority-vote over UMIs and write into the (cell, site) matrices.

    To match SiT's ``process_one_site`` semantics, the per-UMI evidence
    is restricted to the strand-appropriate target pair
    ``(u_base, e_base)`` BEFORE voting. Bases outside the pair (e.g. N
    on a + strand A→G site, sequencing errors) are dropped and do not
    create artificial ties with the target bases. ``umi_read_totals``
    is untouched — the RN filter still counts every read that passed
    BC / MAPQ / flag filters (sicelore-2 convention).
    """
    if sp_pileup.strand not in _AG_STRAND_TO_BASES:
        # _normalize_sites already validates strand membership, but the
        # pileup primitive can yield empty results for unmapped chroms.
        for k, v in sp_pileup.metrics.items():
            metrics[k] = metrics.get(k, 0) + v
        return
    u_base, e_base = _AG_STRAND_TO_BASES[sp_pileup.strand]
    site_col = sp_pileup.site_idx
    target_bases = {u_base, e_base}

    # Filter evidence to only target-pair bases. Empty (cell, umi)
    # entries are kept so umi_majority_vote can tally them as
    # "umi_empty" — the RN filter still counts the original read
    # support via umi_read_totals.
    filtered_evidence: dict[tuple[str, str], dict[str, int]] = {}
    for key, outcomes in sp_pileup.umi_evidence.items():
        filtered_evidence[key] = {
            b: n for b, n in outcomes.items() if b in target_bases
        }

    vote = umi_majority_vote(
        filtered_evidence,
        min_reads_per_umi=min_reads_per_umi,
        umi_read_totals=sp_pileup.umi_read_totals,
    )
    for (cell, base), n in vote.counts.items():
        idx = cell_to_idx.get(cell)
        if idx is None:
            metrics["umi_unknown_cell"] = metrics.get("umi_unknown_cell", 0) + 1
            continue
        if base == u_base:
            unedited[idx, site_col] += n
        elif base == e_base:
            edited[idx, site_col] += n
        else:
            # umi_majority_vote was given only target-pair outcomes;
            # this branch is unreachable. Raise loudly so a future
            # refactor that broadens the filter does not silently
            # land non-target counts in the matrix.
            raise AssertionError(
                f"_accumulate_site: vote winner {base!r} is not in "
                f"target pair {target_bases!r}; caller bug."
            )
    for k, v in vote.metrics.items():
        metrics[k] = metrics.get(k, 0) + v
    for k, v in sp_pileup.metrics.items():
        metrics[k] = metrics.get(k, 0) + v
