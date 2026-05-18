"""Strand-aware per-(cell, site) base-call pileup.

Given a BAM and a sites table (``chrom`` / ``pos`` 1-based / ``strand``),
collect per-(cell, site) base calls and return them either as raw
per-read evidence (suitable for feeding into :func:`umi_majority_vote`)
or as already-tallied per-molecule counts.

Strand awareness matters because the BAM stores
``read.query_sequence`` in forward-strand orientation regardless of
the read's own ``is_reverse`` flag. For a gene on the minus strand,
the mRNA's A and G appear as T and C on the reference, so:

  + strand:  unedited base = 'A', edited base = 'G'
  - strand:  unedited base = 'T', edited base = 'C'

This module knows nothing about editing biology specifically — it just
computes per-(cell, site) base evidence. The mapping (A,G) → edited /
unedited lives in :mod:`sclr.bam.editing`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from sclr._exceptions import ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._chrom import build_chrom_map
from sclr.bam._io import BamHandle


@dataclass(slots=True)
class SitePileup:
    """Per-(cell, site) base evidence at a single genomic position.

    Attributes
    ----------
    site_idx
        Row index of the site in the input table.
    chrom_user, chrom_bam, pos1, strand
        Site coordinates as supplied by the caller, plus the BAM-side
        contig name actually used for fetching.
    umi_evidence
        ``{(cell, umi) -> {base -> n_reads}}`` — feed directly to
        :func:`sclr.bam._umi.umi_majority_vote`. Bases are upper-case
        single-character strings ('A','C','G','T','N').
    umi_read_totals
        ``{(cell, umi) -> n_reads_total}`` — count of all reads that
        passed BC/flag/MAPQ filters at this site, INCLUDING reads with a
        deletion / N-skip at the site (those contribute to ``RN`` but
        not to the base vote, matching sicelore-2 semantics).
    metrics
        Per-site bookkeeping: reads_total, reads_skipped_*,
        reads_no_bc, reads_no_umi, reads_bc_filtered,
        reads_with_deletion_or_skip.
    """

    site_idx: int
    chrom_user: str
    chrom_bam: str
    pos1: int
    strand: str
    umi_evidence: dict[tuple[str, str], dict[str, int]] = field(default_factory=dict)
    umi_read_totals: dict[tuple[str, str], int] = field(default_factory=dict)
    metrics: dict[str, int] = field(default_factory=dict)


def pileup(
    bam: BamHandle,
    sites: pd.DataFrame,
    *,
    bam_bc_to_cell: dict[str, str],
    min_mapq: int = 0,
    pos_col: str = "pos",
    chrom_col: str = "chrom",
    strand_col: str = "strand",
) -> Iterator[SitePileup]:
    """Yield one :class:`SitePileup` per row in ``sites``.

    Parameters
    ----------
    bam
        Open :class:`BamHandle` (indexed BAM required for fetch).
    sites
        DataFrame with at least the columns ``chrom``, ``pos`` (1-based
        genomic position), and ``strand``. Row order is preserved as
        ``site_idx``. Sites whose ``chrom`` doesn't map to a BAM contig
        yield a :class:`SitePileup` with empty evidence and
        ``metrics['site_skipped_no_chrom']=1``.
    bam_bc_to_cell
        Result of :func:`sclr.bam._bc.build_bam_bc_to_cell`. Reads
        whose CB-tag value is not in the map are skipped.
    min_mapq
        Skip reads below this mapping quality.
    pos_col, chrom_col, strand_col
        Override column names if the input table uses different
        spellings. Strand values must be exactly ``"+"`` or ``"-"``;
        anything else triggers an explicit error per-site (we refuse
        to guess).

    Yields
    ------
    SitePileup
        One per row in ``sites``. Use :func:`sclr.bam._umi.umi_majority_vote`
        to turn ``umi_evidence`` into per-molecule counts.
    """
    for col in (chrom_col, pos_col, strand_col):
        if col not in sites.columns:
            raise ValidationError(
                f"pileup: sites DataFrame missing required column {col!r}. "
                f"Have: {list(sites.columns)!r}."
            )

    distinct_chroms = sites[chrom_col].astype(str).unique().tolist()
    cmap = bam.chrom_map(distinct_chroms)
    cb_tag = bam.cb_tag
    ub_tag = bam.ub_tag
    af = bam.af

    for site_idx, row in enumerate(sites.itertuples(index=False)):
        chrom_user = str(getattr(row, chrom_col))
        pos1 = int(getattr(row, pos_col))
        strand = str(getattr(row, strand_col))
        chrom_bam = cmap.get(chrom_user)

        sp = SitePileup(
            site_idx=site_idx,
            chrom_user=chrom_user,
            chrom_bam=chrom_bam if chrom_bam is not None else "",
            pos1=pos1,
            strand=strand,
        )
        if chrom_bam is None:
            sp.metrics["site_skipped_no_chrom"] = 1
            yield sp
            continue
        if strand not in ("+", "-"):
            raise ValidationError(
                f"pileup: site_idx={site_idx} has unparseable strand "
                f"{strand!r}. Expected '+' or '-'. Fix the sites table; "
                f"we do not infer strand."
            )

        ref0 = pos1 - 1
        evidence: dict[tuple[str, str], dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        umi_total: dict[tuple[str, str], int] = defaultdict(int)
        m = sp.metrics

        for read in af.fetch(chrom_bam, ref0, ref0 + 1):
            m["reads_total"] = m.get("reads_total", 0) + 1
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                m["reads_skipped_flag"] = m.get("reads_skipped_flag", 0) + 1
                continue
            if read.mapping_quality < min_mapq:
                m["reads_skipped_mapq"] = m.get("reads_skipped_mapq", 0) + 1
                continue
            try:
                bc_raw = read.get_tag(cb_tag)
            except KeyError:
                m["reads_no_bc"] = m.get("reads_no_bc", 0) + 1
                continue
            cell = bam_bc_to_cell.get(bc_raw)
            if cell is None:
                m["reads_bc_filtered"] = m.get("reads_bc_filtered", 0) + 1
                continue
            try:
                umi = read.get_tag(ub_tag)
            except KeyError:
                m["reads_no_umi"] = m.get("reads_no_umi", 0) + 1
                continue

            umi_total[(cell, umi)] += 1

            base = _base_at_ref_pos(read, ref0)
            if base is None:
                m["reads_with_deletion_or_skip"] = (
                    m.get("reads_with_deletion_or_skip", 0) + 1
                )
                continue
            evidence[(cell, umi)][base] += 1

        sp.umi_evidence = {k: dict(v) for k, v in evidence.items()}
        sp.umi_read_totals = dict(umi_total)
        yield sp


def _base_at_ref_pos(read, ref0: int) -> str | None:
    """Return the query base aligned to 0-based reference position ``ref0``.

    Returns ``None`` if the read has a deletion or N-skip at that
    reference position (no aligned query base), or the position is
    outside the read's aligned span.

    Implementation note: :meth:`pysam.AlignedSegment.get_aligned_pairs`
    with ``matches_only=True`` returns only positions where both query
    and ref consume a base (CIGAR M/=/X) — exactly what we want to
    exclude deletions (D) and ref-skips (N).
    """
    for qpos, rpos in read.get_aligned_pairs(matches_only=True):
        if rpos == ref0:
            seq = read.query_sequence
            if seq is None or qpos is None or qpos >= len(seq):
                return None
            return seq[qpos].upper()
        if rpos is not None and rpos > ref0:
            return None
    return None
