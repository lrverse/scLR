"""Per-transcript gene-body coverage profile (FLAMES base-depth-equivalent).

Mirrors FLAMES :R:`get_coverage` + :R:`sample_coverage`
(``mritchielab/FLAMES`` ``R/model_decay.R``) on the math:

  1. For every transcript with ``>= min_counts`` reads in the BAM,
     accumulate per-base read depth along the transcript's 5'→3' mRNA
     axis. Each aligned-block / exon overlap contributes ``+1`` to every
     mRNA position it covers (NOT a midpoint).
  2. Sample the depth vector at ``n_bins`` equally-spaced mRNA
     positions, ``round(linspace(1, mrna_len, n_bins)) - 1`` — FLAMES'
     ``round(seq(1, length(x), length.out = 100), 0)`` on its own
     1-based grid, then shifted to 0-based. Sampling a 0-based grid
     directly is *not* equivalent: half-to-even rounding makes the
     result depend on the offset at exact-half positions.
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

Blocks come from :func:`sclr.bam.aligned_blocks`, which splits an
alignment on CIGAR ``N`` only: a deletion is a gap the read aligns
*across*, so (unlike ``pysam.AlignedSegment.get_blocks``) it does not
punch spurious holes in the depth of indel-rich long reads.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from sclr.bam import (
    aligned_blocks,
    build_bam_bc_to_cell_from_obs,
    open_bam,
    require_pysam,
    resolve_bam_slices,
)
from lrdata import LongData


def coverage_profile(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    transcripts: Optional[Iterable[str]] = None,
    n_bins: int = 100,
    min_counts: int = 10,
    remove_UTR: bool = False,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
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
        BAM provenance must be registered via :meth:`LongData.add_bam`.
    sample_col
        ``obs`` column carrying the per-cell sample tag used to join
        against ``ldata.uns['bams']`` for BAM path resolution. Default
        ``"sample_name"``. Depth contributions from each sample's BAM
        are SUMMED across all samples (read counts sum in lockstep, so
        normalized depth stays comparable across multi-sample inputs).
    transcripts
        Subset of transcript IDs to profile. ``None`` (default) =
        every transcript in the catalog. Restricting the set is both
        faster and lighter: the BAM is only read over the requested
        loci.
    n_bins
        Number of equally-spaced mRNA positions to sample. Default 100
        matches FLAMES :R:`sample_coverage` (``length.out = 100``).
    min_counts
        Skip transcripts covered by fewer than this many distinct
        ``(cell, UMI)`` molecules. Default 10 — below this the curve is
        too noisy to interpret; must be ≥ 1, since depth is normalized by
        that count. Reads whose ``ub_tag`` is absent are never collapsed:
        each counts as its own molecule.
    remove_UTR
        When True, build the mRNA axis from ``catalog.cds`` instead of
        ``catalog.exons``, so only CDS positions are profiled. Requires
        ``catalog.cds``; raises if absent. Transcripts with no CDS entry
        (non-coding) have no CDS axis and are dropped with a warning.
    cb_tag, ub_tag, min_mapq
        Standard BAM-reader knobs. ``cb_tag``/``ub_tag`` are per-source:
        10x BAMs use ``CB``/``UB`` (the defaults), sicelore BAMs use
        ``BC``/``U8``.
    write
        When True, attach the result table to ``ldata.uns[key_added]``.
    key_added
        The ``uns`` key that table lands under. The returned DataFrame
        is the same object either way, so ``write=False`` is the
        read-only path rather than a different computation.
        Always returns the DataFrame.

    Returns
    -------
    pandas.DataFrame
        Long-form with columns ``tx_id``, ``bin`` (0..n_bins-1),
        ``depth`` (float32 in ``[0, 1]``: sampled per-base depth divided
        by per-tx molecule count), ``length_quartile`` (1..4 by
        transcript length). Use :func:`sclr.pl.gene_body_coverage` to
        plot.

    Raises
    ------
    ValueError
        No catalog; unknown transcript ids; ``remove_UTR`` without a CDS
        table; ``n_bins < 2``; ``min_counts < 1``; or no transcript
        reached ``min_counts``
        (the message reports how many alignments were walked, how many
        carried ``cb_tag`` and how many matched a cell, so the cause —
        wrong tag, wrong barcode set, wrong contig names, or genuinely
        thin coverage — is named rather than returned as an empty table).
    """
    require_pysam()
    if ldata.catalog is None:
        raise ValueError(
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
            raise ValueError(
                f"pp.coverage_profile: {len(unknown)} unknown transcripts "
                f"(first: {unknown[:3]!r})."
            )
    if remove_UTR and (cat.cds is None or cat.cds.empty):
        raise ValueError(
            "pp.coverage_profile: remove_UTR=True needs catalog.cds, "
            "but the catalog has no CDS table."
        )
    if n_bins < 2:
        raise ValueError(
            f"pp.coverage_profile: n_bins={n_bins}; expected ≥ 2."
        )
    if min_counts < 1:
        raise ValueError(
            f"pp.coverage_profile: min_counts={min_counts}; expected ≥ 1 — "
            f"depth is normalized by the molecule count, so an uncovered "
            f"transcript has no profile to report."
        )

    geo = _build_tx_geometry(cat, tx_subset, remove_UTR=remove_UTR)
    if not geo:
        raise ValueError(
            f"pp.coverage_profile: none of the {len(tx_subset)} requested "
            f"transcript(s) has usable "
            f"{'CDS' if remove_UTR else 'exon'} coordinates in the catalog."
        )

    n_tx = len(geo)
    sampled = np.zeros((n_tx, n_bins), dtype=np.int64)
    molecules = np.zeros(n_tx, dtype=np.int64)
    clusters = _cluster_by_locus(geo)

    walked = _WalkStats()
    for slc in resolve_bam_slices(ldata, sample_col=sample_col):
        bam_bc_to_cell = build_bam_bc_to_cell_from_obs(
            ldata.obs, cells=slc.cells,
        )
        with open_bam(slc.path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_map = bh.chrom_map({chrom for chrom, _ in clusters})
            for chrom, txs in clusters:
                bam_chrom = chrom_map.get(chrom)
                if bam_chrom is None:
                    walked.unmapped_chroms.add(chrom)
                    continue
                _accumulate_cluster(
                    bh.af, bam_chrom, txs,
                    bam_bc_to_cell=bam_bc_to_cell,
                    cb_tag=cb_tag, ub_tag=ub_tag,
                    min_mapq=min_mapq, n_bins=n_bins,
                    sampled=sampled, molecules=molecules,
                    stats=walked,
                )

    keep = np.flatnonzero(molecules >= min_counts)
    if keep.size == 0:
        raise ValueError(walked.diagnose(n_tx, min_counts, cb_tag))

    lengths = pd.Series(
        [geo[i].mrna_len for i in keep],
        index=[geo[i].tx_id for i in keep],
    )
    df = pd.DataFrame({
        "tx_id": np.repeat(lengths.index.to_numpy(), n_bins),
        "bin": np.tile(np.arange(n_bins), keep.size),
        "depth": (
            sampled[keep] / molecules[keep, None]
        ).astype(np.float32).ravel(),
        "length_quartile": np.repeat(_length_quartiles(lengths), n_bins),
    })
    if write:
        ldata.uns[key_added] = df
    return df


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _TxGeom:
    """One transcript's mRNA axis, pre-solved for the per-read inner loop.

    ``segs`` are ``(g_lo, g_hi, off)`` in ascending *genomic* order,
    0-based half-open. ``off`` folds the segment's cumulative mRNA
    offset and its genomic anchor into a single addend, so a genomic
    overlap ``[lo, hi)`` maps to mRNA ``[off + lo, off + hi)`` on the
    ``+`` strand and ``[off - hi, off - lo)`` on the ``-`` strand.
    """

    idx: int
    tx_id: str
    chrom: str
    lo: int
    hi: int
    mrna_len: int
    plus: bool
    segs: tuple[tuple[int, int, int], ...]


@dataclass(slots=True)
class _WalkStats:
    """Read-fate tallies, used only to explain an empty result."""

    seen: int = 0
    tagged: int = 0
    matched: int = 0
    unmapped_chroms: set[str] = field(default_factory=set)

    def diagnose(self, n_tx: int, min_counts: int, cb_tag: str) -> str:
        head = (
            f"pp.coverage_profile: no transcript reached "
            f"min_counts={min_counts}. Walked {self.seen} alignment(s) over "
            f"{n_tx} transcript(s); {self.tagged} carried tag {cb_tag!r} and "
            f"{self.matched} mapped to a cell in obs['raw_barcode']. "
        )
        if self.unmapped_chroms:
            return head + (
                f"{len(self.unmapped_chroms)} transcript chromosome(s) have "
                f"no matching BAM contig (e.g. "
                f"{sorted(self.unmapped_chroms)[:3]!r}) — the catalog and the "
                f"BAM were built on differently named references."
            )
        if self.seen == 0:
            return head + "The BAM has no alignments over those loci."
        if self.tagged == 0:
            return head + (
                f"No alignment carries {cb_tag!r}: pass the tags this BAM "
                f"actually uses (sicelore writes cb_tag='BC', ub_tag='U8'; "
                f"the defaults are 10x's 'CB'/'UB')."
            )
        if self.matched == 0:
            return head + (
                "No barcode matched obs['raw_barcode'] — the cells were "
                "loaded from a different sample than this BAM, or the "
                "barcodes need a suffix/prefix fix (pp.harmonize_barcodes)."
            )
        return head + "Coverage is genuinely thin; lower `min_counts`."


def _build_tx_geometry(
    catalog, tx_ids: list[str], *, remove_UTR: bool
) -> list[_TxGeom]:
    """Solve every requested transcript's mRNA axis, in requested order.

    Reads exons (or CDS when ``remove_UTR``) for the requested subset
    only — a whole-catalog groupby costs seconds even when three
    transcripts were asked for.
    """
    src = catalog.cds if remove_UTR else catalog.exons
    rank_of = {t: i for i, t in enumerate(tx_ids)}
    tx_col = src["tx_id"].astype(str).to_numpy()
    hit = np.array([t in rank_of for t in tx_col], dtype=bool)
    if not hit.any():
        return []
    tx_col = tx_col[hit]
    rank = np.fromiter((rank_of[t] for t in tx_col), dtype=np.int64, count=tx_col.size)
    starts = src["start"].to_numpy()[hit].astype(np.int64)
    ends = src["end"].to_numpy()[hit].astype(np.int64)
    chroms = src["chrom"].to_numpy()[hit]
    strands = src["strand"].to_numpy()[hit]

    order = np.lexsort((starts, rank))
    tx_col, rank = tx_col[order], rank[order]
    starts, ends = starts[order], ends[order]
    chroms, strands = chroms[order], strands[order]
    # GTF coords are 1-based inclusive; the BAM axis is 0-based half-open.
    starts -= 1

    out: list[_TxGeom] = []
    bounds = np.flatnonzero(np.diff(rank)) + 1
    for lo_i, hi_i in zip(
        np.concatenate(([0], bounds)), np.concatenate((bounds, [rank.size]))
    ):
        seg_lo = starts[lo_i:hi_i]
        seg_hi = ends[lo_i:hi_i]
        lens = seg_hi - seg_lo
        mrna_len = int(lens.sum())
        if mrna_len <= 0:
            continue
        plus = str(strands[lo_i]) == "+"
        # mRNA offset of each segment's 5' end: cumulative from the left
        # on +, from the right on -.
        cum = np.concatenate(([0], np.cumsum(lens)[:-1])) if plus else (
            np.cumsum(lens[::-1])[::-1] - lens
        )
        off = cum - seg_lo if plus else cum + seg_hi
        out.append(_TxGeom(
            idx=len(out),
            tx_id=str(tx_col[lo_i]),
            chrom=str(chroms[lo_i]),
            lo=int(seg_lo[0]),
            hi=int(seg_hi.max()),
            mrna_len=mrna_len,
            plus=plus,
            segs=tuple(zip(seg_lo.tolist(), seg_hi.tolist(), off.tolist())),
        ))
    if remove_UTR and len(out) < len(tx_ids):
        warnings.warn(
            f"pp.coverage_profile: remove_UTR=True dropped "
            f"{len(tx_ids) - len(out)} of {len(tx_ids)} transcript(s) with "
            f"no CDS entry (non-coding transcripts have no CDS axis).",
            UserWarning,
            stacklevel=3,
        )
    return out


def _cluster_by_locus(geo: list[_TxGeom]) -> list[tuple[str, list[_TxGeom]]]:
    """Group transcripts into overlap-connected loci, one BAM fetch each.

    Isoforms of a gene share their reads; fetching (and decoding) the
    same alignments once per transcript is the dominant cost of a
    catalog-wide profile.
    """
    by_chrom: dict[str, list[_TxGeom]] = defaultdict(list)
    for g in geo:
        by_chrom[g.chrom].append(g)
    clusters: list[tuple[str, list[_TxGeom]]] = []
    for chrom, txs in by_chrom.items():
        txs.sort(key=lambda g: g.lo)
        cur = [txs[0]]
        end = txs[0].hi
        for g in txs[1:]:
            if g.lo < end:
                cur.append(g)
                end = max(end, g.hi)
            else:
                clusters.append((chrom, cur))
                cur, end = [g], g.hi
        clusters.append((chrom, cur))
    return clusters


def _accumulate_cluster(
    af,
    bam_chrom: str,
    txs: list[_TxGeom],
    *,
    bam_bc_to_cell: dict[str, str],
    cb_tag: str,
    ub_tag: str,
    min_mapq: int,
    n_bins: int,
    sampled: np.ndarray,
    molecules: np.ndarray,
    stats: _WalkStats,
) -> None:
    """Walk one locus once; add its binned depth into ``sampled``.

    Depth is accumulated as a per-transcript difference array (``+1`` at
    the mRNA start of every covered interval, ``-1`` past its end) and
    turned into real depth by a single ``cumsum`` at the end, so a read
    spanning a 2 kb exon costs two increments rather than 2000.
    Full-resolution buffers live only for the duration of one locus;
    only the ``n_bins`` sampled values are kept.
    """
    n = len(txs)
    diffs = [[0] * (t.mrna_len + 1) for t in txs]
    seen: list[set] = [set() for _ in txs]
    hits = [0] * n
    active: list[int] = []
    nxt = 0
    seen_reads = tagged = matched = 0

    for read in af.fetch(bam_chrom, txs[0].lo, max(t.hi for t in txs)):
        seen_reads += 1
        if read.is_unmapped or read.is_secondary or read.is_supplementary:
            continue
        if read.mapping_quality < min_mapq:
            continue
        try:
            bc_raw = read.get_tag(cb_tag)
        except KeyError:
            continue
        tagged += 1
        cell = bam_bc_to_cell.get(bc_raw)
        if cell is None:
            continue
        matched += 1

        r_lo = read.reference_start
        r_hi = read.reference_end
        if r_hi is None:  # no CIGAR — no aligned geometry to attribute
            continue
        while nxt < n and txs[nxt].lo < r_hi:
            active.append(nxt)
            nxt += 1
        if not active:
            continue
        try:
            umi = read.get_tag(ub_tag)
        except KeyError:
            umi = ""
        key = (cell, umi) if umi else None
        blocks = aligned_blocks(read)
        if not blocks:
            continue

        still_active: list[int] = []
        for k in active:
            tx = txs[k]
            if tx.hi <= r_lo:
                continue
            still_active.append(k)
            if tx.lo >= r_hi:
                continue
            if key is not None:
                molecule = seen[k]
                if key in molecule:
                    continue
                molecule.add(key)
            diff = diffs[k]
            plus = tx.plus
            contributed = False
            for b_lo, b_hi in blocks:
                for g_lo, g_hi, off in tx.segs:
                    if g_lo >= b_hi:
                        break
                    if g_hi <= b_lo:
                        continue
                    lo = b_lo if b_lo > g_lo else g_lo
                    hi = b_hi if b_hi < g_hi else g_hi
                    if plus:
                        diff[off + lo] += 1
                        diff[off + hi] -= 1
                    else:
                        diff[off - hi] += 1
                        diff[off - lo] -= 1
                    contributed = True
            if contributed:
                hits[k] += 1
        active = still_active

    stats.seen += seen_reads
    stats.tagged += tagged
    stats.matched += matched
    for k, tx in enumerate(txs):
        if not hits[k]:
            continue
        positions = _bin_positions(tx.mrna_len, n_bins)
        sampled[tx.idx] += np.cumsum(diffs[k])[positions]
        molecules[tx.idx] += hits[k]


def _bin_positions(mrna_len: int, n_bins: int) -> np.ndarray:
    """FLAMES' ``round(seq(1, L, length.out = n))`` sampling grid, 0-based.

    Built on the 1-based grid and shifted down rather than sampling
    ``linspace(0, L - 1, n)`` directly. The two are not interchangeable:
    NumPy and R both round half to even, so a unit shift changes which
    neighbour is even and a position landing on exactly ``.5`` rounds
    the other way — at ``L=1000, n=3`` FLAMES takes base 499 where a
    0-based grid takes 500.
    """
    return np.round(np.linspace(1, mrna_len, n_bins)).astype(np.int64) - 1


def _length_quartiles(lengths: pd.Series) -> np.ndarray:
    """1..4 by transcript length; all-1 when the lengths cannot be split."""
    if len(lengths) <= 1 or lengths.nunique() <= 1:
        return np.ones(len(lengths), dtype=np.int64)
    cut = pd.qcut(lengths, q=4, duplicates="drop")
    rank = {iv: i + 1 for i, iv in enumerate(cut.cat.categories)}
    return cut.map(rank).astype(np.int64).to_numpy()
