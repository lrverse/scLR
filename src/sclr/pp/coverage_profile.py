"""Per-transcript gene-body coverage profile (FLAMES ``get_coverage`` / ``sample_coverage``).

Per-base depth along each transcript's 5'→3' mRNA axis, deduplicated per
(cell, UMI), sampled at ``round(linspace(1, L, n_bins)) - 1`` and divided
by the molecule count.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr.bam import aligned_blocks, iter_gene_reads, require_pysam, resolve_bam_context


def coverage_profile(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    transcripts: Iterable[str] | None = None,
    n_bins: int = 100,
    min_counts: int = 10,
    cb_tag: str = "CB",
    ub_tag: str | None = "UB",
    min_mapq: int = 0,
    write: bool = True,
    key_added: str = "coverage_profile",
) -> pd.DataFrame:
    """Binned 5'→3' coverage per transcript from the registered BAMs.

    Parameters
    ----------
    ldata
        Container with a catalog (exon coordinates) and BAM provenance.
    sample_col
        ``obs`` column joining cells to ``ldata.uns["bams"]``; depth is
        summed over samples.
    transcripts
        Transcript ids to profile; ``None`` profiles the whole catalog.
    n_bins
        Number of equally spaced mRNA positions sampled.
    min_counts
        Transcripts covered by fewer distinct molecules are omitted.
    cb_tag, ub_tag, min_mapq
        BAM barcode / UMI tags (``ub_tag=None`` disables UMI deduplication)
        and mapping-quality floor.
    write
        Also store the table under ``ldata.uns[key_added]``.
    key_added
        ``uns`` key for the table.

    Returns
    -------
    Long-form DataFrame with ``tx_id``, ``bin``, ``depth`` (float32 in
    [0, 1]) and ``length_quartile`` (1–4). Plot with
    :func:`sclr.pl.gene_body_coverage`.
    """
    require_pysam()
    if ldata.catalog is None:
        msg = "ldata.catalog is required"
        raise ValueError(msg)
    if n_bins < 2 or min_counts < 1:
        msg = f"n_bins={n_bins} must be >= 2 and min_counts={min_counts} >= 1"
        raise ValueError(msg)
    if min_mapq < 0:
        msg = f"min_mapq={min_mapq} must be >= 0"
        raise ValueError(msg)

    cat = ldata.catalog
    if transcripts is None:
        tx_ids = list(dict.fromkeys(cat.transcripts.index.astype(str)))
    else:
        tx_ids = list(dict.fromkeys(str(t) for t in transcripts))
    if not tx_ids:
        msg = "transcripts must be non-empty"
        raise ValueError(msg)
    cat_tx_set = set(cat.transcripts.index.astype(str))
    unknown = [t for t in tx_ids if t not in cat_tx_set]
    if unknown:
        msg = f"{len(unknown)} transcript(s) not in the catalog (e.g. {unknown[:3]!r})"
        raise ValueError(msg)

    geo = _build_tx_geometry(cat, tx_ids)
    if not geo:
        msg = "none of the requested transcripts has exon coordinates in the catalog"
        raise ValueError(msg)
    sampled = np.zeros((len(geo), n_bins), dtype=np.int64)
    molecules = np.zeros(len(geo), dtype=np.int64)
    clusters = _cluster_by_locus(geo)
    loci = pd.DataFrame({
        "chrom": [chrom for chrom, _ in clusters],
        "start": [txs[0].lo + 1 for _, txs in clusters],
        "end": [max(t.hi for t in txs) for _, txs in clusters],
    }, index=[str(i) for i in range(len(clusters))])
    tally: dict[str, int] = {}
    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    reads = iter_gene_reads(
        ctx, loci, strand=None, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq, metrics=tally,
    )
    for locus, locus_reads in groupby(reads, key=itemgetter(0)):
        _accumulate_cluster(
            locus_reads, clusters[int(locus)][1], n_bins=n_bins, sampled=sampled, molecules=molecules,
        )

    keep = np.flatnonzero(molecules >= min_counts)
    if keep.size == 0:
        msg = (
            f"no transcript reached min_counts={min_counts}: walked {tally.get('reads_total', 0)} "
            f"alignment(s) over {len(geo)} transcript(s), {tally.get('reads_no_bc', 0)} without "
            f"tag {cb_tag!r}, {tally.get('reads_bc_filtered', 0)} with a barcode outside obs['raw_barcode']; "
            "check the tags, the barcode set and the chromosome naming"
        )
        raise ValueError(msg)
    lengths = pd.Series([geo[i].mrna_len for i in keep], index=[geo[i].tx_id for i in keep])
    df = pd.DataFrame({
        "tx_id": np.repeat(lengths.index.to_numpy(), n_bins),
        "bin": np.tile(np.arange(n_bins), keep.size),
        "depth": (sampled[keep] / molecules[keep, None]).astype(np.float32).ravel(),
        "length_quartile": np.repeat(_length_quartiles(lengths), n_bins),
    })
    if write:
        ldata.uns[key_added] = df
    return df


@dataclass(slots=True)
class _TxGeom:
    """One transcript's mRNA axis.

    ``segs`` are ``(g_lo, g_hi, off)`` in ascending genomic order, 0-based
    half-open, with ``off`` folding the cumulative mRNA offset and the
    genomic anchor so that genomic ``[lo, hi)`` maps to mRNA
    ``[off + lo, off + hi)`` on ``+`` and ``[off - hi, off - lo)`` on ``-``.
    """

    idx: int
    tx_id: str
    chrom: str
    lo: int
    hi: int
    mrna_len: int
    plus: bool
    segs: tuple[tuple[int, int, int], ...]


def _build_tx_geometry(catalog, tx_ids: list[str]) -> list[_TxGeom]:
    """Solve the mRNA axis of every requested transcript, in requested order."""
    src = catalog.exons
    rank_of = {t: i for i, t in enumerate(tx_ids)}
    tx_col = src["tx_id"].astype(str).to_numpy()
    hit = np.array([t in rank_of for t in tx_col], dtype=bool)
    if not hit.any():
        return []
    tx_col = tx_col[hit]
    rank = np.fromiter((rank_of[t] for t in tx_col), dtype=np.int64, count=tx_col.size)
    starts = src["start"].to_numpy()[hit].astype(np.int64)
    ends = src["end"].to_numpy()[hit].astype(np.int64)

    tx_meta = catalog.transcripts
    if "chrom" in src.columns:
        chroms = src["chrom"].to_numpy()[hit]
    else:
        chroms = tx_meta["chrom"].reindex(tx_col).to_numpy()
    if "strand" in src.columns:
        strands = src["strand"].to_numpy()[hit]
    else:
        strands = tx_meta["strand"].reindex(tx_col).to_numpy()

    order = np.lexsort((starts, rank))
    tx_col, rank = tx_col[order], rank[order]
    starts, ends = starts[order], ends[order]
    chroms, strands = chroms[order], strands[order]
    starts -= 1  # GTF 1-based inclusive → BAM 0-based half-open

    out: list[_TxGeom] = []
    bounds = np.flatnonzero(np.diff(rank)) + 1
    for lo_i, hi_i in zip(np.concatenate(([0], bounds)), np.concatenate((bounds, [rank.size])), strict=True):
        seg_lo, seg_hi = starts[lo_i:hi_i], ends[lo_i:hi_i]
        lens = seg_hi - seg_lo
        if (lens <= 0).any():
            msg = f"transcript {str(tx_col[lo_i])!r} has non-positive exon span(s) in catalog.exons"
            raise ValueError(msg)
        if seg_lo.size > 1 and (seg_lo[1:] < seg_hi[:-1]).any():
            msg = f"transcript {str(tx_col[lo_i])!r} has overlapping exons in catalog.exons"
            raise ValueError(msg)
        mrna_len = int(lens.sum())
        plus = str(strands[lo_i]) == "+"
        cum = np.concatenate(([0], np.cumsum(lens)[:-1])) if plus else np.cumsum(lens[::-1])[::-1] - lens
        off = cum - seg_lo if plus else cum + seg_hi
        out.append(_TxGeom(
            idx=len(out), tx_id=str(tx_col[lo_i]), chrom=str(chroms[lo_i]),
            lo=int(seg_lo[0]), hi=int(seg_hi.max()), mrna_len=mrna_len, plus=plus,
            segs=tuple(zip(seg_lo.tolist(), seg_hi.tolist(), off.tolist(), strict=True)),
        ))
    return out


def _cluster_by_locus(geo: list[_TxGeom]) -> list[tuple[str, list[_TxGeom]]]:
    """Group transcripts into overlap-connected loci, one BAM fetch each."""
    by_chrom: dict[str, list[_TxGeom]] = defaultdict(list)
    for g in geo:
        by_chrom[g.chrom].append(g)
    clusters: list[tuple[str, list[_TxGeom]]] = []
    for chrom, txs in by_chrom.items():
        txs.sort(key=lambda g: g.lo)
        cur, end = [txs[0]], txs[0].hi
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
    reads: Iterator[tuple[str, object, str, str]], txs: list[_TxGeom], *, n_bins, sampled, molecules,
) -> None:
    """Add the binned depth of one locus' reads (one BAM, coordinate order) into ``sampled``.

    Depth is a per-transcript difference array (+1 at the mRNA start of a
    covered interval, -1 past its end) cumsummed at the end. A molecule
    (cell × UMI) counts once per transcript it actually overlaps on an exon,
    so intronic alignments never poison per-transcript UMI deduplication.
    """
    n = len(txs)
    diffs = [[0] * (t.mrna_len + 1) for t in txs]
    seen: list[set] = [set() for _ in txs]
    hits = [0] * n
    active: list[int] = []
    nxt = 0
    prev_lo = -1
    for _, read, cell, umi in reads:
        r_lo, r_hi = read.reference_start, read.reference_end
        if r_lo < prev_lo:
            # iter_gene_reads concatenates BAMs per locus; coordinate order resets at each BAM boundary.
            active = []
            nxt = 0
        prev_lo = r_lo
        while nxt < n and txs[nxt].lo < r_hi:
            active.append(nxt)
            nxt += 1
        if not active:
            continue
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
            if key is not None and key in seen[k]:
                continue
            diff = diffs[k]
            contributed = False
            for b_lo, b_hi in blocks:
                for g_lo, g_hi, off in tx.segs:
                    if g_lo >= b_hi:
                        break
                    if g_hi <= b_lo:
                        continue
                    lo = b_lo if b_lo > g_lo else g_lo
                    hi = b_hi if b_hi < g_hi else g_hi
                    if tx.plus:
                        diff[off + lo] += 1
                        diff[off + hi] -= 1
                    else:
                        diff[off - hi] += 1
                        diff[off - lo] -= 1
                    contributed = True
            if contributed:
                if key is not None:
                    seen[k].add(key)
                hits[k] += 1
        active = still_active
    for k, tx in enumerate(txs):
        if hits[k]:
            sampled[tx.idx] += np.cumsum(diffs[k])[_bin_positions(tx.mrna_len, n_bins)]
            molecules[tx.idx] += hits[k]


def _bin_positions(mrna_len: int, n_bins: int) -> np.ndarray:
    """FLAMES' ``round(seq(1, L, length.out = n))`` grid, shifted to 0-based.

    Built on the 1-based grid because half-to-even rounding makes a
    0-based ``linspace(0, L - 1, n)`` land one base off at exact halves.
    """
    return np.round(np.linspace(1, mrna_len, n_bins)).astype(np.int64) - 1


def _length_quartiles(lengths: pd.Series) -> np.ndarray:
    if len(lengths) <= 1 or lengths.nunique() <= 1:
        return np.ones(len(lengths), dtype=np.int64)
    cut = pd.qcut(lengths, q=4, duplicates="drop")
    return cut.cat.codes.to_numpy().astype(np.int64) + 1
