"""Differential Isoform Expression (DIE) — Joglekar / Tilgner brand.

Faithful Python port of the ``DiffSplicingAnalysis`` workflow shipped
with the `scisorseqr` R package (Tilgner lab), grounded in the source
files

* ``R/DiffSplicingAnalysis.R``  (the shell-out dispatcher)
* ``inst/RScript/IsoformTest.R``  (the actual algorithm)
* ``inst/RScript/IsoQuant.R``     (per-gene global isoform ranking)

with all algorithmic details — *not* the surface API — preserved.
The container changes (config-file ⇒ ``LongData`` + ``groupby`` obs
column) and Python idioms (vectorised numpy aggregation, in-memory
bucket maps) are scLR-native; the math is gold-standard.

Algorithm overview
------------------
For every (gene, group_a, group_b):

1. **Per-gene global isoform ranking** (``rank_by="global"``, default).
   Mirrors ``inst/RScript/IsoQuant.R`` lines 37-38: for each gene, sort
   transcripts by pooled count **across all cells in the dataset**,
   0-indexed descending.
2. **Top-K + "other" bucket collapse** (default ``top_k_isoforms=10``).
   Mirrors ``IsoformTest.R`` line 117-118: transcripts ranked
   ``>= top_k_isoforms`` collapse into a single ``_other`` bucket.
   Result is ≤ ``top_k_isoforms + 1`` rows per gene.
3. **Per-(gene, group) filtering**. Mirrors ``IsoformTest.R`` line 122
   (``filter(sum(Sum) >= threshold & length(Sum) >= 2)``): each group
   must independently have ≥ ``min_reads`` reads AND ≥
   ``min_isoforms_per_group`` distinct active buckets at this gene.
4. **π / Δ computation**. Mirrors ``IsoformTest.R`` lines 126-127:
   ``π_a = group_a_counts / Σ group_a``, same for π_b. ``Δ`` is
   directional per ``sign_convention``.
5. **dPI** — the headline effect size. Mirrors ``IsoformTest.R``
   ``deltaPI`` function (lines 73-85) when ``dpi_method='top2_winning_sum'``:

      pos_sum = sum of top-2 largest positive Δ (padded with 0 if <2)
      neg_sum = |sum of top-2 most-negative Δ| (padded with 0 if <2)
      dPI = max(pos_sum, neg_sum) with sign = winning side
      contributors = the (up to 2) isoforms whose Δ matched the
                     winning set, reported in Δ ascending order

   ``dpi_method='max_single'`` is an alternative (current-scLR-style):
   ``dPI = max|Δ|``, single contributor.
6. **Test** (default ``method='chi2'``). Mirrors ``IsoformTest.R``
   line 90: Pearson χ² on the 2 × (K+1) table (identical to
   :func:`scipy.stats.chi2_contingency`, including Yates' continuity
   correction on 2 × 2 tables, but evaluated for all genes at once).
   ``method='fisher'`` / ``method='auto'`` are scLR extensions
   (scisorseqr always uses χ²) — see ``method`` for the resampling
   caveat on tables wider than 2 × 2.
7. **BH-FDR** per (group_a, group_b) — mirrors ``IsoformTest.R`` line
   143. The scisorseqr ``hierLevel`` Bonferroni multiplier is exposed
   via ``hierarchy_depth_multiplier`` for users who want tree-traversal
   semantics (not the default).
8. **Significance flag**. Mirrors the convention used by
   ``DiffSplicingAnalysis`` downstream (vignette + ``triangleHeatmap_Viz.R``):
   ``p_adj ≤ fdr_threshold AND |dPI| ≥ min_abs_dpi``.

Per-stratum mode (``stratify_by`` set) runs the entire pipeline
independently within each value of the stratifier column with its own
BH-FDR. This is NOT the same as scisorseqr's tree-traversal hierarchy
mode (which loads sigGenes from a parent node and tests only those at
the child — a sequential dependency). The published tree-traversal
mode is out of scope here; users wanting it can call ``tl.die`` once
per level and chain the gene lists by hand.

Sign convention
---------------
scisorseqr defines ``Δ = π(group_a) − π(group_b)`` so positive dPI =
shift towards group_a. scLR-wide convention is the opposite: ``Δ =
π(alt) − π(ref)`` — positive dPI = shift towards the alt / second
group. The default ``sign_convention='alt_minus_ref'`` matches
``tl.dtu`` / ``tl.switch`` and the downstream consumer
:func:`sclr.tl.classify_dtu_vs_dge`. Pass
``sign_convention='ref_minus_alt'`` for byte-for-byte value parity
with scisorseqr; the magnitude and contributing isoform identities are
identical either way.

Result schema
-------------
``ldata.mod["gene"].uns[key_added]['tables']['results']`` — MultiIndex
``(gene_id, group_a, group_b[, stratum])`` with columns::

    statistic, p_value, p_adj, significant,
    delta_pi, dpi_method,
    top_isoform_id, top_isoform_id_2,
    n_isoforms_tested, n_reads_a, n_reads_b,
    test_used

The ``_other`` bucket appears as a literal isoform id when it wins.
"""

from __future__ import annotations

from typing import Literal, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import fisher_test
from sclr._stats._testing import apply_bh_per_pair
from lrdata import LongData


__all__ = ["die"]


DIEMethod = Literal["chi2", "fisher", "auto"]
DIESignConvention = Literal["alt_minus_ref", "ref_minus_alt"]
DIEDpiMethod = Literal["top2_winning_sum", "max_single"]
DIERankBy = Literal["global", "per_pair"]


_OTHER_LABEL = "_other"


# ---------------------------------------------------------------------------
# Bucket layout (per-gene isoform ranking + top-K collapse)
# ---------------------------------------------------------------------------


class _BucketLayout(NamedTuple):
    """Per-gene top-K bucket assignment, shared by every group pair.

    The bucket axis is one flat array of length ``seg_len.sum()``:
    gene ``g`` owns the contiguous slice
    ``[seg_start[g], seg_start[g] + seg_len[g])``. Every per-pair
    quantity (pooled counts, π, Δ, χ²) is therefore a single vectorised
    pass over that axis plus one :func:`numpy.add.reduceat` per
    reduction — no per-gene Python loop.
    """

    gene_ids: np.ndarray   # (G,) object   — genes with ≥ 2 active isoforms
    seg_start: np.ndarray  # (G,) intp     — reduceat offsets
    seg_len: np.ndarray    # (G,) intp     — buckets per gene (≥ 2)
    tx_cols: np.ndarray    # (T,) intp     — contributing transcript columns
    tx_bucket: np.ndarray  # (T,) intp     — bucket index of each column
    labels: np.ndarray     # (B,) object   — bucket label (isoform id / _other)

    @property
    def n_genes(self) -> int:
        return int(self.gene_ids.size)

    @property
    def n_buckets(self) -> int:
        return int(self.labels.size)


def _segment_starts(lengths: np.ndarray) -> np.ndarray:
    starts = np.zeros(lengths.size, dtype=np.intp)
    starts[1:] = np.cumsum(lengths[:-1])
    return starts


def _build_bucket_layout(
    pooled: np.ndarray,
    gene_codes: np.ndarray,
    gene_names: np.ndarray,
    tx_ids: np.ndarray,
    *,
    top_k: int,
) -> _BucketLayout:
    """Rank each gene's transcripts by ``pooled`` and collapse past top-K.

    Mirrors scisorseqr's per-gene ``IsoQuant.R`` ranking plus the
    ``IsoformTest.R`` collapse: transcripts sort by pooled count
    descending (ties keep column order), the first ``top_k`` get their
    own bucket, the remainder share one ``_other`` bucket. Transcripts
    with zero pooled count are dropped, and genes left with < 2 active
    transcripts are absent from the layout (no DIE possible).

    ``gene_codes`` maps every transcript column to a gene index into
    ``gene_names``; ``-1`` excludes the column.
    """
    nz = np.flatnonzero((pooled > 0) & (gene_codes >= 0))
    order = nz[np.lexsort((-pooled[nz], gene_codes[nz]))]
    codes = gene_codes[order]
    n_active = np.bincount(codes, minlength=gene_names.size)

    keep_gene = n_active >= 2
    order = order[keep_gene[codes]]
    n_active = n_active[keep_gene]
    if n_active.size == 0:
        empty_i = np.empty(0, dtype=np.intp)
        return _BucketLayout(
            np.empty(0, dtype=object), empty_i, empty_i,
            empty_i, empty_i, np.empty(0, dtype=object),
        )

    rank = np.arange(order.size, dtype=np.intp) - np.repeat(
        _segment_starts(n_active), n_active
    )
    seg_len = np.minimum(n_active, top_k) + (n_active > top_k)
    seg_start = _segment_starts(seg_len)
    tx_bucket = np.repeat(seg_start, n_active) + np.minimum(rank, top_k)

    # A bucket shows its isoform id when it holds exactly one transcript;
    # only a genuinely merged `_other` bucket reports the placeholder.
    labels = np.full(int(seg_len.sum()), _OTHER_LABEL, dtype=object)
    solo = np.bincount(tx_bucket, minlength=labels.size)[tx_bucket] == 1
    labels[tx_bucket[solo]] = tx_ids[order[solo]]

    return _BucketLayout(
        gene_names[keep_gene], seg_start, seg_len, order, tx_bucket, labels,
    )


# ---------------------------------------------------------------------------
# Per-(group_a, group_b) evaluation — vectorised across all genes
# ---------------------------------------------------------------------------


def _evaluate_pair(
    layout: _BucketLayout,
    colsum_a: np.ndarray,
    colsum_b: np.ndarray,
    *,
    min_reads: float,
    min_isoforms_per_group: int,
    method: DIEMethod,
    dpi_method: DIEDpiMethod,
    sign_convention: DIESignConvention,
    fisher_max_total: float,
) -> Optional[dict[str, np.ndarray]]:
    """Test every gene in ``layout`` for one (group_a, group_b) pair.

    ``colsum_a`` / ``colsum_b`` are per-transcript-column pooled counts
    for the two groups (length = number of transcript columns).

    Returns a dict of parallel per-gene arrays (``gene_id``,
    ``statistic``, ``p_value``, ``delta_pi``, ``top_isoform_id``,
    ``top_isoform_id_2``, ``n_isoforms_tested``, ``n_reads_a``,
    ``n_reads_b``, ``test_used``), or ``None`` when no gene survives
    the per-group filters.
    """
    if layout.n_genes == 0:
        return None
    B = layout.n_buckets
    ba = np.bincount(
        layout.tx_bucket, weights=colsum_a[layout.tx_cols], minlength=B,
    )
    bb = np.bincount(
        layout.tx_bucket, weights=colsum_b[layout.tx_cols], minlength=B,
    )
    tot = ba + bb

    starts = layout.seg_start
    n_a = np.add.reduceat(ba, starts)
    n_b = np.add.reduceat(bb, starts)
    # Buckets empty in BOTH groups carry no information and χ² is undefined
    # on an all-zero column, so they leave the table entirely.
    keep = tot > 0
    k_eff = np.add.reduceat(keep.astype(np.intp), starts)
    ok = (
        (n_a > 0) & (n_b > 0)
        & (n_a >= min_reads) & (n_b >= min_reads)
        & (np.add.reduceat((ba > 0).astype(np.intp), starts) >= min_isoforms_per_group)
        & (np.add.reduceat((bb > 0).astype(np.intp), starts) >= min_isoforms_per_group)
        & (k_eff >= 2)
    )
    if not ok.any():
        return None

    # Compact the bucket axis down to the surviving genes so every
    # expression below is division-safe.
    bucket_ok = np.repeat(ok, layout.seg_len)
    gid = np.flatnonzero(bucket_ok)
    ba, bb, tot, keep = ba[gid], bb[gid], tot[gid], keep[gid]
    seg_len = layout.seg_len[ok]
    starts = _segment_starts(seg_len)
    n_a, n_b, k_eff = n_a[ok], n_b[ok], k_eff[ok]

    stat, pval = _chi2_segments(ba, bb, tot, keep, starts, seg_len, n_a, n_b, k_eff)
    test_used = np.full(n_a.size, "chi2", dtype=object)
    if method != "chi2":
        _apply_fisher(
            stat, pval, test_used, ba, bb, keep, starts, seg_len, k_eff,
            method=method, fisher_max_total=fisher_max_total,
        )

    pi_a = ba / np.repeat(n_a, seg_len)
    pi_b = bb / np.repeat(n_b, seg_len)
    delta = pi_b - pi_a if sign_convention == "alt_minus_ref" else pi_a - pi_b
    if dpi_method == "top2_winning_sum":
        dpi, i1, i2 = _dpi_top2_segments(delta, starts, seg_len)
    else:
        dpi, i1, i2 = _dpi_max_single_segments(delta, keep, starts, seg_len)

    bucket_labels = layout.labels[gid]
    return {
        "gene_id": layout.gene_ids[ok],
        "statistic": stat,
        "p_value": pval,
        "delta_pi": dpi,
        "top_isoform_id": _take_labels(bucket_labels, i1),
        "top_isoform_id_2": _take_labels(bucket_labels, i2),
        "n_isoforms_tested": k_eff.astype(np.int64),
        "n_reads_a": n_a,
        "n_reads_b": n_b,
        "test_used": test_used,
    }


def _take_labels(labels: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Gather bucket labels; ``idx < 0`` means "no contributor" → None."""
    return np.where(idx >= 0, labels[np.maximum(idx, 0)], None)


def _chi2_segments(
    ba: np.ndarray, bb: np.ndarray, tot: np.ndarray, keep: np.ndarray,
    starts: np.ndarray, seg_len: np.ndarray,
    n_a: np.ndarray, n_b: np.ndarray, k_eff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pearson χ² on every gene's 2 × K_eff table at once.

    Reproduces :func:`scipy.stats.chi2_contingency` (``correction=True``)
    term for term — including Yates' continuity correction, which SciPy
    applies exactly when ``dof == 1`` i.e. ``K_eff == 2``.
    """
    n_rep = np.repeat(n_a + n_b, seg_len)
    e_a = np.repeat(n_a, seg_len) * tot / n_rep
    e_b = np.repeat(n_b, seg_len) * tot / n_rep
    o_a, o_b = ba, bb

    yates = np.repeat(k_eff == 2, seg_len) & keep
    if yates.any():
        o_a = np.where(yates, o_a + np.clip(e_a - o_a, -0.5, 0.5), o_a)
        o_b = np.where(yates, o_b + np.clip(e_b - o_b, -0.5, 0.5), o_b)

    # Dropped buckets get a dummy denominator so the division stays finite;
    # their term is masked out of the sum regardless.
    e_a = np.where(keep, e_a, 1.0)
    e_b = np.where(keep, e_b, 1.0)
    term = np.where(keep, (o_a - e_a) ** 2 / e_a + (o_b - e_b) ** 2 / e_b, 0.0)
    stat = np.add.reduceat(term, starts)
    return stat, chi2.sf(stat, k_eff - 1)


def _apply_fisher(
    stat: np.ndarray, pval: np.ndarray, test_used: np.ndarray,
    ba: np.ndarray, bb: np.ndarray, keep: np.ndarray,
    starts: np.ndarray, seg_len: np.ndarray, k_eff: np.ndarray,
    *, method: DIEMethod, fisher_max_total: float,
) -> None:
    """Overwrite the χ² result with Fisher's, in place, where requested.

    ``method='auto'`` routes only the genes where the χ² asymptotics are
    least trustworthy — few categories and a modest total. Genes SciPy
    cannot answer exactly keep their χ² p-value and ``test_used``.
    """
    if method == "auto":
        totals = np.add.reduceat(ba + bb, starts)
        sel = (k_eff <= 5) & (totals <= fisher_max_total)
    else:
        sel = np.ones(k_eff.size, dtype=bool)
    ends = starts + seg_len
    for i in np.flatnonzero(sel):
        s, e = starts[i], ends[i]
        col = keep[s:e]
        res = fisher_test(np.vstack([ba[s:e][col], bb[s:e][col]]))
        if res is not None:
            stat[i] = np.nan          # no odds ratio is defined beyond 2×2
            pval[i] = res[1]
            test_used[i] = "fisher"



# ---------------------------------------------------------------------------
# dPI methods
# ---------------------------------------------------------------------------


def _dpi_top2_segments(
    delta: np.ndarray, starts: np.ndarray, seg_len: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segmented scisorseqr ``deltaPI``. See :func:`_dpi_top2_winning_sum`.

    Returns ``(signed_dpi, idx_1, idx_2)`` where the indices point into
    the flat bucket axis (``-1`` = no contributor).
    """
    gene_of = np.repeat(np.arange(seg_len.size, dtype=np.intp), seg_len)
    # Stable sort by (gene, Δ) puts each gene's most-negative Δ first and
    # its largest Δ last, with ties resolved by bucket order — the same
    # tie-break the per-gene reference kernel gets from a stable argsort.
    order = np.lexsort((delta, gene_of))
    d_sorted = delta[order]

    ends = starts + seg_len
    last = ends - 1
    n_pos = np.add.reduceat((delta > 0).astype(np.intp), starts)
    n_neg = np.add.reduceat((delta < 0).astype(np.intp), starts)

    second_hi = np.maximum(last - 1, starts)
    second_lo = np.minimum(starts + 1, last)
    pos_sum = np.where(
        n_pos >= 2, d_sorted[last] + d_sorted[second_hi],
        np.where(n_pos == 1, d_sorted[last], 0.0),
    )
    neg_sum = np.where(
        n_neg >= 2, -(d_sorted[starts] + d_sorted[second_lo]),
        np.where(n_neg == 1, -d_sorted[starts], 0.0),
    )

    pos_wins = pos_sum >= neg_sum
    dpi = np.where(pos_wins, pos_sum, -neg_sum)
    n_win = np.where(pos_wins, n_pos, n_neg)
    i1 = np.where(
        pos_wins, np.where(n_pos >= 2, second_hi, last), starts,
    )
    i2 = np.where(pos_wins, last, second_lo)
    return (
        dpi,
        np.where(n_win >= 1, order[i1], -1),
        np.where(n_win >= 2, order[i2], -1),
    )


def _dpi_max_single_segments(
    delta: np.ndarray, keep: np.ndarray,
    starts: np.ndarray, seg_len: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segmented ``dPI = signed max|Δ|`` with a single contributor.

    Ties go to the lowest bucket index, matching :func:`numpy.argmax`.
    """
    gene_of = np.repeat(np.arange(seg_len.size, dtype=np.intp), seg_len)
    rank = np.where(keep, np.abs(delta), -1.0)
    order = np.lexsort((-np.arange(delta.size), rank, gene_of))
    win = order[starts + seg_len - 1]
    return delta[win], win, np.full(seg_len.size, -1, dtype=np.intp)


def _dpi_top2_winning_sum(
    delta: np.ndarray, iso_labels: Sequence[str],
) -> tuple[float, Optional[str], Optional[str]]:
    """scisorseqr ``deltaPI``: ±max(top-2 positive Δ sum, |top-2 negative Δ sum|).

    Adapted from ``IsoformTest.R`` lines 73-85 (see the note below for
    the one deliberate deviation from its literal output). Returns
    ``(signed_dpi, contributor_1, contributor_2)``. Contributors are
    reported in Δ ascending order — matching the R behavior where
    ``filter(delta %in% x) %>% select(IsoID)`` follows the parent
    DataFrame's row order (sorted ASC by Δ in IsoformTest.R line 128).

    Single-gene entry point for the segmented kernel that :func:`die`
    runs over every gene at once.

    .. note::

        Unlike the R reference, contributors are tracked by **index**
        rather than by value-matching padded with 0.0. The R padded-zero
        behaviour can misidentify a true-zero-Δ isoform as a contributor
        when the winning side has fewer than 2 real contributors. dPI
        magnitude and sign are identical; only the reported isoform
        identities differ in that edge case.
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.size == 0:
        return 0.0, None, None
    one = np.array([delta.size], dtype=np.intp)
    dpi, i1, i2 = _dpi_top2_segments(delta, np.zeros(1, dtype=np.intp), one)
    labels = np.asarray(iso_labels, dtype=object)
    return (
        float(dpi[0]),
        str(labels[i1[0]]) if i1[0] >= 0 else None,
        str(labels[i2[0]]) if i2[0] >= 0 else None,
    )


# ---------------------------------------------------------------------------
# Reusable single-gene helper (consumed by sclr.tl.apa.apa_test)
# ---------------------------------------------------------------------------


def _die_one_gene(
    *,
    a_per_iso: np.ndarray,
    b_per_iso: np.ndarray,
    tx_subset_ids: Sequence[str],
    top_k_isoforms: Optional[int],
    method: DIEMethod = "chi2",
    dpi_method: DIEDpiMethod = "top2_winning_sum",
    sign_convention: DIESignConvention = "alt_minus_ref",
    fisher_max_total: int = 50_000,
) -> Optional[dict]:
    """Run the DIE bucket-aggregate + dPI + test machinery on a single gene.

    Private helper kept callable so :func:`sclr.tl.apa.apa_test` can
    reuse the exact same algorithm on polyA-site usage tables.
    Returns the per-(gene, pair) dict (without the gene_id /
    group_a / group_b labels), or ``None`` when the gene is degenerate
    after bucket filtering (< 2 informative buckets, or a group with no
    reads at all).

    Parameters
    ----------
    a_per_iso, b_per_iso
        Per-(isoform / site) pooled counts in groups A and B.
    tx_subset_ids
        Stable isoform / site identifiers (parallel to the count
        vectors).
    top_k_isoforms
        Top-K cap. ``None`` keeps every active site as its own bucket
        (no ``_other`` collapse).

    The other parameters match :func:`die` semantics.
    """
    a_per_iso = np.asarray(a_per_iso, dtype=np.float64)
    b_per_iso = np.asarray(b_per_iso, dtype=np.float64)
    pooled = a_per_iso + b_per_iso
    top_k = (
        int(top_k_isoforms) if top_k_isoforms is not None
        else int((pooled > 0).sum())
    )
    if top_k < 2:
        return None
    layout = _build_bucket_layout(
        pooled,
        np.zeros(pooled.size, dtype=np.intp),
        np.array([""], dtype=object),
        np.asarray(tx_subset_ids, dtype=object),
        top_k=top_k,
    )
    res = _evaluate_pair(
        layout, a_per_iso, b_per_iso,
        min_reads=0, min_isoforms_per_group=0,
        method=method, dpi_method=dpi_method,
        sign_convention=sign_convention,
        fisher_max_total=fisher_max_total,
    )
    if res is None:
        return None
    return {
        "statistic": float(res["statistic"][0]),
        "p_value": float(res["p_value"][0]),
        "delta_pi": float(res["delta_pi"][0]),
        "top_isoform_id": res["top_isoform_id"][0],
        "top_isoform_id_2": res["top_isoform_id_2"][0],
        "n_isoforms_tested": int(res["n_isoforms_tested"][0]),
        "test_used": res["test_used"][0],
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def die(
    ldata: LongData,
    groupby: str,
    *,
    top_k_isoforms: int = 10,
    min_reads: int = 25,
    min_isoforms_per_group: int = 2,
    method: DIEMethod = "chi2",
    dpi_method: DIEDpiMethod = "top2_winning_sum",
    fdr_threshold: float = 0.05,
    min_abs_dpi: float = 0.1,
    sign_convention: DIESignConvention = "alt_minus_ref",
    rank_by: DIERankBy = "global",
    reference: Optional[str] = None,
    stratify_by: Optional[str] = None,
    hierarchy_depth_multiplier: int = 1,
    layer: Optional[str] = None,
    fisher_max_total: int = 50_000,
    key_added: str = "die",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential isoform expression test between groups.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. ``mod['transcript'].var['gene_id']``
        must be populated.
    groupby
        Column in ``ldata.mod["gene"].obs`` providing per-cell group labels.
        Labels are compared as strings, so integer / categorical cluster
        ids work. ≥ 2 distinct groups required.
    top_k_isoforms
        Per-gene cap on individual isoform buckets. The K most-
        abundant isoforms (by per-gene global pooled count, default)
        keep their own bucket; the rest collapse into a single
        ``_other`` bucket. Default 10 matches scisorseqr's
        ``numIsoforms``.
    min_reads
        Per-group, per-gene total-read floor. Default 25 matches
        scisorseqr's ``minNumReads``. Genes failing this on EITHER
        side are skipped for that comparison.
    min_isoforms_per_group
        Per-group, per-gene minimum number of active (positive-read)
        buckets. Default 2 matches scisorseqr's ``length(Sum) >= 2``
        filter (``IsoformTest.R`` line 122). Genes where either group
        has < this many active isoforms are skipped.
    method
        ``"chi2"`` (default) — Pearson χ² on the (2 × n_buckets) table,
        identical to :func:`scipy.stats.chi2_contingency`; matches
        scisorseqr's only choice.
        ``"fisher"`` — Fisher's test (scLR extension). Exact only on
        2 × 2 tables; SciPy answers wider tables with a **seeded
        Monte-Carlo permutation** p-value (9999 resamples), so p-values
        below ~1e-4 are floored and every gene costs ~7 ms instead of
        χ²'s ~0.03 ms.
        ``"auto"`` — Fisher when ``K_eff ≤ 5`` and the table total is
        ≤ ``fisher_max_total``, i.e. only where the χ² asymptotics are
        least trustworthy; χ² everywhere else, where it is accurate and
        ~250× cheaper. scisorseqr never picks this path.
    dpi_method
        ``"top2_winning_sum"`` (default; scisorseqr canonical) —
        ``dPI = ±max(sum of top-2 positive Δ, |sum of top-2 negative Δ|)``.
        Reports up to **two** contributing isoforms (the matches to
        the winning side, in Δ ascending order — same as scisorseqr).
        ``"max_single"`` — ``dPI = signed max|Δ|`` with one contributor.
    fdr_threshold
        BH-FDR cutoff used for the ``significant`` column. Default 0.05.
    min_abs_dpi
        Effect-size floor for ``significant``. Default 0.1 matches
        the ``triangleHeatmap_Viz.R`` convention
        (``FDR <= 0.05 & abs(dPI) >= 0.1``).
    sign_convention
        ``"alt_minus_ref"`` (default; scLR-wide convention) —
        ``Δ = π(group_b) − π(group_a)``. Positive dPI ⇒ shift towards
        ``group_b``.
        ``"ref_minus_alt"`` — scisorseqr convention. Equivalent up to
        a global sign flip; magnitudes and contributing isoform
        identities are identical.
    rank_by
        ``"global"`` (default; scisorseqr canonical) — per-gene
        isoform ranks come from pooled counts across **all** cells
        in the dataset (matches ``IsoQuant.R`` lines 37-38). This
        makes the same gene's top-K identical across every pair.
        ``"per_pair"`` — rank uses only the cells in (group_a ∪
        group_b). More honest for some comparisons but breaks
        cross-pair comparability.
    reference
        If set, ``(reference, other)`` for every other group instead
        of all unordered pairs.
    stratify_by
        Column in ``ldata.mod["gene"].obs``. When given, the whole pipeline
        runs **independently within each stratum** (per-stratum BH).
        This is **not** scisorseqr's tree-traversal hierarchical mode
        (which loads sigGenes from a parent node to filter the
        child's gene list); see the module docstring.
    hierarchy_depth_multiplier
        Optional integer (default 1, no effect) applied multiplicatively
        to ``p_adj`` after BH. Exposes scisorseqr's ``hierLevel``
        knob (``IsoformTest.R`` line 143) for users running their
        own tree-walk where this test sits at depth >1.
    layer
        Transcript layer to read counts from. ``None`` (default) = ``.X``.
    fisher_max_total
        Skip Fisher when the table total exceeds this. Has no effect on
        ``method='chi2'``.
    key_added
        Result key under ``ldata.mod["gene"].uns``.
    copy
        Standard scLR semantics.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.
    """
    if copy:
        ldata = ldata.copy()
    _validate_args(
        ldata, groupby=groupby, top_k_isoforms=top_k_isoforms,
        min_reads=min_reads, min_isoforms_per_group=min_isoforms_per_group,
        method=method, dpi_method=dpi_method,
        fdr_threshold=fdr_threshold, min_abs_dpi=min_abs_dpi,
        sign_convention=sign_convention, rank_by=rank_by,
        stratify_by=stratify_by,
        hierarchy_depth_multiplier=hierarchy_depth_multiplier,
    )

    if "transcript" not in ldata.mod:
        raise ValueError("tl.die requires modality 'transcript'.")
    tx_ad = ldata.mod["transcript"]
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.die requires var['gene_id'] on the transcript modality."
        )

    # die uses χ² / Fisher on contingency tables — count-based tests.
    X_dense = resolve_counts_matrix(
        tx_ad, layer,
        caller="tl.die",
        require_nonnegative_int=True,
    )

    gene_to_idx = resolve_gene_groups(tx_ad)
    gene_names = np.array(list(gene_to_idx), dtype=object)
    gene_codes = np.full(tx_ad.n_vars, -1, dtype=np.intp)
    for code, gene in enumerate(gene_names):
        gene_codes[gene_to_idx[gene]] = code
    tx_ids = np.asarray([str(t) for t in tx_ad.var_names], dtype=object)

    groups_all = resolve_group_labels(
        ldata, groupby, caller="tl.die", modality="transcript",
    )
    group_labels = sorted(pd.unique(groups_all).tolist())
    if len(group_labels) < 2:
        raise ValueError(
            f"tl.die: need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference=reference)

    if stratify_by is not None:
        strata = resolve_group_labels(
        ldata, stratify_by, caller="tl.die", modality="transcript",
    )
        stratum_labels = sorted(pd.unique(strata).tolist())
    else:
        strata = None
        stratum_labels = [None]

    # Built once over ALL cells, ignoring stratify_by and pair masking —
    # the whole point of the "global" convention is one ranking per gene.
    global_layout = (
        _build_bucket_layout(
            X_dense.sum(axis=0), gene_codes, gene_names, tx_ids,
            top_k=top_k_isoforms,
        )
        if rank_by == "global" else None
    )

    frames: list[pd.DataFrame] = []
    for stratum in stratum_labels:
        # One pooled column-sum vector per group, reused by every pair the
        # group takes part in — otherwise each of the O(G²) pairs re-scans
        # the whole count matrix.
        if strata is None:
            sub_X, sub_groups = X_dense, groups_all
        else:
            cell_mask = strata == stratum
            sub_X, sub_groups = X_dense[cell_mask], groups_all[cell_mask]
        colsums = {g: sub_X[sub_groups == g].sum(axis=0) for g in group_labels}
        for g_a, g_b in pairs:
            sa, sb = colsums[g_a], colsums[g_b]
            layout = global_layout
            if layout is None:
                layout = _build_bucket_layout(
                    sa + sb, gene_codes, gene_names, tx_ids,
                    top_k=top_k_isoforms,
                )
            res = _evaluate_pair(
                layout, sa, sb,
                min_reads=min_reads,
                min_isoforms_per_group=min_isoforms_per_group,
                method=method, dpi_method=dpi_method,
                sign_convention=sign_convention,
                fisher_max_total=fisher_max_total,
            )
            if res is None:
                continue
            frame = pd.DataFrame(res)
            frame.insert(1, "group_a", g_a)
            frame.insert(2, "group_b", g_b)
            frame["dpi_method"] = dpi_method
            if stratum is not None:
                frame["stratum"] = stratum
            frames.append(frame)

    df = _assemble_result_frame(
        frames,
        stratified=stratify_by is not None,
        fdr_threshold=fdr_threshold,
        min_abs_dpi=min_abs_dpi,
        hierarchy_depth_multiplier=hierarchy_depth_multiplier,
    )

    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "groupby": groupby,
            "top_k_isoforms": top_k_isoforms,
            "min_reads": min_reads,
            "min_isoforms_per_group": min_isoforms_per_group,
            "method": method,
            "dpi_method": dpi_method,
            "fdr_threshold": fdr_threshold,
            "min_abs_dpi": min_abs_dpi,
            "sign_convention": sign_convention,
            "rank_by": rank_by,
            "reference": reference,
            "stratify_by": stratify_by,
            "hierarchy_depth_multiplier": hierarchy_depth_multiplier,
            "layer": layer,
            "fisher_max_total": fisher_max_total,
        },
        tables={"results": df},
        source_modality="transcript",
        feature_axis="gene",
        summary={
            "n_rows": int(len(df)),
            "n_significant": int(df["significant"].sum()) if len(df) else 0,
            "n_pairs": len(pairs),
            "stratified": bool(stratify_by is not None),
        },
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------




def _validate_args(
    ldata: LongData,
    *,
    groupby: str,
    top_k_isoforms: int,
    min_reads: int,
    min_isoforms_per_group: int,
    method: str,
    dpi_method: str,
    fdr_threshold: float,
    min_abs_dpi: float,
    sign_convention: str,
    rank_by: str,
    stratify_by: Optional[str],
    hierarchy_depth_multiplier: int,
) -> None:
    if groupby not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"tl.die: groupby={groupby!r} not in gene.obs.columns."
        )
    if top_k_isoforms is None or top_k_isoforms < 2:
        raise ValueError(
            f"tl.die: top_k_isoforms must be ≥ 2 (got {top_k_isoforms!r}); "
            "DIE on a single isoform is meaningless."
        )
    if min_reads < 0:
        raise ValueError(f"tl.die: min_reads must be ≥ 0 (got {min_reads}).")
    if min_isoforms_per_group < 2:
        raise ValueError(
            f"tl.die: min_isoforms_per_group must be ≥ 2 (got {min_isoforms_per_group})."
        )
    if method not in ("chi2", "fisher", "auto"):
        raise ValueError(
            f"tl.die: unknown method={method!r} (expected 'chi2' / 'fisher' / 'auto')."
        )
    if dpi_method not in ("top2_winning_sum", "max_single"):
        raise ValueError(
            f"tl.die: unknown dpi_method={dpi_method!r} "
            "(expected 'top2_winning_sum' / 'max_single')."
        )
    if not (0.0 < fdr_threshold <= 1.0):
        raise ValueError(
            f"tl.die: fdr_threshold must be in (0, 1] (got {fdr_threshold})."
        )
    if min_abs_dpi < 0.0:
        raise ValueError(f"tl.die: min_abs_dpi must be ≥ 0 (got {min_abs_dpi}).")
    if sign_convention not in ("alt_minus_ref", "ref_minus_alt"):
        raise ValueError(
            f"tl.die: unknown sign_convention={sign_convention!r} "
            "(expected 'alt_minus_ref' / 'ref_minus_alt')."
        )
    if rank_by not in ("global", "per_pair"):
        raise ValueError(
            f"tl.die: unknown rank_by={rank_by!r} (expected 'global' / 'per_pair')."
        )
    if stratify_by is not None and stratify_by not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"tl.die: stratify_by={stratify_by!r} not in gene.obs.columns."
        )
    if hierarchy_depth_multiplier < 1:
        raise ValueError(
            f"tl.die: hierarchy_depth_multiplier must be ≥ 1 "
            f"(got {hierarchy_depth_multiplier})."
        )


# ---------------------------------------------------------------------------
# Assembly + BH-FDR + significance flag
# ---------------------------------------------------------------------------


_CANONICAL_COLS_BASE = [
    "gene_id", "group_a", "group_b",
    "statistic", "p_value", "p_adj", "significant",
    "delta_pi", "dpi_method",
    "top_isoform_id", "top_isoform_id_2",
    "n_isoforms_tested", "n_reads_a", "n_reads_b",
    "test_used",
]


def _assemble_result_frame(
    frames: list[pd.DataFrame],
    *,
    stratified: bool,
    fdr_threshold: float,
    min_abs_dpi: float,
    hierarchy_depth_multiplier: int,
) -> pd.DataFrame:
    """Combine the per-(pair[, stratum]) frames into the final table.

    Applies BH-FDR per (group_a, group_b[, stratum]) stratum,
    multiplies by ``hierarchy_depth_multiplier`` (scisorseqr's
    ``hierLevel``), then flags significance = ``p_adj ≤ fdr_threshold
    AND |delta_pi| ≥ min_abs_dpi`` (the convention used by
    ``triangleHeatmap_Viz.R``). Indexed by
    ``(gene_id, group_a, group_b[, stratum])``.
    """
    cols = list(_CANONICAL_COLS_BASE)
    index_cols = ["gene_id", "group_a", "group_b"]
    if stratified:
        cols.insert(3, "stratum")
        index_cols.append("stratum")
    if not frames:
        return pd.DataFrame(columns=cols).set_index(index_cols)

    df = pd.concat(frames, ignore_index=True)
    df = apply_bh_per_pair(
        df, p_col="p_value",
        pair_cols=["group_a", "group_b"] + (["stratum"] if stratified else []),
    )
    if hierarchy_depth_multiplier != 1:
        df["p_adj"] = np.minimum(df["p_adj"] * float(hierarchy_depth_multiplier), 1.0)
    df["significant"] = (
        (df["p_adj"] <= float(fdr_threshold))
        & (df["delta_pi"].abs() >= float(min_abs_dpi))
    ).fillna(False)
    return df[cols].set_index(index_cols)
