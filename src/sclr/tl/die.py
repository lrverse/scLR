"""Differential isoform expression (DIE) between cell groups.

Port of the scisorseqr ``DiffSplicingAnalysis`` workflow (Joglekar et
al. 2021; ``inst/RScript/IsoformTest.R``): per gene, transcripts are
ranked by pooled count over all cells, the top K keep their own bucket
and the rest collapse into ``_other``; each (gene, pair) is tested with
Pearson χ² on the 2 × K table and scored with scisorseqr's ``deltaPI``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import chi2

from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair

__all__ = ["die"]


_OTHER_LABEL = "_other"

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "statistic", "p_value", "p_adj", "significant", "delta_pi",
    "top_isoform_id", "top_isoform_id_2",
    "n_isoforms_tested", "n_reads_a", "n_reads_b",
]


def die(  # noqa: PLR0913
    ldata: LongData,
    groupby: str,
    *,
    top_k_isoforms: int = 10,
    min_reads: int = 25,
    min_isoforms_per_group: int = 2,
    fdr_threshold: float = 0.05,
    min_abs_dpi: float = 0.1,
    reference: str | None = None,
    layer: str | None = None,
    key_added: str = "die",
    copy: bool = False,
) -> LongData | None:
    """Per-gene differential isoform expression between groups.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality whose ``var['gene_id']``
        groups transcripts into genes.
    groupby
        Column of ``ldata.mod['gene'].obs`` with the cell group labels.
    top_k_isoforms
        Isoforms per gene that keep their own bucket; the rest collapse
        into ``_other`` (scisorseqr ``numIsoforms``).
    min_reads
        Per-group read floor at the gene (scisorseqr ``minNumReads``).
    min_isoforms_per_group
        Per-group minimum number of buckets with reads.
    fdr_threshold, min_abs_dpi
        ``significant`` is ``p_adj ≤ fdr_threshold`` and
        ``|delta_pi| ≥ min_abs_dpi``.
    reference
        Compare every other group against this one; ``None`` tests all
        unordered pairs.
    layer
        Transcript layer holding counts; ``None`` reads ``.X``.
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH within each pair),
    ``significant``, ``delta_pi`` (Δπ = π_b − π_a, signed sum of the two
    largest shifts on the winning side), ``top_isoform_id`` /
    ``top_isoform_id_2`` (its contributors, Δ ascending; ``_other`` when
    the collapsed bucket wins), ``n_isoforms_tested``, ``n_reads_a`` and
    ``n_reads_b``.
    """
    if copy:
        ldata = ldata.copy()
    tx_ad = ldata.require("transcript")
    X_dense = resolve_counts_matrix(tx_ad, layer, require_nonnegative_int=True)

    gene_to_idx = resolve_gene_groups(tx_ad)
    gene_names = np.array(list(gene_to_idx), dtype=object)
    gene_codes = np.full(tx_ad.n_vars, -1, dtype=np.intp)
    for code, gene in enumerate(gene_names):
        gene_codes[gene_to_idx[gene]] = code
    tx_ids = tx_ad.var_names.to_numpy().astype(object)

    groups = resolve_group_labels(ldata, groupby, modality="transcript")
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        msg = f"need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}"
        raise ValueError(msg)
    pairs = resolve_group_pairs(group_labels, reference=reference)

    layout = _build_bucket_layout(
        X_dense.sum(axis=0), gene_codes, gene_names, tx_ids, top_k=top_k_isoforms,
    )
    colsums = {g: X_dense[groups == g].sum(axis=0) for g in group_labels}
    frames = []
    for g_a, g_b in pairs:
        res = _evaluate_pair(
            layout, colsums[g_a], colsums[g_b],
            min_reads=min_reads, min_isoforms_per_group=min_isoforms_per_group,
        )
        if res is not None:
            frames.append(pd.DataFrame(res).assign(group_a=g_a, group_b=g_b))

    if frames:
        df = apply_bh_per_pair(pd.concat(frames, ignore_index=True), p_col="p_value")
        df["significant"] = (
            (df["p_adj"] <= fdr_threshold) & (df["delta_pi"].abs() >= min_abs_dpi)
        )
        df = df.set_index(_INDEX_COLS)[_RESULT_COLS]
    else:
        df = pd.DataFrame(columns=_INDEX_COLS + _RESULT_COLS).set_index(_INDEX_COLS)

    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "groupby": groupby,
            "top_k_isoforms": top_k_isoforms,
            "min_reads": min_reads,
            "min_isoforms_per_group": min_isoforms_per_group,
            "fdr_threshold": fdr_threshold,
            "min_abs_dpi": min_abs_dpi,
            "reference": reference,
            "layer": layer,
        },
        tables={"results": df},
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Bucket layout (per-gene isoform ranking + top-K collapse)
# ---------------------------------------------------------------------------


class _BucketLayout(NamedTuple):
    """Per-gene top-K bucket assignment, shared by every group pair.

    The bucket axis is one flat array: gene ``g`` owns the slice
    ``[seg_start[g], seg_start[g] + seg_len[g])``, so every per-pair
    quantity is one vectorised pass plus a :func:`numpy.add.reduceat`.
    """

    gene_ids: np.ndarray   # (G,) object   — genes with ≥ 2 active isoforms
    seg_start: np.ndarray  # (G,) intp     — reduceat offsets
    seg_len: np.ndarray    # (G,) intp     — buckets per gene (≥ 2)
    tx_cols: np.ndarray    # (T,) intp     — contributing transcript columns
    tx_bucket: np.ndarray  # (T,) intp     — bucket index of each column
    labels: np.ndarray     # (B,) object   — bucket label (isoform id / _other)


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

    Transcripts sort by pooled count descending (ties keep column
    order); the first ``top_k`` get their own bucket, the rest share one
    ``_other`` bucket. Zero-count transcripts are dropped and genes left
    with fewer than two active transcripts are absent from the layout.
    ``gene_codes == -1`` excludes a column.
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

    # A bucket holding exactly one transcript shows that isoform's id;
    # only a merged bucket reports ``_other``.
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
) -> dict[str, np.ndarray] | None:
    """Test every gene in ``layout`` for one (group_a, group_b) pair.

    ``colsum_a`` / ``colsum_b`` are per-transcript-column pooled counts
    of the two groups. Returns parallel per-gene arrays, or ``None`` when
    no gene survives the per-group filters.
    """
    if layout.gene_ids.size == 0:
        return None
    B = layout.labels.size
    ba = np.bincount(layout.tx_bucket, weights=colsum_a[layout.tx_cols], minlength=B)
    bb = np.bincount(layout.tx_bucket, weights=colsum_b[layout.tx_cols], minlength=B)
    tot = ba + bb

    starts = layout.seg_start
    n_a = np.add.reduceat(ba, starts)
    n_b = np.add.reduceat(bb, starts)
    # Buckets empty in both groups leave the table (χ² is undefined on an
    # all-zero column).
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

    gid = np.flatnonzero(np.repeat(ok, layout.seg_len))
    ba, bb, tot, keep = ba[gid], bb[gid], tot[gid], keep[gid]
    seg_len = layout.seg_len[ok]
    starts = _segment_starts(seg_len)
    n_a, n_b, k_eff = n_a[ok], n_b[ok], k_eff[ok]

    stat, pval = _chi2_segments(ba, bb, tot, keep, starts, seg_len, n_a, n_b, k_eff)
    delta = bb / np.repeat(n_b, seg_len) - ba / np.repeat(n_a, seg_len)
    dpi, i1, i2 = _dpi_top2_segments(delta, starts, seg_len)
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
    }


def _take_labels(labels: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Gather bucket labels; ``idx < 0`` means no contributor → ``None``."""
    return np.where(idx >= 0, labels[np.maximum(idx, 0)], None)


def _chi2_segments(
    ba: np.ndarray, bb: np.ndarray, tot: np.ndarray, keep: np.ndarray,
    starts: np.ndarray, seg_len: np.ndarray,
    n_a: np.ndarray, n_b: np.ndarray, k_eff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pearson χ² on every gene's 2 × K_eff table at once.

    Term-for-term :func:`scipy.stats.chi2_contingency` with
    ``correction=True``, i.e. Yates' continuity correction when
    ``K_eff == 2``.
    """
    n_rep = np.repeat(n_a + n_b, seg_len)
    e_a = np.repeat(n_a, seg_len) * tot / n_rep
    e_b = np.repeat(n_b, seg_len) * tot / n_rep
    o_a, o_b = ba, bb

    yates = np.repeat(k_eff == 2, seg_len) & keep
    if yates.any():
        o_a = np.where(yates, o_a + np.clip(e_a - o_a, -0.5, 0.5), o_a)
        o_b = np.where(yates, o_b + np.clip(e_b - o_b, -0.5, 0.5), o_b)

    # Dropped buckets get a dummy denominator; their term is masked out.
    e_a = np.where(keep, e_a, 1.0)
    e_b = np.where(keep, e_b, 1.0)
    term = np.where(keep, (o_a - e_a) ** 2 / e_a + (o_b - e_b) ** 2 / e_b, 0.0)
    stat = np.add.reduceat(term, starts)
    return stat, chi2.sf(stat, k_eff - 1)


def _dpi_top2_segments(
    delta: np.ndarray, starts: np.ndarray, seg_len: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segmented scisorseqr ``deltaPI`` (``IsoformTest.R`` lines 73-85).

    Per gene: ``pos = sum of the two largest positive Δ``, ``neg = |sum of
    the two most negative Δ|`` (each padded with 0 when fewer exist);
    ``dPI = +pos`` when ``pos ≥ neg`` else ``−neg``. Returns
    ``(signed_dpi, idx_1, idx_2)`` with the winning side's contributors as
    indices into the flat bucket axis in Δ-ascending order (``-1`` = no
    contributor). Contributors are tracked by index, so a zero-Δ isoform
    is never reported as one.
    """
    gene_of = np.repeat(np.arange(seg_len.size, dtype=np.intp), seg_len)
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
    i1 = np.where(pos_wins, np.where(n_pos >= 2, second_hi, last), starts)
    i2 = np.where(pos_wins, last, second_lo)
    return (
        dpi,
        np.where(n_win >= 1, order[i1], -1),
        np.where(n_win >= 2, order[i2], -1),
    )
