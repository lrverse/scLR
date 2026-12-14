"""Differential Isoform Expression (scisorseqr's DIE test).

Pools isoform counts per cell group, collapses every gene's isoforms
beyond the top ``top_k_isoforms`` (ranked by total count across all
cells) into one ``_other`` bucket, and runs a 2 × K Pearson χ² test on
every pair of groups. The effect size is scisorseqr's ΔΠ: the signed sum
of the two largest proportion shifts on whichever side (positive or
negative) moves further, bounded in ``[-1, 1]``.

Reference: Joglekar et al., *Nature Communications* 2021 (``scisorseqr``,
``IsoformTest.R``).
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
from sclr._stats._usage import group_sum_matrix
from sclr.pp._mudata_utils import safe_copy

__all__ = ["die"]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "statistic", "p_value", "p_adj", "significant", "delta_pi",
    "top_isoform_id", "top_isoform_id_2",
    "n_isoforms_tested", "n_reads_a", "n_reads_b",
]
_RESULT_DTYPES: dict[str, str] = {
    "statistic": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "significant": "bool",
    "delta_pi": "float64",
    "top_isoform_id": "object",
    "top_isoform_id_2": "object",
    "n_isoforms_tested": "int64",
    "n_reads_a": "float64",
    "n_reads_b": "float64",
}
_OTHER_LABEL = "_other"


def _empty_die_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in _RESULT_COLS}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[_RESULT_COLS]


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
    """Differential Isoform Expression (DIE) between cell groups.

    Parameters
    ----------
    ldata
        Container with ``mod['transcript']`` (bearing ``var['gene_id']``)
        and ``mod['gene']``.
    groupby
        Column of ``ldata.mod['gene'].obs`` with the cell group labels.
    top_k_isoforms
        Per-gene isoforms kept as individual buckets; any remaining
        isoforms (when there are at least two) are pooled into ``_other``.
    min_reads
        Minimum total reads a gene needs in *each* group of a pair.
    min_isoforms_per_group
        Minimum non-zero buckets a gene needs in *each* group of a pair.
    fdr_threshold, min_abs_dpi
        Thresholds setting the ``significant`` column
        (``p_adj <= fdr_threshold`` and ``|delta_pi| >= min_abs_dpi``).
    reference
        Test ``(reference, g)`` for every other group ``g``; ``None``
        tests every unordered pair.
    layer
        Transcript count layer; ``None`` reads ``.X``.
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH per pair),
    ``significant``, ``delta_pi`` (Δπ = π_b − π_a, signed sum of the two
    largest shifts on the winning side), ``top_isoform_id`` /
    ``top_isoform_id_2`` (its contributors, Δ ascending; ``_other`` when
    the collapsed bucket wins), ``n_isoforms_tested``, ``n_reads_a`` and
    ``n_reads_b``.
    """
    if top_k_isoforms < 1:
        msg = f"top_k_isoforms must be >= 1; got {top_k_isoforms!r}"
        raise ValueError(msg)
    if min_reads < 0:
        msg = f"min_reads must be >= 0; got {min_reads!r}"
        raise ValueError(msg)
    if min_isoforms_per_group < 1:
        msg = f"min_isoforms_per_group must be >= 1; got {min_isoforms_per_group!r}"
        raise ValueError(msg)
    if not (0.0 <= fdr_threshold <= 1.0):
        msg = f"fdr_threshold must be in [0, 1]; got {fdr_threshold!r}"
        raise ValueError(msg)
    if not (0.0 <= min_abs_dpi <= 1.0):
        msg = f"min_abs_dpi must be in [0, 1]; got {min_abs_dpi!r}"
        raise ValueError(msg)

    gene_modality(ldata)
    tx_ad = ldata.require("transcript")
    groups = resolve_group_labels(ldata, groupby, modality="transcript")
    group_labels = sorted(pd.unique(groups).tolist())
    pairs = resolve_group_pairs(group_labels, reference=reference)
    gene_to_idx = resolve_gene_groups(tx_ad)

    X = resolve_counts_matrix(tx_ad, layer, require_nonnegative_int=True, sparse=True)

    gene_names = np.array(list(gene_to_idx), dtype=object)
    gene_codes = np.full(tx_ad.n_vars, -1, dtype=np.intp)
    for code, idx in enumerate(gene_to_idx.values()):
        gene_codes[idx] = code
    tx_ids = tx_ad.var_names.to_numpy().astype(object)

    group_sums = group_sum_matrix(X, groups, group_labels)
    pooled = group_sums.sum(axis=0)
    layout = _build_bucket_layout(
        pooled, gene_codes, gene_names, tx_ids, top_k=top_k_isoforms,
    )
    g_pos = {g: i for i, g in enumerate(group_labels)}
    frames = []
    for g_a, g_b in pairs:
        res = _evaluate_pair(
            layout, group_sums[g_pos[g_a]], group_sums[g_pos[g_b]],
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
        df = _empty_die_frame()

    if copy:
        ldata = safe_copy(ldata)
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
    order); the first ``top_k`` get their own bucket, any ≥ 2 remaining
    ones share ``_other``, and a lone ``(top_k + 1)``-th isoform keeps
    its own id. Genes with fewer than two non-zero isoforms are dropped.
    """
    active = np.flatnonzero((gene_codes >= 0) & (pooled > 0))
    if active.size == 0:
        empty_i = np.empty(0, dtype=np.intp)
        empty_o = np.empty(0, dtype=object)
        return _BucketLayout(empty_o, empty_i, empty_i, empty_i, empty_i, empty_o)

    # lexsort sorts by the last key first: gene ascending, pooled descending.
    order = np.lexsort((-pooled[active], gene_codes[active]))
    cols = active[order]
    g_of = gene_codes[cols]

    uniq_g, first, raw_n = np.unique(g_of, return_index=True, return_counts=True)
    keep_g = raw_n >= 2
    if not keep_g.any():
        empty_i = np.empty(0, dtype=np.intp)
        empty_o = np.empty(0, dtype=object)
        return _BucketLayout(empty_o, empty_i, empty_i, empty_i, empty_i, empty_o)

    uniq_g, first, raw_n = uniq_g[keep_g], first[keep_g], raw_n[keep_g]
    tx_mask = np.repeat(keep_g, np.unique(g_of, return_counts=True)[1])
    cols = cols[tx_mask]
    n_tx_g = raw_n
    g_start = _segment_starts(n_tx_g)
    tx_g = np.repeat(np.arange(uniq_g.size, dtype=np.intp), n_tx_g)
    rank = np.arange(cols.size, dtype=np.intp) - np.repeat(g_start, n_tx_g)

    seg_len = np.minimum(n_tx_g, top_k + 1)
    seg_start = _segment_starts(seg_len)
    local_bucket = np.minimum(rank, top_k)
    tx_bucket = np.repeat(seg_start, n_tx_g) + local_bucket

    n_buckets = int(seg_len.sum())
    labels = np.empty(n_buckets, dtype=object)
    # Assign the isoform id to each non-collapsed bucket, then overwrite
    # the tail bucket with "_other" where ≥ 2 isoforms fell into it.
    solo = local_bucket < top_k
    labels[tx_bucket[solo]] = tx_ids[cols[solo]]
    exact_tail = (rank == top_k) & (n_tx_g[tx_g] == top_k + 1)
    labels[tx_bucket[exact_tail]] = tx_ids[cols[exact_tail]]
    collapsed = n_tx_g > top_k + 1
    labels[seg_start[collapsed] + top_k] = _OTHER_LABEL

    return _BucketLayout(
        gene_ids=gene_names[uniq_g],
        seg_start=seg_start,
        seg_len=seg_len,
        tx_cols=cols,
        tx_bucket=tx_bucket,
        labels=labels,
    )


# ---------------------------------------------------------------------------
# Per-pair vectorised evaluation
# ---------------------------------------------------------------------------


def _evaluate_pair(
    layout: _BucketLayout,
    colsum_a: np.ndarray,
    colsum_b: np.ndarray,
    *,
    min_reads: int,
    min_isoforms_per_group: int,
) -> dict[str, np.ndarray] | None:
    """Evaluate every gene on one ``(group_a, group_b)`` pair in vectorised passes."""
    if layout.gene_ids.size == 0:
        return None
    n_buckets = layout.labels.size
    ba = np.bincount(layout.tx_bucket, weights=colsum_a[layout.tx_cols], minlength=n_buckets)
    bb = np.bincount(layout.tx_bucket, weights=colsum_b[layout.tx_cols], minlength=n_buckets)

    n_a = np.add.reduceat(ba, layout.seg_start)
    n_b = np.add.reduceat(bb, layout.seg_start)
    nz_a = np.add.reduceat((ba > 0).astype(np.intp), layout.seg_start)
    nz_b = np.add.reduceat((bb > 0).astype(np.intp), layout.seg_start)
    both_nz = (ba + bb) > 0
    k_nz = np.add.reduceat(both_nz.astype(np.intp), layout.seg_start)

    ok = (
        (n_a >= min_reads) & (n_b >= min_reads)
        & (nz_a >= min_isoforms_per_group) & (nz_b >= min_isoforms_per_group)
        & (k_nz >= 2)
    )
    if not ok.any():
        return None

    # Compact to the non-zero buckets of the surviving genes.
    bucket_ok = np.repeat(ok, layout.seg_len) & both_nz
    ba_k = ba[bucket_ok]
    bb_k = bb[bucket_ok]
    labels_k = layout.labels[bucket_ok]
    seg_len_k = k_nz[ok]
    seg_start_k = _segment_starts(seg_len_k)
    n_a_k = n_a[ok]
    n_b_k = n_b[ok]

    stat, pval = _chi2_segments(ba_k, bb_k, seg_start_k, seg_len_k, n_a_k, n_b_k)
    delta = bb_k / np.repeat(n_b_k, seg_len_k) - ba_k / np.repeat(n_a_k, seg_len_k)
    dpi, idx1, idx2 = _dpi_top2_segments(delta, seg_start_k, seg_len_k)

    return {
        "gene_id": layout.gene_ids[ok],
        "statistic": stat,
        "p_value": pval,
        "delta_pi": dpi,
        "top_isoform_id": _take_labels(labels_k, idx1),
        "top_isoform_id_2": _take_labels(labels_k, idx2),
        "n_isoforms_tested": seg_len_k.astype(int),
        "n_reads_a": n_a_k,
        "n_reads_b": n_b_k,
    }


def _take_labels(labels: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.full(idx.size, None, dtype=object)
    have = idx >= 0
    out[have] = labels[idx[have]]
    return out


def _chi2_segments(
    ba: np.ndarray,
    bb: np.ndarray,
    seg_start: np.ndarray,
    seg_len: np.ndarray,
    n_a: np.ndarray,
    n_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """2 × K Pearson χ² without continuity correction on concatenated segments."""
    col = ba + bb
    tot = np.repeat(n_a + n_b, seg_len)
    ea = col * np.repeat(n_a, seg_len) / tot
    eb = col * np.repeat(n_b, seg_len) / tot
    terms = (ba - ea) ** 2 / ea + (bb - eb) ** 2 / eb
    stat = np.add.reduceat(terms, seg_start)
    pval = chi2.sf(stat, df=seg_len - 1)
    return stat, pval


def _dpi_top2_segments(
    delta: np.ndarray,
    seg_start: np.ndarray,
    seg_len: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scisorseqr's ΔΠ and its two contributor indices per gene segment.

    Within each segment, the two largest positive shifts sum to ``pos``
    and the two most negative sum in magnitude to ``neg``. Whichever side
    is larger wins (ties go to positive, within a ``1e-12`` float64
    tolerance so 2-isoform genes with exact opposite shifts never flip on
    1-ULP rounding noise), and the two contributor indices on the winning
    side are returned ordered by Δ ascending (``-1`` when a side has
    fewer than two contributors).
    """
    n_genes = seg_start.size
    g_of = np.repeat(np.arange(n_genes, dtype=np.intp), seg_len)
    bucket_idx = np.arange(delta.size, dtype=np.intp)

    # Sort each segment by delta ascending (ties keep bucket order).
    order = np.lexsort((bucket_idx, delta, g_of))
    d_asc = delta[order]
    idx_asc = bucket_idx[order]

    # Positive side: top two are at the right end of each sorted segment.
    seg_end = seg_start + seg_len
    p1_pos = seg_end - 1
    p2_pos = np.where(seg_len >= 2, seg_end - 2, p1_pos)
    has_p1 = d_asc[p1_pos] > 0
    has_p2 = (seg_len >= 2) & (d_asc[p2_pos] > 0)
    pos_sum = np.where(has_p1, d_asc[p1_pos], 0.0) + np.where(has_p2, d_asc[p2_pos], 0.0)

    # Negative side: two most negative are at the left end of each segment.
    n1_pos = seg_start
    n2_pos = np.where(seg_len >= 2, seg_start + 1, n1_pos)
    has_n1 = d_asc[n1_pos] < 0
    has_n2 = (seg_len >= 2) & (d_asc[n2_pos] < 0)
    neg_sum = -(np.where(has_n1, d_asc[n1_pos], 0.0) + np.where(has_n2, d_asc[n2_pos], 0.0))

    # Order contributors by Δ ascending on whichever side wins:
    # positive side has d[p2] <= d[p1]; negative side has d[n1] <= d[n2].
    pos_i1 = np.where(has_p2, idx_asc[p2_pos], np.where(has_p1, idx_asc[p1_pos], -1))
    pos_i2 = np.where(has_p2, idx_asc[p1_pos], -1)
    neg_i1 = np.where(has_n1, idx_asc[n1_pos], -1)
    neg_i2 = np.where(has_n2, idx_asc[n2_pos], -1)

    pos_wins = pos_sum >= neg_sum - 1e-12
    dpi = np.where(pos_wins, pos_sum, -neg_sum)
    i1 = np.where(pos_wins, pos_i1, neg_i1)
    i2 = np.where(pos_wins, pos_i2, neg_i2)
    return dpi, i1, i2
