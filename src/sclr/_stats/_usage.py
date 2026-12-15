"""Per-cell and per-gene isoform-usage summaries.

Dominant transcript and its per-cell fraction, sparse isoform entropy, the
undetected-block decoder for composition layers, and the coverage gate
that decides which genes are testable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._resolvers import dense_matrix, require_layer

__all__ = [
    "dominant_fraction",
    "dominant_tx_per_gene",
    "gene_incidence",
    "gene_passes_coordination_filter",
    "group_sum_matrix",
    "isoform_entropy_per_cell_gene",
    "nan_undetected_composition",
    "proportion_within_gene",
]

_DOMINANT_COLS = [
    "dominant_tx_id", "dominant_tx_pos", "pooled_count", "pooled_total",
    "pooled_margin", "n_isoforms",
]


def gene_incidence(gene_groups: Mapping[str, np.ndarray], n_cols: int) -> tuple[np.ndarray, sp.csr_matrix]:
    """Return ``(gene_codes, incidence)`` for the columns of a transcript matrix.

    ``gene_codes`` gives each column's position in ``gene_groups`` (``-1``
    for a column outside every group); ``incidence`` is the
    ``(n_cols, n_genes)`` 0/1 CSR, with an empty row for such a column.
    """
    codes = np.full(n_cols, -1, dtype=np.int64)
    for code, idx in enumerate(gene_groups.values()):
        codes[idx] = code
    cols = np.flatnonzero(codes >= 0)
    inc = sp.csr_matrix(
        (np.ones(cols.size, dtype=np.float64), (cols, codes[cols])),
        shape=(n_cols, len(gene_groups)),
    )
    return codes, inc


def group_sum_matrix(
    X,
    groups: pd.Series | np.ndarray,
    group_labels: Sequence[str],
) -> np.ndarray:
    """Sum ``X`` (cells × features) per group in O(nnz) via a sparse indicator matmul.

    Returns a dense ``(len(group_labels), X.shape[1])`` ``float64`` array.
    Rows whose label is absent from ``group_labels`` (e.g. NaN) are excluded.
    """
    n_obs = X.shape[0]
    n_groups = len(group_labels)
    if n_groups == 0 or X.shape[1] == 0:
        return np.zeros((n_groups, X.shape[1]), dtype=np.float64)
    label_to_code = {g: i for i, g in enumerate(group_labels)}
    g_arr = np.asarray(groups, dtype=object)
    codes = np.fromiter((label_to_code.get(v, -1) for v in g_arr), dtype=np.int64, count=n_obs)
    valid = np.flatnonzero(codes >= 0)
    ind = sp.csr_matrix(
        (np.ones(valid.size, dtype=np.float64), (codes[valid], valid)),
        shape=(n_groups, n_obs),
    )
    if hasattr(X, "to_memory"):
        X = X.to_memory()
    res = ind @ X
    if sp.issparse(res):
        return res.toarray().astype(np.float64, copy=False)
    return np.asarray(res, dtype=np.float64)


def nan_undetected_composition(
    proportions, gene_groups: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Dense copy of a composition matrix with every all-zero ``(cell, gene)`` block set to NaN.

    Accepts either sparse or dense input. :func:`sclr.pp.normalize_proportion`
    writes ``0.0`` where a cell never detected a gene; a block whose finite
    entries sum to exactly 0 therefore means "not measured", which NaN-aware
    statistics must not average in as zero. Partial NaNs inside a detected
    block are preserved without wiping the remaining finite entries. Negative
    values (a centred layer) raise :class:`ValueError`.
    """
    arr = dense_matrix(proportions, copy=True)
    n_cols = arr.shape[1]
    if np.nanmin(arr, initial=0.0) < 0.0:
        msg = (
            "the matrix is not a per-gene composition — it holds negative values "
            f"(min {float(np.nanmin(arr))!r}); pass the pp.normalize_proportion layer."
        )
        raise ValueError(msg)
    if not gene_groups or n_cols == 0:
        return arr
    codes, inc = gene_incidence(gene_groups, n_cols)
    cols = np.flatnonzero(codes >= 0)
    if cols.size == 0:
        return arr
    finite_sum = np.nan_to_num(arr, nan=0.0) @ inc
    detected = finite_sum > 0.0
    if cols.size == n_cols:
        arr[~detected[:, codes]] = np.nan
    else:
        block = arr[:, cols]
        block[~detected[:, codes[cols]]] = np.nan
        arr[:, cols] = block
    return arr


def proportion_within_gene(
    counts,
    gene_ids,
    *,
    pseudocount: float = 0.0,
    chunk_rows: int = 4096,
):
    """Divide each entry of ``counts`` (cells × features) by its (cell, gene) total.

    Features whose ``gene_id`` is missing (NaN/None) or blank stay ``0.0``
    rather than pooling into a synthetic ``""`` or ``"nan"`` gene. For sparse
    inputs with ``pseudocount == 0``, runs in row chunks in O(nnz) time and
    memory without materialising a dense ``(n_cells, n_genes)`` totals matrix.
    """
    n_cells, n_features = counts.shape
    is_sparse = sp.issparse(counts)
    raw = pd.Series(gene_ids)
    valid_gene = ~raw.isna().to_numpy()
    codes = np.full(n_features, -1, dtype=np.int64)
    if n_features and valid_gene.any():
        vpos = np.flatnonzero(valid_gene)
        vals = raw.iloc[vpos].astype(str).str.strip()
        non_empty = (vals != "").to_numpy()
        vpos = vpos[non_empty]
        if vpos.size:
            mapped_codes, uniques = pd.factorize(vals.to_numpy()[non_empty], sort=False)
            codes[vpos] = mapped_codes
            n_groups = len(uniques)
        else:
            n_groups = 0
    else:
        n_groups = 0

    if n_cells == 0 or n_features == 0 or n_groups == 0:
        if is_sparse and pseudocount == 0.0:
            return sp.csr_matrix(counts.shape, dtype=np.float32)
        return np.zeros(counts.shape, dtype=np.float32)

    if is_sparse and pseudocount == 0.0:
        csr = counts.tocsr(copy=False)
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        if csr.nnz == 0:
            return sp.csr_matrix(counts.shape, dtype=np.float32)
        out_data = np.zeros(csr.nnz, dtype=np.float32)
        indptr = csr.indptr
        indices = csr.indices
        data = csr.data
        for r0 in range(0, n_cells, chunk_rows):
            r1 = min(r0 + chunk_rows, n_cells)
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            c_idx = indices[p0:p1]
            c_codes = codes[c_idx]
            valid = c_codes >= 0
            if not valid.any():
                continue
            local_rows = np.repeat(np.arange(r1 - r0, dtype=np.int64), np.diff(indptr[r0 : r1 + 1]))
            v_data = data[p0:p1][valid].astype(np.float64, copy=False)
            keys = local_rows[valid] * n_groups + c_codes[valid]
            _, inv = np.unique(keys, return_inverse=True)
            denom = np.bincount(inv, weights=v_data)[inv]
            chunk_out = np.zeros(p1 - p0, dtype=np.float32)
            chunk_out[valid] = np.where(denom > 0.0, v_data / denom, 0.0).astype(np.float32)
            out_data[p0:p1] = chunk_out
        out = sp.csr_matrix((out_data, indices.copy(), indptr.copy()), shape=counts.shape, dtype=np.float32)
        out.eliminate_zeros()
        return out

    valid_cols = np.flatnonzero(codes >= 0)
    mapped_codes = codes[valid_cols]
    inc = sp.csr_matrix(
        (np.ones(valid_cols.size, dtype=np.float64), (valid_cols, mapped_codes)),
        shape=(n_features, n_groups),
    )
    group_sizes = np.bincount(mapped_codes, minlength=n_groups).astype(np.float64)
    src = counts.tocsr(copy=False) if is_sparse else np.asarray(counts, dtype=np.float64)
    out_dense = np.zeros((n_cells, n_features), dtype=np.float32)
    for r0 in range(0, n_cells, chunk_rows):
        r1 = min(r0 + chunk_rows, n_cells)
        block = src[r0:r1].toarray().astype(np.float64, copy=False) if is_sparse else np.asarray(src[r0:r1], dtype=np.float64)
        totals = np.asarray(block @ inc, dtype=np.float64)
        if pseudocount:
            totals += pseudocount * group_sizes
        numer = block[:, valid_cols] + pseudocount if pseudocount else block[:, valid_cols]
        denom = totals[:, mapped_codes]
        res = np.zeros_like(numer, dtype=np.float64)
        np.divide(numer, denom, out=res, where=denom > 0.0)
        out_dense[r0:r1, valid_cols] = res.astype(np.float32)
    return out_dense


def dominant_tx_per_gene(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: Mapping[str, np.ndarray],
    X=None,
) -> pd.DataFrame:
    """Compute the dominant transcript of every gene on counts pooled over all cells.

    Indexed by ``gene_id`` with ``dominant_tx_id``, ``dominant_tx_pos``
    (position in the gene's transcript list), ``pooled_count``,
    ``pooled_total``, ``pooled_margin`` (``(top1 − top2) / total``) and
    ``n_isoforms``.
    """
    if X is None:
        X = require_layer(tx_ad, counts_layer, modality="transcript")
    if hasattr(X, "to_memory"):
        X = X.to_memory()
    var_names = tx_ad.var_names
    pooled = np.asarray(X.sum(axis=0, dtype=np.float64), dtype=np.float64).ravel()
    rows = {}
    for g, idx in gene_groups.items():
        p = pooled[idx]
        if p.size == 0:
            continue
        top = np.sort(p)[::-1]
        total = float(p.sum())
        if p.size > 1:
            margin = float((top[0] - top[1]) / total) if total > 0.0 else 0.0
        else:
            margin = float(total > 0.0)
        pos = int(np.argmax(p))
        rows[g] = (str(var_names[idx[pos]]), pos, float(p[pos]), total, margin, int(p.size))
    dom = pd.DataFrame.from_dict(rows, orient="index", columns=_DOMINANT_COLS)
    dom.index.name = "gene_id"
    return dom


def _fractions(
    X, obs_names: pd.Index, gene_groups: Mapping[str, np.ndarray], dom: pd.DataFrame,
    min_total_count: float, genes: Sequence[str],
) -> pd.DataFrame:
    genes = list(genes)
    if not genes:
        return pd.DataFrame(np.empty((X.shape[0], 0), dtype=np.float64), index=obs_names, columns=[])
    sub_groups = {g: gene_groups[g] for g in genes}
    codes, _ = gene_incidence(sub_groups, X.shape[1])
    cols = np.flatnonzero(codes >= 0)
    sub_codes = codes[cols]
    X_sub = X[:, cols]
    if hasattr(X_sub, "to_memory"):
        X_sub = X_sub.to_memory()
    sub_inc = sp.csr_matrix(
        (np.ones(cols.size, dtype=np.float64), (np.arange(cols.size), sub_codes)),
        shape=(cols.size, len(genes)),
    )
    tot = dense_matrix(X_sub @ sub_inc, copy=False)
    col_pos = np.full(X.shape[1], -1, dtype=np.int64)
    col_pos[cols] = np.arange(cols.size, dtype=np.int64)
    dom_cols = np.array(
        [col_pos[gene_groups[g][int(dom.at[g, "dominant_tx_pos"])]] for g in genes], dtype=np.int64,
    )
    dom_inc = sp.csr_matrix(
        (np.ones(len(genes), dtype=np.float64), (dom_cols, np.arange(len(genes)))),
        shape=(cols.size, len(genes)),
    )
    num = dense_matrix(X_sub @ dom_inc, copy=False)
    valid = np.isfinite(tot) & np.isfinite(num) & (tot >= min_total_count) & (tot > 0.0)
    frac = np.divide(num, tot, out=np.full(tot.shape, np.nan, dtype=np.float64), where=valid)
    return pd.DataFrame(frac, index=obs_names, columns=genes)


def dominant_fraction(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: dict[str, np.ndarray],
    min_total_count: float = 3,
    genes: Sequence[str] | None = None,
    X=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the dominant transcript of every gene and each cell's fraction of it.

    Returns ``(dominant_tx, fractions)``: the :func:`dominant_tx_per_gene`
    table and a cells × ``genes`` frame (default: every gene; ids without
    transcripts are dropped), NaN where the cell's gene total is below
    ``min_total_count`` or zero.
    """
    if X is None:
        X = require_layer(tx_ad, counts_layer, modality="transcript")
    dom = dominant_tx_per_gene(tx_ad, counts_layer=counts_layer, gene_groups=gene_groups, X=X)
    genes = list(dom.index) if genes is None else [g for g in dict.fromkeys(genes) if g in dom.index]
    return dom, _fractions(X, tx_ad.obs_names, gene_groups, dom, min_total_count, genes)


def isoform_entropy_per_cell_gene(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: dict[str, np.ndarray],
    min_total_count: float = 3,
    genes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Shannon entropy (nats) of isoform usage per (cell, gene); NaN below ``min_total_count`` or zero.

    Computed sparsely in O(nnz) without densifying ``(n_cells, n_tx)``.
    Rounded to 12 decimals, so cells holding the same counts in a different
    isoform order tie exactly in rank tests instead of being ordered by
    float64 summation noise.
    """
    X = require_layer(tx_ad, counts_layer, modality="transcript")
    target_genes = list(gene_groups) if genes is None else [g for g in dict.fromkeys(genes) if g in gene_groups]
    if not target_genes:
        cols_out = [] if genes is None else list(genes)
        return pd.DataFrame(
            np.full((tx_ad.n_obs, len(cols_out)), np.nan, dtype=np.float64),
            index=tx_ad.obs_names, columns=cols_out,
        )

    sub_groups = {g: gene_groups[g] for g in target_genes}
    codes_full, _ = gene_incidence(sub_groups, X.shape[1])
    cols = np.flatnonzero(codes_full >= 0)
    H = _entropy_block(X[:, cols], codes_full[cols], len(target_genes), min_total_count)
    out = pd.DataFrame(H, index=tx_ad.obs_names, columns=target_genes)
    return out if genes is None else out.reindex(columns=list(genes))


def _entropy_block(
    X_slice, sub_codes: np.ndarray, n_genes: int, min_total_count: float,
) -> np.ndarray:
    """Per-(cell, gene) Shannon entropy (nats, rounded to 12 decimals) for one gene block."""
    if hasattr(X_slice, "to_memory"):
        X_slice = X_slice.to_memory()
    n_obs = X_slice.shape[0]
    if n_genes == 0 or X_slice.shape[1] == 0:
        return np.full((n_obs, n_genes), np.nan, dtype=np.float64)
    if sp.issparse(X_slice):
        X_csr = X_slice.tocsr().astype(np.float64, copy=True)
    else:
        X_csr = sp.csr_matrix(np.asarray(X_slice, dtype=np.float64))

    bad_mask = ~np.isfinite(X_csr.data)
    if np.any(X_csr.data[~bad_mask] < 0.0):
        msg = "isoform_entropy_per_cell_gene requires non-negative counts."
        raise ValueError(msg)

    sub_inc = sp.csr_matrix(
        (np.ones(X_csr.shape[1], dtype=np.float64), (np.arange(X_csr.shape[1]), sub_codes)),
        shape=(X_csr.shape[1], n_genes),
    )
    nan_gene = np.zeros((n_obs, n_genes), dtype=bool)
    if bad_mask.any():
        bad_csr = sp.csr_matrix(
            (bad_mask.astype(np.float64), X_csr.indices, X_csr.indptr),
            shape=X_csr.shape,
        )
        nan_gene = dense_matrix(bad_csr @ sub_inc, copy=False) > 0.0
        X_csr.data[bad_mask] = 0.0

    X_csr.eliminate_zeros()
    totals = dense_matrix(X_csr @ sub_inc, copy=False)

    if X_csr.nnz:
        row_ids = np.repeat(np.arange(n_obs), np.diff(X_csr.indptr))
        gene_ids = sub_codes[X_csr.indices]
        denom = totals[row_ids, gene_ids]
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(denom > 0.0, X_csr.data / denom, 0.0)
            plogp_data = np.where(p > 0.0, p * np.log(p), 0.0)
        plogp = sp.csr_matrix((plogp_data, X_csr.indices, X_csr.indptr), shape=X_csr.shape)
        H = np.round(-(dense_matrix(plogp @ sub_inc, copy=False)), 12) + 0.0
    else:
        H = np.zeros((n_obs, n_genes), dtype=np.float64)

    H[(~(totals >= min_total_count)) | (totals <= 0.0) | nan_gene] = np.nan
    return H


def gene_passes_coordination_filter(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: dict[str, np.ndarray],
    min_isoforms: int = 2,
    min_cells_expressed: int = 50,
    min_cells_multi_isoform: int = 20,
    min_cells_per_isoform: int = 10,
    min_isoforms_with_enough_cells: int = 2,
    X=None,
) -> tuple[list[str], pd.DataFrame]:
    """Genes with enough isoforms, cells and multi-isoform cells to test.

    A gene passes when it has ``min_isoforms`` isoforms, of which
    ``min_isoforms_with_enough_cells`` are each detected (> 0) in at least
    ``min_cells_per_isoform`` cells, at least 1 isoform detected in
    ``min_cells_expressed`` cells, and ≥ 2 isoforms detected in
    ``min_cells_multi_isoform`` cells. Returns ``(gene_ids, stats)`` with
    ``stats`` indexed by ``gene_id`` (``n_isoforms``, ``n_cells_expressed``,
    ``n_cells_multi_isoform``, ``n_qualifying_isoforms``).
    """
    if X is None:
        X = require_layer(tx_ad, counts_layer, modality="transcript")
    if hasattr(X, "to_memory"):
        X = X.to_memory()
    X_csc = X.tocsc() if sp.issparse(X) else sp.csc_matrix(X)
    X_bin = (X_csc > 0).astype(np.int32)
    cells_per_isoform = np.asarray(X_bin.sum(axis=0)).ravel()

    cand_groups: dict[str, np.ndarray] = {}
    cand_meta: list[tuple[str, int, int]] = []
    for gene_id, idx in gene_groups.items():
        if len(idx) < min_isoforms:
            continue
        n_qual = int(np.sum(cells_per_isoform[idx] >= min_cells_per_isoform))
        if n_qual < min_isoforms_with_enough_cells:
            continue
        cand_groups[gene_id] = idx
        cand_meta.append((gene_id, len(idx), n_qual))

    rows = {}
    if cand_groups:
        _codes, inc = gene_incidence(cand_groups, X_bin.shape[1])
        M = (X_bin @ inc).tocsc()
        n_expr_all = np.diff(M.indptr)
        n_multi_all = np.asarray((M >= 2).sum(axis=0)).ravel()
        for pos, (gene_id, n_iso, n_qual) in enumerate(cand_meta):
            n_expr = int(n_expr_all[pos])
            n_multi = int(n_multi_all[pos])
            if n_expr >= min_cells_expressed and n_multi >= min_cells_multi_isoform:
                rows[gene_id] = (n_iso, n_expr, n_multi, n_qual)

    stats = pd.DataFrame.from_dict(
        rows, orient="index",
        columns=["n_isoforms", "n_cells_expressed", "n_cells_multi_isoform", "n_qualifying_isoforms"],
    )
    stats.index.name = "gene_id"
    return list(rows), stats
