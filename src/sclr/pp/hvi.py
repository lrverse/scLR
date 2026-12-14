"""Highly variable isoforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import gene_modality, require_layer, resolve_gene_groups
from sclr._stats._usage import gene_incidence


def _sparse_within_gene_variance(
    P,
    gene_groups: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact two-pass per-transcript variance over cells where the gene is detected, in O(nnz).

    Returns ``(scores, observed, codes)`` matching ``np.nanvar`` on
    ``nan_undetected_composition(P, gene_groups)`` without densifying ``P``.
    """
    n_cells, n_tx = P.shape
    codes, inc = gene_incidence(gene_groups, n_tx)
    scores = np.full(n_tx, -np.inf, dtype=np.float64)
    observed = np.zeros(n_tx, dtype=bool)
    n_genes = len(gene_groups)

    P_csr = P.tocsr(copy=False)
    if not P_csr.has_canonical_format:
        P_csr = P_csr.copy()
        P_csr.sum_duplicates()

    data = P_csr.data
    if data.size:
        if np.isinf(data).any():
            msg = "composition layer contains infinite values"
            raise ValueError(msg)
        if np.nanmin(data) < 0.0:
            msg = (
                "the matrix is not a per-gene composition — it holds negative values "
                f"(min {float(np.nanmin(data))!r}); pass the pp.normalize_proportion layer."
            )
            raise ValueError(msg)

    if n_cells == 0 or n_tx == 0 or n_genes == 0 or P_csr.nnz == 0:
        return scores, observed, codes

    # A (cell, gene) block is detected iff it has at least one finite positive entry.
    pos_mask = np.isfinite(data) & (data > 0.0)
    if not pos_mask.any():
        return scores, observed, codes

    pos_rows = np.repeat(np.arange(n_cells, dtype=np.int64), np.diff(P_csr.indptr))[pos_mask]
    pos_cols = P_csr.indices[pos_mask]
    P_pos = sp.csr_matrix(
        (np.ones(pos_rows.size, dtype=np.float64), (pos_rows, pos_cols)),
        shape=(n_cells, n_tx),
    )
    G_det = (P_pos @ inc).tocsr()
    G_det.eliminate_zeros()
    N_gene = np.bincount(G_det.indices, minlength=n_genes).astype(np.int64)

    N = np.zeros(n_tx, dtype=np.int64)
    mapped = codes >= 0
    N[mapped] = N_gene[codes[mapped]]

    # Subtract partial explicit NaNs that fall inside detected (cell, gene) blocks.
    nan_mask = np.isnan(data)
    if nan_mask.any():
        nan_rows = np.repeat(np.arange(n_cells, dtype=np.int64), np.diff(P_csr.indptr))[nan_mask]
        nan_cols = P_csr.indices[nan_mask]
        nan_genes = codes[nan_cols]
        in_gene = nan_genes >= 0
        nan_rows, nan_cols, nan_genes = nan_rows[in_gene], nan_cols[in_gene], nan_genes[in_gene]
        if nan_rows.size:
            G_det.sort_indices()
            chunk_rows = 4096
            nan_in_det = np.zeros(n_tx, dtype=np.int64)
            # Group NaNs by row range so 64-bit keys (local_row * n_genes + gene) never overflow.
            order = np.argsort(nan_rows, kind="stable")
            nan_rows, nan_cols, nan_genes = nan_rows[order], nan_cols[order], nan_genes[order]
            lo_ptr = 0
            n_nan = nan_rows.size
            while lo_ptr < n_nan:
                r0 = int(nan_rows[lo_ptr])
                r1 = min(r0 + chunk_rows, n_cells)
                hi_ptr = int(np.searchsorted(nan_rows, r1, side="left"))
                gp0, gp1 = int(G_det.indptr[r0]), int(G_det.indptr[r1])
                if gp0 < gp1:
                    g_local = np.repeat(np.arange(r1 - r0, dtype=np.int64), np.diff(G_det.indptr[r0 : r1 + 1]))
                    det_keys = g_local * n_genes + G_det.indices[gp0:gp1].astype(np.int64)
                    q_keys = (nan_rows[lo_ptr:hi_ptr] - r0) * n_genes + nan_genes[lo_ptr:hi_ptr]
                    pos_s = np.searchsorted(det_keys, q_keys)
                    found = (pos_s < det_keys.size) & (det_keys[np.minimum(pos_s, det_keys.size - 1)] == q_keys)
                    if found.any():
                        nan_in_det += np.bincount(nan_cols[lo_ptr:hi_ptr][found], minlength=n_tx)
                lo_ptr = hi_ptr
            N[mapped] -= nan_in_det[mapped]

    # Exact two-pass variance: sum((x - mu)^2 for x > 0) + (N - k_pos) * mu^2, divided by N.
    # Every term is non-negative, avoiding one-pass catastrophic cancellation on constant isoforms.
    mapped_pos = codes[pos_cols] >= 0
    m_cols = pos_cols[mapped_pos]
    m_vals = data[pos_mask][mapped_pos].astype(np.float64, copy=False)

    k_pos = np.bincount(m_cols, minlength=n_tx).astype(np.int64)
    s1 = np.bincount(m_cols, weights=m_vals, minlength=n_tx)
    observed = mapped & (N > 0)
    mu = np.zeros(n_tx, dtype=np.float64)
    mu[observed] = s1[observed] / N[observed]

    ss_pos = np.bincount(m_cols, weights=(m_vals - mu[m_cols]) ** 2, minlength=n_tx)
    scores[observed] = (ss_pos[observed] + (N[observed] - k_pos[observed]) * (mu[observed] ** 2)) / N[observed]
    return scores, observed, codes


def _dense_within_gene_variance(
    P: np.ndarray,
    gene_groups: dict[str, np.ndarray],
    *,
    chunk_cols: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked-by-gene exact variance on a dense composition matrix without copying the full matrix."""
    arr = np.asarray(P)
    n_cells, n_tx = arr.shape
    codes, _ = gene_incidence(gene_groups, n_tx)
    scores = np.full(n_tx, -np.inf, dtype=np.float64)
    observed = np.zeros(n_tx, dtype=bool)

    if arr.size:
        if np.isinf(arr).any():
            msg = "composition layer contains infinite values"
            raise ValueError(msg)
        if np.nanmin(arr, initial=0.0) < 0.0:
            msg = (
                "the matrix is not a per-gene composition — it holds negative values "
                f"(min {float(np.nanmin(arr))!r}); pass the pp.normalize_proportion layer."
            )
            raise ValueError(msg)

    if n_cells == 0 or n_tx == 0 or not gene_groups:
        return scores, observed, codes

    # Batch complete gene groups into chunks of ~chunk_cols columns.
    batch_cols: list[np.ndarray] = []
    batch_groups: list[np.ndarray] = []
    batch_size = 0

    def _flush() -> None:
        if not batch_cols:
            return
        cols_idx = np.concatenate(batch_cols)
        sub = np.asarray(arr[:, cols_idx], dtype=np.float64).copy()
        offset = 0
        for g_idx in batch_groups:
            k = g_idx.size
            block = sub[:, offset : offset + k]
            undetected = np.nansum(block, axis=1) <= 0.0
            block[undetected, :] = np.nan
            offset += k
        obs_sub = ~np.isnan(sub).all(axis=0)
        observed[cols_idx] = obs_sub
        if obs_sub.any():
            scores[cols_idx[obs_sub]] = np.nanvar(sub[:, obs_sub], axis=0)

    for g_idx in gene_groups.values():
        if g_idx.size == 0:
            continue
        if batch_size and batch_size + g_idx.size > chunk_cols:
            _flush()
            batch_cols.clear()
            batch_groups.clear()
            batch_size = 0
        batch_cols.append(g_idx)
        batch_groups.append(g_idx)
        batch_size += g_idx.size
    _flush()
    return scores, observed, codes


def highly_variable_isoforms(
    ldata: LongData,
    *,
    modality: str = "transcript",
    layer: str = "proportion",
    n_top: int = 2000,
    min_mean_gene_count: float = 5,
    gene_counts_layer: str | None = None,
    copy: bool = False,
) -> LongData | None:
    """Rank transcripts by the variance of their within-gene proportion across cells.

    Cells in which a transcript's gene is undetected are excluded from
    its variance; unobserved or unannotated transcripts are not eligible.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to score; its ``var["gene_id"]`` groups features by gene.
    layer
        Composition layer written by :func:`normalize_proportion`.
    n_top
        Number of transcripts flagged ``highly_variable``.
    min_mean_gene_count
        Only transcripts whose gene has at least this mean count per cell
        in ``mod["gene"]`` are eligible; ``0`` disables the filter.
    gene_counts_layer
        Layer on ``mod["gene"]`` used for ``min_mean_gene_count``; ``None``
        reads ``mod["gene"].X`` (must not be log-transformed).
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy); writes ``var["hvi_rank"]`` (0 = most variable,
    -1 = not selected) and ``var["highly_variable"]``.
    """
    if isinstance(n_top, bool) or not isinstance(n_top, (int, np.integer)) or int(n_top) < 0:
        msg = f"n_top must be a non-negative integer, got {n_top!r}"
        raise ValueError(msg)
    if (
        isinstance(min_mean_gene_count, bool)
        or not isinstance(min_mean_gene_count, (int, float, np.integer, np.floating))
        or not np.isfinite(min_mean_gene_count)
        or float(min_mean_gene_count) < 0.0
    ):
        msg = f"min_mean_gene_count must be a finite number >= 0, got {min_mean_gene_count!r}"
        raise ValueError(msg)

    ad_check = ldata.require(modality)
    require_layer(ad_check, layer, modality=modality, producer="sclr.pp.normalize_proportion")
    gene_groups = resolve_gene_groups(ad_check)
    if min_mean_gene_count > 0:
        gene_check = gene_modality(ldata)
        if gene_counts_layer is None and "log1p" in gene_check.uns:
            msg = (
                "mod['gene'].X is log-transformed (uns['log1p']); pass gene_counts_layer= "
                "pointing at raw counts or set min_mean_gene_count=0"
            )
            raise ValueError(msg)
        require_layer(gene_check, gene_counts_layer, modality="gene")

    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[modality]
    P = require_layer(ad, layer, modality=modality, producer="sclr.pp.normalize_proportion")
    if hasattr(P, "to_memory"):
        P = P.to_memory()

    if sp.issparse(P):
        scores, observed, codes = _sparse_within_gene_variance(P, gene_groups)
    else:
        scores, observed, codes = _dense_within_gene_variance(P, gene_groups)

    eligible = observed & (codes >= 0)
    if min_mean_gene_count > 0 and eligible.any():
        gene = gene_modality(ldata)
        gX = require_layer(gene, gene_counts_layer, modality="gene")
        if hasattr(gX, "to_memory"):
            gX = gX.to_memory()
        if gene.n_obs == 0:
            eligible[:] = False
        else:
            gene_mean = pd.Series(
                np.asarray(gX.sum(axis=0, dtype=np.float64), dtype=np.float64).ravel() / gene.n_obs,
                index=gene.var_names,
            )
            raw_gid = ad.var["gene_id"]
            mapped_mean = np.zeros(ad.n_vars, dtype=np.float64)
            valid_gid = ~raw_gid.isna().to_numpy()
            if valid_gid.any():
                vpos = np.flatnonzero(valid_gid)
                clean_gid = raw_gid.iloc[vpos].astype(str).str.strip()
                non_empty = (clean_gid != "").to_numpy()
                if non_empty.any():
                    mapped_mean[vpos[non_empty]] = (
                        gene_mean.reindex(clean_gid.to_numpy()[non_empty]).fillna(0.0).to_numpy()
                    )
            eligible &= mapped_mean >= float(min_mean_gene_count)

    rank = np.full(ad.n_vars, -1, dtype=np.int64)
    n_top_int = int(n_top)
    if n_top_int > 0:
        idx = np.flatnonzero(eligible)
        top = idx[np.argsort(-scores[idx], kind="stable")][:n_top_int]
        rank[top] = np.arange(top.size, dtype=np.int64)
    ad.var["hvi_rank"] = rank
    ad.var["highly_variable"] = rank >= 0
    return ldata if copy else None
