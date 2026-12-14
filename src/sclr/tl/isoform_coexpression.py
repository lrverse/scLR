"""Isoform co-expression network (WGCNA-style TOM + Ward modules).

Computes within-gene isoform proportions per cell (NaN where the gene
has fewer than ``min_total_count`` reads), forms cross-gene Spearman
correlations across isoforms of multi-isoform genes, soft-thresholds to
an adjacency matrix ``|r|^β``, computes the topological overlap matrix
(TOM) on connected nodes, clusters into modules with Ward linkage, and
extracts the first-PC module eigengene per module (oriented positively
with the average module profile).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from sclr._resolvers import (
    edge_table_to_varp,
    resolve_counts_matrix,
    resolve_gene_groups,
    write_uns_payload,
)
from sclr._stats._association import pairwise_spearman_nan_aware
from sclr._stats._usage import gene_incidence
from sclr.pp._mudata_utils import safe_copy

__all__ = ["isoform_coexpression"]

#: Pairs below this |r| get no edge.
_MIN_CORR = 0.15
_ROW_CHUNK = 4096
_EDGE_COLS = ["feature1", "feature2", "r_obs", "weight", "sign", "n_shared_cells"]


def isoform_coexpression(  # noqa: PLR0913
    ldata: LongData,
    *,
    modality: str = "transcript",
    layer: str | None = None,
    min_cells: int = 10,
    min_total_count: float = 3.0,
    min_shared_cells: int = 20,
    soft_power: int | None = 6,
    min_module_size: int = 10,
    max_isoforms: int = 2000,
    key_added: str = "isoform_coexpression",
    copy: bool = False,
) -> LongData | None:
    """Build a cross-gene isoform co-expression network and call modules.

    Parameters
    ----------
    ldata
        Container with ``mod[modality]`` carrying ``var['gene_id']``.
    modality
        Modality to build the network on (default ``"transcript"``).
    layer
        Raw count layer; ``None`` reads ``.X``.
    min_cells
        Minimum cells where an isoform is detected (``> 0``) to enter.
    min_total_count
        Minimum reads a cell needs in an isoform's gene to produce a
        non-NaN within-gene proportion.
    min_shared_cells
        Non-NaN cells a pair needs to be correlated.
    soft_power
        Power ``β > 0`` for the adjacency weight ``|r|^β``; ``None`` uses ``|r|``.
    min_module_size
        Minimum isoforms for a Ward cluster to be kept as a module.
    max_isoforms
        Cap on isoforms entering the pairwise correlation (most-detected
        isoforms from multi-isoform genes kept).
    key_added
        Key under ``mod[modality].uns`` and ``mod[modality].varp``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the modified copy. Writes
    ``mod[modality].uns[key_added]`` with tables ``edges`` (``feature1``,
    ``feature2``, ``r_obs``, ``weight``, ``sign``, ``n_shared_cells``),
    ``modules`` (``feature_id`` / ``module``) and ``module_eigengenes``
    (cells × modules first-PC scores), and the symmetric adjacency to
    ``mod[modality].varp[key_added]``.
    """
    if min_cells < 1:
        msg = f"min_cells must be >= 1; got {min_cells!r}"
        raise ValueError(msg)
    if not np.isfinite(min_total_count) or min_total_count < 0.0:
        msg = f"min_total_count must be finite and >= 0; got {min_total_count!r}"
        raise ValueError(msg)
    if min_shared_cells < 2:
        msg = f"min_shared_cells must be >= 2; got {min_shared_cells!r}"
        raise ValueError(msg)
    if soft_power is not None and (not np.isfinite(soft_power) or soft_power <= 0):
        msg = f"soft_power must be positive or None; got {soft_power!r}"
        raise ValueError(msg)
    if min_module_size < 2:
        msg = f"min_module_size must be >= 2; got {min_module_size!r}"
        raise ValueError(msg)
    if max_isoforms < 1:
        msg = f"max_isoforms must be >= 1; got {max_isoforms!r}"
        raise ValueError(msg)

    tx_ad = ldata.require(modality)
    gene_groups = resolve_gene_groups(tx_ad)
    counts = resolve_counts_matrix(
        tx_ad, layer, require_nonnegative_int=False, sparse=True,
    )
    params = {
        "modality": modality, "layer": layer, "min_cells": min_cells,
        "min_total_count": min_total_count, "min_shared_cells": min_shared_cells,
        "soft_power": soft_power, "min_module_size": min_module_size,
        "max_isoforms": max_isoforms,
    }
    prop, keep_gene_codes = _isoform_proportions(
        counts, gene_groups, tx_ad, min_cells=min_cells,
        min_total_count=min_total_count, max_isoforms=max_isoforms,
    )
    corr = (
        pairwise_spearman_nan_aware(prop, prop.columns, min_shared=min_shared_cells)
        if prop.shape[1] >= 2 else pd.DataFrame(columns=["feature1", "feature2", "r_obs", "n_shared_cells"])
    )
    adj, edges = _adjacency(corr, prop.columns, soft_power=soft_power, gene_codes=keep_gene_codes)
    if len(edges):
        connected = np.flatnonzero(adj.sum(axis=1) > 0.0)
        sub_names = [str(prop.columns[i]) for i in connected]
        modules = _ward_modules(_tom(adj[np.ix_(connected, connected)]), sub_names, min_module_size)
    else:
        modules = {}
    eigengenes = _eigengenes(prop, modules)
    eigengenes.index.name = "cell_id"
    modules_df = pd.DataFrame(
        [(f, m) for m in sorted(modules) for f in modules[m]], columns=["feature_id", "module"],
    )

    if copy:
        ldata = safe_copy(ldata)
        tx_ad = ldata.require(modality)
    write_uns_payload(
        tx_ad, key_added, params=params,
        tables={"edges": edges, "modules": modules_df, "module_eigengenes": eigengenes},
        summary={"n_isoforms": int(prop.shape[1]), "n_edges": len(edges), "n_modules": len(modules)},
    )
    edge_table_to_varp(tx_ad, edges=edges, key=key_added, weight_col="weight")
    return ldata if copy else None


def _isoform_proportions(
    counts: sp.csr_matrix,
    gene_groups: dict[str, np.ndarray],
    tx_ad,
    *,
    min_cells: int,
    min_total_count: float,
    max_isoforms: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Within-gene proportions for detected isoforms of multi-isoform genes (chunked O(nnz))."""
    counts.eliminate_zeros()
    n_cells, n_vars = counts.shape
    detected = np.bincount(counts.indices, minlength=n_vars)
    # Exclude unannotated (blank/NaN gene_id) and single-isoform genes (constant prop == 1.0).
    multi_groups = {g: idx for g, idx in gene_groups.items() if len(idx) >= 2}
    if not multi_groups:
        empty_df = pd.DataFrame(index=tx_ad.obs_names)
        return empty_df, np.empty(0, dtype=np.int64)
    codes, _ = gene_incidence(multi_groups, n_vars)
    keep = np.flatnonzero((codes >= 0) & (detected >= min_cells))
    if keep.size == 0:
        empty_df = pd.DataFrame(index=tx_ad.obs_names)
        return empty_df, np.empty(0, dtype=np.int64)
    if keep.size > max_isoforms:
        keep = keep[np.argsort(-detected[keep], kind="stable")[:max_isoforms]]

    keep_gene_codes = codes[keep]
    uniq_g, keep_local_g = np.unique(keep_gene_codes, return_inverse=True)
    multi_items = list(multi_groups.values())
    active_cols_parts = []
    active_g_parts = []
    for local_g, orig_g in enumerate(uniq_g):
        g_idx = multi_items[int(orig_g)]
        active_cols_parts.append(g_idx)
        active_g_parts.append(np.full(len(g_idx), local_g, dtype=np.int64))
    active_cols = np.concatenate(active_cols_parts)
    active_g = np.concatenate(active_g_parts)
    sub_inc = sp.csr_matrix(
        (np.ones(active_cols.size, dtype=np.float64), (np.arange(active_cols.size), active_g)),
        shape=(active_cols.size, uniq_g.size),
    )

    prop = np.full((n_cells, keep.size), np.nan, dtype=np.float64)
    for r0 in range(0, n_cells, _ROW_CHUNK):
        r1 = min(r0 + _ROW_CHUNK, n_cells)
        blk = counts[r0:r1]
        tot_g = (blk[:, active_cols] @ sub_inc).toarray()
        tot_k = tot_g[:, keep_local_g]
        num_k = blk[:, keep].toarray()
        valid = (tot_k >= min_total_count) & (tot_k > 0.0)
        np.divide(num_k, tot_k, out=prop[r0:r1], where=valid)

    return pd.DataFrame(
        prop, index=tx_ad.obs_names, columns=tx_ad.var_names[keep].astype(str),
    ), keep_gene_codes


def _adjacency(
    corr: pd.DataFrame,
    isoforms: pd.Index,
    *,
    soft_power: int | None,
    gene_codes: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    """``(adjacency, edges)``: symmetric ``|r|^β`` weights for cross-gene pairs with ``|r| ≥ _MIN_CORR``."""
    index = pd.Index(isoforms)
    n = len(index)
    adj = np.zeros((n, n), dtype=np.float64)
    if corr.empty:
        return adj, pd.DataFrame(columns=_EDGE_COLS)
    i = index.get_indexer(corr["feature1"])
    j = index.get_indexer(corr["feature2"])
    r = corr["r_obs"].to_numpy(dtype=np.float64)
    weight = np.abs(r) ** soft_power if soft_power is not None else np.abs(r)
    keep = (np.abs(r) >= _MIN_CORR) & (weight > 0.0) & (gene_codes[i] != gene_codes[j])
    i, j, r, weight = i[keep], j[keep], r[keep], weight[keep]
    adj[i, j] = weight
    adj[j, i] = weight
    edges = pd.DataFrame({
        "feature1": index[i].astype(str), "feature2": index[j].astype(str),
        "r_obs": r, "weight": weight, "sign": np.sign(r),
        "n_shared_cells": corr["n_shared_cells"].to_numpy(dtype=np.int64)[keep],
    }, columns=_EDGE_COLS)
    return adj, edges


def _tom(adj: np.ndarray) -> np.ndarray:
    """Topological overlap ``(a_ij + Σ_k a_ik a_kj) / (min(k_i, k_j) + 1 − a_ij)`` with unit diagonal."""
    k = adj.sum(axis=1)
    denom = np.minimum.outer(k, k) + 1.0 - adj
    tom = np.divide(adj + adj @ adj, denom, out=np.zeros_like(adj), where=denom > 0.0)
    np.fill_diagonal(tom, 1.0)
    return np.clip(tom, 0.0, 1.0)


def _ward_modules(tom: np.ndarray, isoforms: list[str], min_module_size: int) -> dict[int, list[str]]:
    """Cluster ``1 − TOM`` with Ward linkage, dropping modules below ``min_module_size``."""
    n = len(isoforms)
    if n < min_module_size:
        return {}
    if n == 2:
        return {0: list(isoforms)}
    dist = np.clip(1.0 - tom, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    condensed = np.clip(squareform(dist, checks=False), 0.0, 1.0)
    labels = fcluster(
        linkage(condensed, method="ward"),
        t=max(2, int(np.sqrt(n))), criterion="maxclust",
    )
    raw: dict[int, list[str]] = {}
    for iso, lab in zip(isoforms, labels, strict=True):
        raw.setdefault(int(lab), []).append(iso)
    kept = [members for members in raw.values() if len(members) >= min_module_size]
    kept.sort(key=len, reverse=True)
    return dict(enumerate(kept))


def _eigengenes(prop: pd.DataFrame, modules: dict[int, list[str]]) -> pd.DataFrame:
    """First principal component of each module's mean-imputed proportion matrix."""
    if not modules:
        return pd.DataFrame(index=prop.index)
    out = pd.DataFrame(index=prop.index)
    for m, members in sorted(modules.items()):
        arr = prop[members].to_numpy(dtype=np.float64, copy=True)
        col_means = np.nanmean(arr, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        arr = np.where(np.isnan(arr), col_means, arr)
        arr -= arr.mean(axis=0)
        n_rows, n_cols = arr.shape
        if n_rows >= n_cols:
            gram = arr.T @ arr
            _evals, evecs = np.linalg.eigh(gram)
            v1 = evecs[:, -1]
            pc1 = arr @ v1
        else:
            u, s, vt = np.linalg.svd(arr, full_matrices=False)
            v1 = vt[0]
            pc1 = u[:, 0] * s[0]
        align = float(v1.sum())
        if abs(align) < 1e-12:
            align = float(v1[int(np.argmax(np.abs(v1)))])
        out[m] = -pc1 if align < 0.0 else pc1
    return out
