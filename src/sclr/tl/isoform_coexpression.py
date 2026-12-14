"""Isoform co-expression modules across genes.

Within-gene isoform proportions are correlated across cells; the
soft-thresholded ``|r|^β`` adjacency is turned into a topological
overlap matrix and cut into modules by Ward clustering. Pairs from the
same gene are excluded, since their proportions are complements.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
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

__all__ = ["isoform_coexpression"]

#: Pairs below this |r| get no edge.
_MIN_CORR = 0.15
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
    """Isoform co-expression network and modules.

    Parameters
    ----------
    ldata
        Container whose ``modality`` carries ``var['gene_id']``.
    modality, layer
        Transcript-type modality and its count layer (``None`` reads ``.X``).
    min_cells
        An isoform must be detected in this many cells.
    min_total_count
        Per-(cell, gene) total below which the cell's proportions for
        that gene are NaN.
    min_shared_cells
        Non-NaN cells a pair needs for its correlation to be kept.
    soft_power
        Edge weight ``|r|^soft_power``; ``None`` uses ``|r|``.
    min_module_size
        Smaller clusters are dissolved.
    max_isoforms
        Cap on the isoforms entering the ``O(n²)`` correlation, ranked by
        detection rate.
    key_added, copy
        ``uns`` and ``varp`` key of the result; return a modified copy.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes
    ``mod[modality].uns[key_added]`` with tables ``edges`` (``feature1``,
    ``feature2``, ``r_obs``, ``weight``, ``sign``, ``n_shared_cells``),
    ``modules`` (``feature_id`` / ``module``) and ``module_eigengenes``
    (cells × modules first-PC scores), and the symmetric adjacency to
    ``mod[modality].varp[key_added]``.
    """
    if copy:
        ldata = ldata.copy()
    tx_ad = ldata.require(modality)
    counts = resolve_counts_matrix(tx_ad, layer, require_nonnegative_int=False)
    gene_groups = resolve_gene_groups(tx_ad)
    params = {
        "modality": modality, "layer": layer, "min_cells": min_cells,
        "min_total_count": min_total_count, "min_shared_cells": min_shared_cells,
        "soft_power": soft_power, "min_module_size": min_module_size,
        "max_isoforms": max_isoforms,
    }
    prop = _isoform_proportions(
        counts, gene_groups, tx_ad, min_cells=min_cells,
        min_total_count=min_total_count, max_isoforms=max_isoforms,
    )
    gene_of = dict(zip(tx_ad.var_names.astype(str), tx_ad.var["gene_id"].astype(str), strict=False))
    corr = (
        pairwise_spearman_nan_aware(prop, prop.columns, min_shared=min_shared_cells)
        if prop.shape[1] >= 4 else pd.DataFrame(columns=["feature1", "feature2", "r_obs", "n_shared_cells"])
    )
    adj, edges = _adjacency(corr, prop.columns, soft_power=soft_power, gene_of=gene_of)
    modules = (
        _ward_modules(_tom(adj), list(prop.columns), min_module_size) if len(edges) else {}
    )
    eigengenes = _eigengenes(prop, modules)
    eigengenes.index.name = "cell_id"
    modules_df = pd.DataFrame(
        [(f, m) for m in sorted(modules) for f in modules[m]], columns=["feature_id", "module"],
    )
    write_uns_payload(
        tx_ad, key_added, params=params,
        tables={"edges": edges, "modules": modules_df, "module_eigengenes": eigengenes},
        summary={"n_isoforms": int(prop.shape[1]), "n_edges": len(edges), "n_modules": len(modules)},
    )
    edge_table_to_varp(tx_ad, edges=edges, key=key_added, weight_col="weight")
    return ldata if copy else None


def _isoform_proportions(
    counts: np.ndarray, gene_groups, tx_ad, *, min_cells: int, min_total_count: float,
    max_isoforms: int,
) -> pd.DataFrame:
    """Cells × isoforms within-gene proportions for the detected isoforms (NaN below ``min_total_count``)."""
    detected = (counts > 0).sum(axis=0)
    keep = np.flatnonzero(detected >= min_cells)
    if len(keep) > max_isoforms:
        keep = keep[np.argsort(-detected[keep], kind="stable")[:max_isoforms]]
    codes, inc = gene_incidence(gene_groups, counts.shape[1])
    totals = np.asarray(counts @ inc)[:, codes[keep]]
    prop = np.where(totals >= min_total_count, counts[:, keep] / np.maximum(totals, 1.0), np.nan)
    return pd.DataFrame(prop, index=tx_ad.obs_names, columns=tx_ad.var_names[keep].astype(str))


def _adjacency(
    corr: pd.DataFrame, isoforms: pd.Index, *, soft_power: int | None, gene_of: dict[str, str],
) -> tuple[np.ndarray, pd.DataFrame]:
    """``(adjacency, edges)``: symmetric ``|r|^β`` weights for cross-gene pairs with ``|r| ≥ _MIN_CORR``."""
    index = pd.Index(isoforms)
    i = index.get_indexer(corr["feature1"])
    j = index.get_indexer(corr["feature2"])
    r = corr["r_obs"].to_numpy(dtype=np.float64)
    weight = np.abs(r) ** soft_power if soft_power is not None else np.abs(r)
    genes = index.map(gene_of).to_numpy()
    keep = (np.abs(r) >= _MIN_CORR) & (weight > 0.0) & (genes[i] != genes[j])
    i, j, r, weight = i[keep], j[keep], r[keep], weight[keep]
    adj = np.zeros((len(index), len(index)), dtype=np.float64)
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
    tom = adj @ adj
    tom += adj
    denom = np.minimum.outer(k, k)
    denom += 1.0
    denom -= adj
    tom /= denom
    np.fill_diagonal(tom, 1.0)
    return tom


def _ward_modules(tom: np.ndarray, isoforms: list[str], min_module_size: int) -> dict[int, list[str]]:
    """Ward clustering on ``1 − TOM`` cut into ``≈ sqrt(n)`` clusters; clusters below ``min_module_size`` are dropped."""
    if len(isoforms) < 2:
        return {}
    condensed = squareform(tom, checks=False)
    np.subtract(1.0, condensed, out=condensed)
    labels = fcluster(
        linkage(condensed, method="ward"), t=max(2, int(np.sqrt(len(isoforms)))), criterion="maxclust",
    )
    groups = pd.Series(isoforms).groupby(labels, sort=True).apply(sorted)
    return dict(enumerate(g for g in groups if len(g) >= min_module_size))


def _eigengenes(prop: pd.DataFrame, modules: dict[int, list[str]]) -> pd.DataFrame:
    """First principal component of each module's proportions (mean-imputed), oriented to a non-negative sum."""
    out = {}
    for m, members in modules.items():
        sub = prop[members]
        arr = sub.fillna(sub.mean()).fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        arr -= arr.mean(axis=0)
        if np.allclose(arr, 0.0):
            out[m] = np.zeros(len(prop))
            continue
        U, s, _ = np.linalg.svd(arr, full_matrices=False)
        pc1 = U[:, 0] * s[0]
        out[m] = -pc1 if pc1.sum() < 0 else pc1
    return pd.DataFrame(out, index=prop.index)
