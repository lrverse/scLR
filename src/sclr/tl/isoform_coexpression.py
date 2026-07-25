"""Isoform co-expression network.

WGCNA-style analysis at the isoform level: pairwise Spearman
correlation → soft-threshold adjacency → topological overlap measure
(TOM) → hierarchical clustering → module detection.

Unlike ``tl.coordinated_splicing``, which targets gene-level dominant-
fraction coordination, this tool works on **per-isoform within-gene
proportions**: each isoform's fraction of total gene expression in each
cell. This captures cross-gene isoform covariation — isoforms from
different genes that are used together (e.g. isoforms from the same
pathway, or cell-state-specific isoform programs).

Module detection uses **hierarchical clustering** on ``1 - TOM`` (pure
scipy, zero extra dependencies), cut to a fixed ``≈ sqrt(n)`` clusters —
a deliberately simplified stand-in for WGCNA's average-linkage +
dynamic-tree-cut.

Same-gene pairs are excluded throughout: within-gene proportions are
complements, so their correlation is an artefact of the parameterisation.

Storage: results land in ``ldata.mod[modality].uns[key_added]``, and the
adjacency in ``mod.varp[key_added]``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from lrdata import LongData

from sclr._resolvers import (
    edge_table_to_varp,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    write_uns_payload,
)
from sclr._stats._association import pairwise_spearman_nan_aware


__all__ = ["isoform_coexpression"]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def isoform_coexpression(
    ldata: LongData,
    *,
    modality: str = "transcript",
    layer: Optional[str] = None,
    min_cells: int = 10,
    min_total_count: float = 3.0,
    min_shared_cells: int = 20,
    soft_power: Optional[int] = 6,
    min_module_size: int = 10,
    min_corr: float = 0.15,
    max_isoforms: int = 2000,
    key_added: str = "isoform_coexpression",
    copy: bool = False,
) -> Optional[LongData]:
    """Isoform co-expression network via WGCNA-style analysis.

    Parameters
    ----------
    ldata
        :class:`LongData` with a transcript-type modality. The modality
        must carry ``var['gene_id']`` so isoforms can be grouped by gene.
    modality
        Modality key. Default ``"transcript"``.
    layer
        Counts layer. ``None`` reads ``.X``.
    min_cells
        Isoform must be detected (count > 0) in at least this many cells.
    min_total_count
        Per-cell, per-gene minimum total count for computing within-gene
        proportions. Cells below this threshold receive NaN for all
        isoforms of that gene.
    min_shared_cells
        Minimum number of non-NaN cells a pair must share for its
        correlation to be kept.
    soft_power
        WGCNA soft-threshold power :math:`\\beta` (fixed, not chosen by a
        scale-free-topology fit). The edge weight is
        :math:`|r_{ij}|^\\beta`. ``None`` uses the raw :math:`|r_{ij}|`
        instead. Default 6.
    min_module_size
        Minimum number of isoforms per module. Smaller clusters are
        dissolved (their members appear in no module).
    min_corr
        Hard pre-filter on :math:`|r_{ij}|`, applied for **every**
        ``soft_power`` setting: pairs below it get no edge. This is what
        keeps the network sparse.
    max_isoforms
        Maximum number of isoforms to include (ranked by detection rate,
        ties broken by column order). The pairwise correlation matrix is
        :math:`O(n^2)`; this cap prevents accidental memory blow-up on
        large modalities.
    key_added
        ``uns`` key on the target modality where the result payload
        lands, and the ``varp`` key of the sparse adjacency.
    copy
        When ``True``, return a copy of ``ldata``. Otherwise mutate
        in-place and return ``None``.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None``.

    Notes
    -----
    Results land in ``ldata.mod[modality].uns[key_added]`` with tables

    ``edges``
        One row per retained pair: ``feature1``, ``feature2``, ``r_obs``,
        ``weight``, ``sign``, ``n_shared_cells``.
    ``modules``
        ``feature_id`` → ``module`` membership (dissolved isoforms absent).
    ``module_stats``
        Indexed by ``module``: ``n_isoforms``, ``isoforms``,
        ``mean_edge_weight``.
    ``module_eigengenes``
        Cells × modules first-PC scores, index named ``cell_id``.

    The symmetric adjacency is also written to
    ``ldata.mod[modality].varp[key_added]`` as a sparse matrix.

    Pairs of isoforms belonging to the **same gene** are excluded: their
    within-gene proportions are complements that sum to 1, so their
    correlation is forced by the parameterisation rather than being
    evidence of co-expression.

    Co-expression is a **correlational** statement. A module groups
    isoforms whose usage covaries across cells; it does not establish
    shared regulation, a common trans factor, or any causal link.

    Raises
    ------
    ValueError
        If the target modality is absent, lacks ``var['gene_id']``, or
        yields fewer than 4 isoforms after filtering.
    """
    if copy:
        ldata = ldata.copy()

    # --- validate inputs --------------------------------------------------
    if soft_power is not None and soft_power < 1:
        raise ValueError(
            f"tl.isoform_coexpression: soft_power must be >= 1; got {soft_power}."
        )
    if not (0.0 < min_corr <= 1.0):
        raise ValueError(
            f"tl.isoform_coexpression: min_corr must be in (0, 1]; got {min_corr}."
        )
    if min_module_size < 2:
        raise ValueError(
            f"tl.isoform_coexpression: min_module_size must be >= 2; "
            f"got {min_module_size}."
        )
    if max_isoforms < 4:
        raise ValueError(
            f"tl.isoform_coexpression: max_isoforms must be >= 4; "
            f"got {max_isoforms}."
        )

    # --- resolve data -----------------------------------------------------
    tx_ad = resolve_modality(ldata, modality)
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.isoform_coexpression: transcript modality lacks "
            "var['gene_id']. Populate it via the upstream reader."
        )

    counts = resolve_counts_matrix(
        tx_ad, layer, caller="tl.isoform_coexpression",
        require_nonnegative_int=False,  # EM-estimated fractional counts are common
    )
    gene_groups = resolve_gene_groups(tx_ad)

    # Canonical param record — reused for both the empty and full payloads
    # (never pass locals(): it would serialize the AnnData and count matrix
    # into uns).
    params = {
        "modality": modality,
        "layer": layer,
        "min_cells": min_cells,
        "min_total_count": min_total_count,
        "min_shared_cells": min_shared_cells,
        "soft_power": soft_power,
        "min_corr": min_corr,
        "min_module_size": min_module_size,
        "max_isoforms": max_isoforms,
    }

    # --- build isoform proportion matrix ----------------------------------
    prop_df = _build_isoform_proportion_matrix(
        counts, gene_groups, tx_ad.var_names, tx_ad.obs_names,
        min_cells=min_cells, min_total_count=min_total_count,
        max_isoforms=max_isoforms,
    )

    n_iso = prop_df.shape[1]
    if n_iso < 4:
        _write_empty(tx_ad, key_added, params=params, n_isoforms=n_iso)
        return ldata if copy else None

    # --- all-pairs Spearman -----------------------------------------------
    corr_df = pairwise_spearman_nan_aware(
        prop_df, list(prop_df.columns), min_shared=min_shared_cells,
    )

    if corr_df.empty:
        _write_empty(tx_ad, key_added, params=params, n_isoforms=n_iso)
        return ldata if copy else None

    # --- build isoform → gene lookup from var ----------------------------
    isoform_to_gene = dict(zip(
        tx_ad.var_names.astype(str),
        tx_ad.var["gene_id"].astype(str),
    ))

    # --- adjacency --------------------------------------------------------
    adj, edge_df = _build_adjacency_and_edges(
        corr_df, prop_df.columns,
        soft_power=soft_power, min_corr=min_corr,
        isoform_to_gene=isoform_to_gene,
    )

    if edge_df.empty:
        _write_empty(tx_ad, key_added, params=params, n_isoforms=n_iso)
        return ldata if copy else None

    # --- TOM --------------------------------------------------------------
    isoform_list = list(prop_df.columns)
    tom = _compute_tom(adj)

    # --- module detection -------------------------------------------------
    modules = _detect_modules_hierarchical(tom, isoform_list, min_module_size)

    # --- module eigengenes ------------------------------------------------
    me_df = _compute_module_eigengenes(prop_df, modules)
    me_df.index.name = "cell_id"

    # --- module stats -----------------------------------------------------
    module_stats_rows = []
    for mid in sorted(modules):
        members = modules[mid]
        within = edge_df.loc[
            edge_df["feature1"].isin(members) & edge_df["feature2"].isin(members),
            "weight",
        ]
        module_stats_rows.append({
            "module": int(mid),
            "n_isoforms": len(members),
            "isoforms": ",".join(members),
            "mean_edge_weight": float(within.mean()) if not within.empty else 0.0,
        })
    if module_stats_rows:
        module_stats = pd.DataFrame(module_stats_rows).set_index("module")
    else:
        module_stats = pd.DataFrame(
            columns=["n_isoforms", "isoforms", "mean_edge_weight"],
            index=pd.Index([], name="module"),
        )

    # --- module membership table ------------------------------------------
    modules_df = pd.DataFrame(
        [
            {"feature_id": tx_id, "module": int(mid)}
            for mid in sorted(modules)
            for tx_id in modules[mid]
        ],
        columns=["feature_id", "module"],
    )

    # --- write payload ----------------------------------------------------
    summary = {
        "n_isoforms": n_iso,
        "n_edges": len(edge_df),
        "n_modules": len(modules),
    }

    tables = {
        "edges": edge_df,
        "modules": modules_df,
        "module_stats": module_stats,
        "module_eigengenes": me_df,
    }

    write_uns_payload(
        tx_ad, key_added,
        params=params,
        tables=tables,
        source_modality=modality,
        feature_axis="transcript",
        summary=summary,
    )

    # --- write varp -------------------------------------------------------
    # Every isoform came out of tx_ad.var_names, so edge_table_to_varp can
    # only raise if that invariant broke — let it, rather than skipping the
    # varp write behind a subset check nobody would notice failing.
    edge_table_to_varp(
        tx_ad, edges=edge_df,
        key=key_added,
        feature_id_cols=("feature1", "feature2"),
        weight_col="weight",
        symmetric=True,
    )

    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _build_isoform_proportion_matrix(
    counts: np.ndarray,
    gene_groups: dict[str, np.ndarray],
    var_names,
    obs_names,
    *,
    min_cells: int,
    min_total_count: float,
    max_isoforms: int,
) -> pd.DataFrame:
    """Compute per-cell isoform proportions within each gene.

    Returns a (cells × isoforms) DataFrame indexed by ``obs_names`` where
    each value is ``count / total_for_gene``, NaN where the gene total is
    below ``min_total_count``. Isoforms are filtered to those detected in
    ≥ ``min_cells`` cells, then truncated to ``max_isoforms`` by
    detection rate.
    """
    n_cells = counts.shape[0]
    var_names = list(var_names)
    obs_index = pd.Index(obs_names)

    # Detection filter
    detected = (counts > 0).sum(axis=0)
    keep_mask = detected >= min_cells
    keep_indices = np.where(keep_mask)[0]
    n_pass = len(keep_indices)
    if n_pass > max_isoforms:
        # Stable sort so ties in detection rate break by column order
        # rather than by whatever quicksort happens to do.
        order = np.argsort(-detected[keep_indices], kind="stable")
        keep_indices = keep_indices[order[:max_isoforms]]
        n_pass = len(keep_indices)

    if n_pass == 0:
        return pd.DataFrame(index=obs_index)

    # Build gene-group lookup for kept isoforms
    tx_to_gene = {}
    for gene_id, col_indices in gene_groups.items():
        for ci in col_indices:
            tx_to_gene[int(ci)] = gene_id

    # Per-gene per-cell totals (only for genes with kept isoforms)
    kept_genes = sorted({
        tx_to_gene[int(ci)]
        for ci in keep_indices
        if int(ci) in tx_to_gene
    })
    gene_idx_map = {g: gene_groups[g] for g in kept_genes}
    gene_totals = {}
    for gene_id, col_indices in gene_idx_map.items():
        sub = counts[:, col_indices]
        gene_totals[gene_id] = sub.sum(axis=1)

    # Build proportion matrix
    kept_isoform_names = [var_names[i] for i in keep_indices]
    prop_arr = np.full((n_cells, n_pass), np.nan, dtype=np.float64)
    for j, ci in enumerate(keep_indices):
        ci_int = int(ci)
        gene_id = tx_to_gene.get(ci_int)
        if gene_id is None or gene_id not in gene_totals:
            continue
        total = gene_totals[gene_id]
        valid = total >= min_total_count
        prop_arr[valid, j] = counts[valid, ci_int] / np.maximum(total[valid], 1.0)

    return pd.DataFrame(prop_arr, columns=kept_isoform_names, index=obs_index)


def _build_adjacency_and_edges(
    corr_df: pd.DataFrame,
    isoform_cols,
    *,
    soft_power: Optional[int],
    min_corr: float,
    isoform_to_gene: dict[str, str],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build the dense adjacency matrix and the long-form edge table.

    Pairs are dropped when they share a gene (within-gene proportions are
    complements, so their correlation is forced by the parameterisation)
    or when :math:`|r| <` ``min_corr``.

    Returns ``(adj_matrix, edges_df)``. ``adj_matrix`` is a symmetric
    ``(n, n)`` array in ``isoform_cols`` order with a zero diagonal. The
    edges table carries ``feature1``, ``feature2``, ``r_obs``,
    ``weight``, ``sign``, ``n_shared_cells``.
    """
    isoform_index = pd.Index(isoform_cols)
    n = len(isoform_index)

    i = isoform_index.get_indexer(corr_df["feature1"])
    j = isoform_index.get_indexer(corr_df["feature2"])
    if (i < 0).any() or (j < 0).any():
        raise ValueError(
            "tl.isoform_coexpression: the correlation table references "
            "isoforms outside the proportion matrix — the two must be "
            "built from the same column set."
        )

    r = corr_df["r_obs"].to_numpy(dtype=np.float64)
    abs_r = np.abs(r)
    weight = abs_r ** soft_power if soft_power is not None else abs_r

    # NaN gene labels never compare equal, so an isoform with no gene_id
    # is treated as its own gene and its pairs survive.
    gene_of = isoform_index.map(isoform_to_gene).to_numpy()
    keep = (abs_r >= min_corr) & (weight > 0.0) & (gene_of[i] != gene_of[j])

    i, j, r, weight = i[keep], j[keep], r[keep], weight[keep]
    adj = np.zeros((n, n), dtype=np.float64)
    adj[i, j] = weight
    adj[j, i] = weight

    kept = corr_df.loc[keep]
    edges = pd.DataFrame({
        "feature1": kept["feature1"].astype(str).to_numpy(),
        "feature2": kept["feature2"].astype(str).to_numpy(),
        "r_obs": r,
        "weight": weight,
        "sign": np.sign(r),
        "n_shared_cells": kept["n_shared_cells"].to_numpy(dtype=np.int64),
    })
    return adj, edges


def _compute_tom(adj: np.ndarray) -> np.ndarray:
    """Topological overlap measure.

    :math:`TOM_{ij} = (a_{ij} + \\sum_k a_{ik} a_{kj}) / (\\min(k_i, k_j) + 1 - a_{ij})`

    where :math:`k_i = \\sum_u a_{iu}` is the connectivity (degree).

    Accumulated in place so only two ``n × n`` buffers are live at once.
    """
    n = adj.shape[0]
    if n < 2:
        return adj.copy()
    k = adj.sum(axis=1)

    # adj has a zero diagonal, so the u=i and u=j terms of Σ_u a_iu·a_uj
    # vanish automatically and the matmul is exactly the numerator sum.
    tom = adj @ adj
    tom += adj
    # min(k_i, k_j) + 1 − a_ij. Since a_ij ≤ min(k_i, k_j) (each degree
    # includes the a_ij edge), this stays ≥ 1 > 0 everywhere.
    denom = np.minimum.outer(k, k)
    denom += 1.0
    denom -= adj
    tom /= denom
    np.fill_diagonal(tom, 1.0)
    return tom


def _detect_modules_hierarchical(
    tom: np.ndarray,
    isoform_list: list[str],
    min_module_size: int,
) -> dict[int, list[str]]:
    """Detect modules via hierarchical clustering on ``1 - TOM``.

    This is a deliberately simplified take on WGCNA's module detection
    (which uses average linkage + a dynamic tree cut). scLR instead cuts
    the tree to a fixed ``≈ sqrt(n)`` clusters via
    ``fcluster(criterion="maxclust")``; with that fixed cut, Ward linkage
    yields better-separated modules than average linkage (which tends to
    chain everything into one cluster when the height is not adaptive).

    Clusters smaller than ``min_module_size`` are dissolved (dropped
    from the output).
    """
    n = len(isoform_list)
    if n < 2:
        return {}

    # Condense first, then invert: squareform reads the upper triangle
    # without ever materialising a second n × n dissimilarity matrix.
    condensed = squareform(tom, checks=False)
    np.subtract(1.0, condensed, out=condensed)
    Z = linkage(condensed, method="ward")

    # Fixed maxclust cut: ≈ sqrt(n) clusters.
    target_clusters = max(2, int(np.sqrt(n)))
    labels = fcluster(Z, t=target_clusters, criterion="maxclust")

    # Group by label
    modules: dict[int, list[str]] = {}
    for i, lab in enumerate(labels):
        modules.setdefault(int(lab), []).append(isoform_list[i])

    # Dissolve small modules
    final: dict[int, list[str]] = {}
    next_id = 0
    for lab, members in modules.items():
        if len(members) >= min_module_size:
            final[next_id] = sorted(members)
            next_id += 1

    return final


def _compute_module_eigengenes(
    prop_df: pd.DataFrame,
    modules: dict[int, list[str]],
) -> pd.DataFrame:
    """Module eigengene = first PC of the module's isoform proportion matrix.

    Returns a (cells × modules) DataFrame. Per module, NaN cells are
    mean-imputed (all-NaN isoforms fall back to 0) before the SVD.
    Modules with no variance left return a zero column. Scores are
    sign-flipped so their sum is non-negative, making the orientation
    reproducible.
    """
    if not modules:
        return pd.DataFrame(index=prop_df.index)

    eigengenes: dict[int, np.ndarray] = {}
    for mid, members in modules.items():
        sub = prop_df[members]
        # copy=True: to_numpy can hand back a view onto prop_df's block.
        arr = sub.fillna(sub.mean()).fillna(0.0).to_numpy(
            dtype=np.float64, copy=True,
        )
        arr -= arr.mean(axis=0)
        if np.allclose(arr, 0.0):
            eigengenes[mid] = np.zeros(len(prop_df))
            continue
        U, s, _ = np.linalg.svd(arr, full_matrices=False)
        pc1 = U[:, 0] * s[0]
        eigengenes[mid] = -pc1 if pc1.sum() < 0 else pc1

    return pd.DataFrame(eigengenes, index=prop_df.index)


def _write_empty(
    tx_ad,
    key_added: str,
    params: dict,
    n_isoforms: int,
) -> None:
    """Write an empty result payload when no network can be formed."""
    tables = {
        "edges": pd.DataFrame(columns=[
            "feature1", "feature2", "r_obs", "weight", "sign", "n_shared_cells",
        ]),
        "modules": pd.DataFrame(columns=["feature_id", "module"]),
        "module_stats": pd.DataFrame(
            columns=["n_isoforms", "isoforms", "mean_edge_weight"],
            index=pd.Index([], name="module"),
        ),
        "module_eigengenes": pd.DataFrame(index=pd.Index([], name="cell_id")),
    }
    summary = {
        "n_isoforms": n_isoforms,
        "n_edges": 0,
        "n_modules": 0,
    }
    write_uns_payload(
        tx_ad, key_added,
        params=params,
        tables=tables,
        source_modality=params.get("modality", "transcript"),
        feature_axis="transcript",
        summary=summary,
    )
