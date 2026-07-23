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

The default pipeline uses **hierarchical clustering** (pure scipy, zero
extra dependencies). When the ``[coordination]`` extras are installed,
``detect_modules="leiden"`` uses igraph+leidenalg community detection
for comparison.

Storage: results land in ``ldata.mod[modality].uns[key_added]``.
When the feature axis is a subset of ``mod.var_names``, the adjacency
is also written to ``mod.varp[key_added]``.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage

from lrdata import LongData

from sclr._resolvers import (
    edge_table_to_varp,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    write_uns_payload,
)
from sclr._stats._correlation import pairwise_spearman_nan_aware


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
        WGCNA soft-threshold power :math:`\\beta`. The adjacency is
        :math:`a_{ij} = |r_{ij}|^\\beta`. Set to ``None`` for hard
        thresholding (uses ``min_corr`` directly). Default 6.
    min_module_size
        Minimum number of isoforms per module. Smaller clusters are
        dissolved (labelled ``-1``).
    min_corr
        When ``soft_power=None``, the hard correlation threshold.
    max_isoforms
        Maximum number of isoforms to include (ranked by detection rate).
        The pairwise correlation matrix is :math:`O(n^2)`; this cap
        prevents accidental memory blow-up on large modalities.
    key_added
        ``uns`` key on the target modality where the result payload
        lands.
    copy
        When ``True``, return a copy of ``ldata``. Otherwise mutate
        in-place and return ``None``.

    Returns
    -------
    LongData or None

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

    # --- build isoform proportion matrix ----------------------------------
    prop_df = _build_isoform_proportion_matrix(
        counts, gene_groups, tx_ad.var_names,
        min_cells=min_cells, min_total_count=min_total_count,
        max_isoforms=max_isoforms,
    )

    n_iso = prop_df.shape[1]
    if n_iso < 4:
        _write_empty(tx_ad, key_added, params=locals(), n_isoforms=n_iso)
        return ldata if copy else None

    # --- all-pairs Spearman -----------------------------------------------
    corr_df = pairwise_spearman_nan_aware(
        prop_df, list(prop_df.columns), min_shared=min_shared_cells,
    )

    if corr_df.empty:
        _write_empty(tx_ad, key_added, params=locals(), n_isoforms=n_iso)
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
        _write_empty(tx_ad, key_added, params=locals(), n_isoforms=n_iso)
        return ldata if copy else None

    # --- TOM --------------------------------------------------------------
    isoform_list = list(prop_df.columns)
    idx_map = {tx_id: i for i, tx_id in enumerate(isoform_list)}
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
        module_stats_rows.append({
            "module": int(mid),
            "n_isoforms": len(members),
            "isoforms": ",".join(members),
            "mean_degree": float(
                np.mean([
                    float(edge_df.loc[
                        (edge_df["feature1"].isin(members))
                        & (edge_df["feature2"].isin(members)),
                        "weight",
                    ].mean()) if not edge_df.loc[
                        (edge_df["feature1"].isin(members))
                        & (edge_df["feature2"].isin(members)),
                    ].empty else 0.0
                ])
            ),
        })
    if module_stats_rows:
        module_stats = pd.DataFrame(module_stats_rows).set_index("module")
    else:
        module_stats = pd.DataFrame(
            columns=["n_isoforms", "isoforms", "mean_degree"],
            index=pd.Index([], name="module"),
        )

    # --- module membership table ------------------------------------------
    member_rows = []
    for mid in sorted(modules):
        for tx_id in modules[mid]:
            member_rows.append({"feature_id": tx_id, "module": int(mid)})
    modules_df = pd.DataFrame(member_rows)
    if modules_df.empty:
        modules_df = pd.DataFrame(columns=["feature_id", "module"])

    # --- write payload ----------------------------------------------------
    summary = {
        "n_isoforms": n_iso,
        "n_edges": len(edge_df),
        "n_modules": len(modules),
    }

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

    # --- write varp (subset of var_names) ---------------------------------
    if not edge_df.empty and set(isoform_list).issubset(set(tx_ad.var_names)):
        try:
            edge_table_to_varp(
                tx_ad, edges=edge_df,
                key=key_added,
                feature_id_cols=("feature1", "feature2"),
                weight_col="weight",
                symmetric=True,
            )
        except ValueError:
            # Some edges reference isoforms outside var_names — skip varp.
            pass

    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _build_isoform_proportion_matrix(
    counts: np.ndarray,
    gene_groups: dict[str, np.ndarray],
    var_names,
    *,
    min_cells: int,
    min_total_count: float,
    max_isoforms: int,
) -> pd.DataFrame:
    """Compute per-cell isoform proportions within each gene.

    Returns a (cells × isoforms) DataFrame where each value is
    ``count / total_for_gene``, NaN where the gene total is below
    ``min_total_count``. Isoforms are filtered to those detected in
    ≥ ``min_cells`` cells, then truncated to ``max_isoforms`` by
    detection rate.
    """
    n_cells = counts.shape[0]
    var_names = list(var_names)

    # Detection filter
    detected = (counts > 0).sum(axis=0)
    keep_mask = detected >= min_cells
    keep_indices = np.where(keep_mask)[0]
    n_pass = len(keep_indices)
    if n_pass > max_isoforms:
        # Keep top by detection rate
        order = np.argsort(-detected[keep_indices])
        keep_indices = keep_indices[order[:max_isoforms]]
        n_pass = len(keep_indices)

    if n_pass == 0:
        return pd.DataFrame(index=range(n_cells))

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

    return pd.DataFrame(prop_arr, columns=kept_isoform_names)


def _build_adjacency_and_edges(
    corr_df: pd.DataFrame,
    isoform_cols,
    *,
    soft_power: Optional[int],
    min_corr: float,
    isoform_to_gene: Optional[dict[str, str]] = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build adjacency matrix and long-form edge table.

    Returns ``(adj_matrix, edges_df)``. ``adj_matrix`` is square,
    indexed by ``isoform_cols`` order (only isoforms that appear
    in ``corr_df``).  The edges table carries columns ``feature1``,
    ``feature2``, ``r_obs``, ``weight``, ``sign``, ``n_shared_cells``.
    """
    isoform_list = list(isoform_cols)
    idx_map = {tx_id: i for i, tx_id in enumerate(isoform_list)}
    n = len(isoform_list)
    adj = np.zeros((n, n), dtype=np.float64)

    edge_rows = []
    for _, row in corr_df.iterrows():
        f1 = str(row["feature1"])
        f2 = str(row["feature2"])
        r = float(row["r_obs"])
        ns = int(row["n_shared_cells"])

        # Exclude same-gene pairs — within-gene isoform proportions are
        # complements (sum to 1), so their correlation is a tautology,
        # not a biological co-expression signal.
        if isoform_to_gene is not None:
            g1 = isoform_to_gene.get(f1)
            g2 = isoform_to_gene.get(f2)
            if g1 is not None and g2 is not None and g1 == g2:
                continue

        # Pre-filter by raw correlation magnitude.
        if abs(r) < min_corr:
            continue

        if soft_power is not None:
            w = abs(r) ** soft_power
        else:
            w = abs(r)

        if w <= 0.0:
            continue

        i = idx_map.get(f1)
        j = idx_map.get(f2)
        if i is None or j is None:
            continue
        adj[i, j] = w
        adj[j, i] = w
        edge_rows.append({
            "feature1": f1,
            "feature2": f2,
            "r_obs": r,
            "weight": float(w),
            "sign": float(np.sign(r)),
            "n_shared_cells": ns,
        })

    edges = pd.DataFrame(edge_rows)
    if edges.empty:
        edges = pd.DataFrame(columns=[
            "feature1", "feature2", "r_obs", "weight", "sign", "n_shared_cells",
        ])
    return adj, edges


def _compute_tom(adj: np.ndarray) -> np.ndarray:
    """Topological overlap measure.

    :math:`TOM_{ij} = (a_{ij} + \\sum_k a_{ik} a_{kj}) / (\\min(k_i, k_j) + 1 - a_{ij})`

    where :math:`k_i = \\sum_u a_{iu}` is the connectivity (degree).
    """
    n = adj.shape[0]
    k = adj.sum(axis=1)
    if n < 2:
        return adj.copy()

    # L = \\sum_k a_{ik} a_{kj} for all (i, j)
    L = adj @ adj  # (n, n) — matrix multiply gives pairwise overlap

    tom = np.zeros_like(adj)
    for i in range(n):
        ki = k[i]
        if ki == 0.0:
            continue
        for j in range(i + 1, n):
            kj = k[j]
            if kj == 0.0:
                continue
            num = adj[i, j] + L[i, j]
            denom = min(ki, kj) + 1.0 - adj[i, j]
            if denom > 0:
                val = num / denom
                tom[i, j] = val
                tom[j, i] = val
    # Diagonal = 1
    np.fill_diagonal(tom, 1.0)
    return tom


def _detect_modules_hierarchical(
    tom: np.ndarray,
    isoform_list: list[str],
    min_module_size: int,
) -> dict[int, list[str]]:
    """Detect modules via Ward hierarchical clustering.

    Uses ``scipy.cluster.hierarchy.linkage`` with Ward's method on the
    distance ``1 - TOM``, then cuts the tree via ``fcluster`` with a
    dynamic height chosen to produce moderate-sized modules.

    Clusters smaller than ``min_module_size`` are assigned to the
    background (``-1``, discarded from the output).
    """
    n = len(isoform_list)
    if n < 2:
        return {}

    # Distance: 1 - TOM (TOM ∈ [0, 1], so distance ∈ [0, 1])
    dist = 1.0 - tom
    # Ward's method on condensed distance matrix
    condensed = dist[np.triu_indices(n, k=1)]
    Z = linkage(condensed, method="ward")

    # Cut height: aim for modules of roughly sqrt(n) on average.
    # fcluster with criterion='maxclust' gives approximately that many
    # clusters.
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

    Returns a (cells × modules) DataFrame. For each module, NaN rows
    are mean-imputed before PCA, then the first PC scores are stored.
    Modules with zero variance return a zero column.
    """
    if not modules:
        return pd.DataFrame(index=prop_df.index)

    eigengenes: dict[int, np.ndarray] = {}
    for mid, members in modules.items():
        available = [m for m in members if m in prop_df.columns]
        if len(available) < 2:
            # Single-isoform module: use the proportion directly
            if available:
                col = prop_df[available[0]].fillna(0.0).to_numpy()
                eigengenes[mid] = col
            else:
                eigengenes[mid] = np.zeros(len(prop_df))
            continue

        sub = prop_df[available].copy()
        # Mean-impute NaN
        sub_filled = sub.fillna(sub.mean())
        # If still NaN (all-NA column), replace with 0
        sub_filled = sub_filled.fillna(0.0)
        arr = sub_filled.to_numpy(dtype=np.float64)

        # SVD for first PC
        arr_centered = arr - arr.mean(axis=0)
        if np.allclose(arr_centered, 0.0):
            eigengenes[mid] = np.zeros(len(prop_df))
            continue
        U, s, Vt = np.linalg.svd(arr_centered, full_matrices=False)
        # First PC scores
        pc1 = U[:, 0] * s[0]
        # Sign convention: majority positive
        if np.sum(pc1) < 0:
            pc1 = -pc1
        eigengenes[mid] = pc1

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
            columns=["n_isoforms", "isoforms", "mean_degree"],
            index=pd.Index([], name="module"),
        ),
        "module_eigengenes": pd.DataFrame(index=pd.Index([], name="cell_id")),
    }
    summary = {
        "n_isoforms": n_isoforms,
        "n_edges": 0,
        "n_modules": 0,
    }
    param_dict = {k: v for k, v in params.items()
                  if k != "ldata" and not k.startswith("_")}
    write_uns_payload(
        tx_ad, key_added,
        params=param_dict,
        tables=tables,
        source_modality=param_dict.get("modality", "transcript"),
        feature_axis="transcript",
        summary=summary,
    )
