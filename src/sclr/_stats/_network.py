"""Pair scoring, network construction and module detection for the coordination tools."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from sclr._stats._association import label_order, pairwise_spearman_nan_aware
from sclr._stats._testing import bh_fdr, perm_z_p

__all__ = [
    "EDGE_CLASS_COLS",
    "SCORE_COLS",
    "build_network",
    "build_symmetric_pair_set",
    "classify_edges_between_conditions",
    "detect_leiden_modules",
    "score_pair_set",
    "select_candidate_features",
    "summarize_modules",
]

SCORE_COLS = [
    "feature1", "feature2", "r_obs", "n_shared_cells", "z_score", "p_value_perm",
    "p_adj", "n_null_more_extreme", "n_null_valid", "significant",
]
EDGE_CLASS_COLS = [
    "feature1", "feature2", "r_a", "z_a", "p_a", "sig_a",
    "r_b", "z_b", "p_b", "sig_b", "classification",
]
ACCEPTED_CLASSES = ("overdispersed_global", "overdispersed_contextual")


def select_candidate_features(
    classification: pd.DataFrame, *, var_names: pd.Index, max_features: int = 500,
) -> list[str]:
    """Over-dispersed features of a ``tl.splicing_variability`` classification, ranked by ``rho_max``.

    Keeps rows whose ``classification`` is in :data:`ACCEPTED_CLASSES`
    with at least one converged group and an id in ``var_names``.
    """
    gc = classification
    mask = gc["classification"].isin(ACCEPTED_CLASSES) & (gc["n_converged_groups"] >= 1)
    ranked = gc[mask].sort_values("rho_max", ascending=False).index.astype(str)
    known = set(var_names.astype(str))
    return [g for g in ranked if g in known][:max_features]


def build_symmetric_pair_set(
    feature_matrix: pd.DataFrame,
    cells_a: Sequence[str],
    cells_b: Sequence[str],
    *,
    min_shared: int = 30,
) -> set[tuple[str, str]]:
    """Column pairs ``(i < j)`` with at least ``min_shared`` non-NaN cells in both cell sets."""
    cols = np.asarray(feature_matrix.columns, dtype=object)

    def shared(cells):
        valid = feature_matrix.loc[feature_matrix.index.intersection(cells)].notna()
        valid = valid.to_numpy(dtype=np.int64)
        return valid.T @ valid

    ok = (shared(cells_a) >= min_shared) & (shared(cells_b) >= min_shared)
    i, j = np.nonzero(np.triu(ok, 1))
    return set(zip(cols[i], cols[j], strict=False))


def score_pair_set(
    feature_matrix: pd.DataFrame,
    *,
    null: Callable[..., np.ndarray],
    method: str = "spearman",
    z_threshold: float = 3.0,
    p_threshold: float = 0.01,
    min_shared: int = 30,
    pair_set: set[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Observed correlation, permutation null, z, p, BH-adjusted p and the ``significant`` call per pair.

    ``null(pair_keys=...)`` returns an ``(n_pairs, n_perms)`` draw matrix
    for the pairs it is given. A pair is significant when ``|z_score| >
    z_threshold`` and ``p_adj < p_threshold``; ``pair_set`` restricts the
    scored pairs. Columns: :data:`SCORE_COLS`.
    """
    corr = pairwise_spearman_nan_aware(
        feature_matrix, feature_matrix.columns, min_shared=min_shared, method=method,
    )
    if pair_set is not None:
        keep = [(a, b) in pair_set for a, b in zip(corr["feature1"], corr["feature2"], strict=False)]
        corr = corr.loc[keep].reset_index(drop=True)
    if corr.empty:
        return pd.DataFrame(columns=SCORE_COLS)
    pair_keys = list(zip(corr["feature1"], corr["feature2"], strict=False))
    z, p, k, n_valid = perm_z_p(corr["r_obs"].to_numpy(), null(pair_keys=pair_keys))
    p_adj = bh_fdr(p)
    out = corr.assign(
        z_score=z, p_value_perm=p, p_adj=p_adj, n_null_more_extreme=k, n_null_valid=n_valid,
        significant=(np.abs(z) > z_threshold) & (p_adj < p_threshold),
    )
    return out[SCORE_COLS]


def build_network(scored: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """``(edges, nodes)``: the significant rows with ``weight = |z_score|`` and ``sign = sign(r_obs)``."""
    edges = scored[scored["significant"].astype(bool)].copy()
    edges["sign"] = np.sign(edges["r_obs"].astype(float))
    edges["weight"] = np.abs(edges["z_score"].astype(float))
    return edges, sorted(set(edges["feature1"]) | set(edges["feature2"]))


def detect_leiden_modules(
    edges: pd.DataFrame, nodes: Sequence[str], *, resolution: float = 1.0, random_state: int = 0,
) -> dict[int, list[str]]:
    """Leiden partition of the edge-weighted network; needs the ``[coordination]`` extra."""
    try:
        import igraph as ig
        import leidenalg
    except ImportError as exc:
        msg = (
            "Leiden module detection needs the [coordination] extra: "
            f"pip install sclr[coordination] (missing: {exc.name})."
        )
        raise ImportError(msg) from exc
    if not nodes or edges.empty:
        return {}
    idx = pd.Index(nodes)
    graph = ig.Graph(
        n=len(nodes),
        edges=list(zip(idx.get_indexer(edges["feature1"]), idx.get_indexer(edges["feature2"]), strict=False)),
    )
    part = leidenalg.find_partition(
        graph, leidenalg.RBConfigurationVertexPartition,
        weights=edges["weight"].to_numpy(dtype=float).tolist(),
        resolution_parameter=resolution, seed=int(random_state),
    )
    modules: dict[int, list[str]] = {}
    for node, m in zip(nodes, part.membership, strict=False):
        modules.setdefault(int(m), []).append(node)
    return modules


def classify_edges_between_conditions(
    scored_a: pd.DataFrame, scored_b: pd.DataFrame,
) -> pd.DataFrame:
    """Classify every pair scored in both conditions.

    ``conserved`` (significant in both, same sign), ``rewired`` (both,
    opposite sign), ``lost`` (A only), ``gained`` (B only) or
    ``ns_in_both``. Columns: :data:`EDGE_CLASS_COLS`.
    """
    cols = ["feature1", "feature2", "r_obs", "z_score", "p_value_perm", "significant"]
    m = scored_a[cols].merge(scored_b[cols], on=["feature1", "feature2"], suffixes=("_a", "_b"))
    sig_a = m["significant_a"].to_numpy(dtype=bool)
    sig_b = m["significant_b"].to_numpy(dtype=bool)
    same = np.sign(m["r_obs_a"].astype(float)) == np.sign(m["r_obs_b"].astype(float))
    out = m.rename(columns={
        "r_obs_a": "r_a", "z_score_a": "z_a", "p_value_perm_a": "p_a", "significant_a": "sig_a",
        "r_obs_b": "r_b", "z_score_b": "z_b", "p_value_perm_b": "p_b", "significant_b": "sig_b",
    })
    out["classification"] = np.select(
        [sig_a & sig_b & same, sig_a & sig_b, sig_a, sig_b],
        ["conserved", "rewired", "lost", "gained"], default="ns_in_both",
    )
    return out[EDGE_CLASS_COLS]


def summarize_modules(
    modules: dict[int, list[str]],
    *,
    feature_matrix: pd.DataFrame,
    cluster_labels: pd.Series | None,
) -> pd.DataFrame:
    """Mean per-cell module activity by cluster: rows ``module_{id}``, columns ``cluster_{label}``."""
    if not modules:
        return pd.DataFrame(index=pd.Index([], name="module"))
    per_cell = pd.DataFrame({
        f"module_{m}": feature_matrix[modules[m]].mean(axis=1) for m in sorted(modules)
    })
    cl = (
        pd.Series("all", index=feature_matrix.index) if cluster_labels is None
        else cluster_labels.reindex(feature_matrix.index).astype(str)
    )
    activity = per_cell.groupby(cl.to_numpy()).mean().T[label_order(cl)]
    activity.columns = [f"cluster_{c}" for c in activity.columns]
    activity.index.name = "module"
    return activity
