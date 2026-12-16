"""Pair scoring, network construction and module detection for the coordination tools."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from sclr._resolvers import label_order
from sclr._stats._association import pairwise_spearman_nan_aware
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
    if max_features < 0:
        msg = f"max_features must be >= 0 (got {max_features})."
        raise ValueError(msg)
    gc = classification
    mask = gc["classification"].isin(ACCEPTED_CLASSES) & (gc["n_converged_groups"] >= 1)
    ranked = gc[mask].sort_values("rho_max", ascending=False, kind="stable").index.astype(str)
    known = set(var_names.astype(str))
    return [g for g in ranked if g in known][:max_features]


def build_symmetric_pair_set(
    feature_matrix: pd.DataFrame,
    cells_a: Sequence[str],
    cells_b: Sequence[str],
    *,
    min_shared: int = 30,
) -> set[tuple[str, str]]:
    """Column pairs ``(i < j)`` with at least ``min_shared`` finite cells in both cell sets."""
    cols = np.asarray(feature_matrix.columns, dtype=object)

    def shared(cells):
        sub = feature_matrix.loc[feature_matrix.index.intersection(cells)].to_numpy(dtype=np.float64)
        valid = np.isfinite(sub).astype(np.float64)
        return valid.T @ valid

    ok = (shared(cells_a) >= min_shared) & (shared(cells_b) >= min_shared)
    i, j = np.nonzero(np.triu(ok, 1))
    return set(zip(cols[i], cols[j], strict=True))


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
    scored pairs (orientation-invariant). Columns: :data:`SCORE_COLS`.
    """
    if pair_set is not None and not pair_set:
        return pd.DataFrame(columns=SCORE_COLS)
    corr = pairwise_spearman_nan_aware(
        feature_matrix, feature_matrix.columns, min_shared=min_shared, method=method,
    )
    if pair_set is not None:
        canon = {(a, b) if a <= b else (b, a) for a, b in pair_set}
        keep = [
            ((a, b) if a <= b else (b, a)) in canon
            for a, b in zip(corr["feature1"], corr["feature2"], strict=True)
        ]
        corr = corr.loc[keep].reset_index(drop=True)
    if corr.empty:
        return pd.DataFrame(columns=SCORE_COLS)
    pair_keys = list(zip(corr["feature1"], corr["feature2"], strict=True))
    z, p, k, n_valid = perm_z_p(corr["r_obs"].to_numpy(), null(pair_keys=pair_keys))
    p_adj = bh_fdr(p)
    out = corr.assign(
        z_score=z, p_value_perm=p, p_adj=p_adj, n_null_more_extreme=k, n_null_valid=n_valid,
        significant=(np.abs(z) > z_threshold) & (p_adj < p_threshold),
    )
    return out[SCORE_COLS]


def build_network(scored: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """``(edges, nodes)``: the significant rows with ``weight = |z_score|`` and ``sign = sign(r_obs)``."""
    sig = scored["significant"].astype("boolean").fillna(value=False).to_numpy(dtype=bool)
    edges = scored.loc[sig].copy()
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
            f"pip install sclr-python[coordination] (missing: {exc.name or 'igraph/leidenalg'})."
        )
        raise ImportError(msg) from exc
    if int(random_state) < 0:
        msg = f"random_state must be >= 0 (got {random_state})."
        raise ValueError(msg)
    if not nodes or edges.empty:
        return {}
    idx = pd.Index(nodes)
    if not idx.is_unique:
        msg = "nodes must be unique."
        raise ValueError(msg)
    u = idx.get_indexer(edges["feature1"])
    v = idx.get_indexer(edges["feature2"])
    if ((u < 0) | (v < 0)).any():
        msg = "edges reference node(s) absent from nodes."
        raise ValueError(msg)
    if (u == v).any():
        msg = "self-loop edges are not allowed in Leiden module detection."
        raise ValueError(msg)
    n = len(nodes)
    pair_keys = np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v).astype(np.int64)
    if np.unique(pair_keys).size != pair_keys.size:
        msg = "duplicate undirected edges are not allowed in Leiden module detection."
        raise ValueError(msg)
    weights = edges["weight"].to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights < 0.0):
        msg = "edge weights must be finite and non-negative."
        raise ValueError(msg)

    graph = ig.Graph(n=n, edges=list(zip(u.tolist(), v.tolist(), strict=True)))
    part = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights.tolist(),
        resolution_parameter=resolution,
        n_iterations=-1,
        seed=int(random_state),
    )
    modules: dict[int, list[str]] = {}
    for node, m in zip(nodes, part.membership, strict=True):
        modules.setdefault(int(m), []).append(node)
    return modules


def _canonical_pairs(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Copy ``df[cols]`` with undirected pairs oriented as ``feature1 <= feature2``."""
    sub = df[cols].copy()
    f1 = sub["feature1"].astype(str).to_numpy()
    f2 = sub["feature2"].astype(str).to_numpy()
    swap = f1 > f2
    if swap.any():
        sub["feature1"] = np.where(swap, f2, f1)
        sub["feature2"] = np.where(swap, f1, f2)
    return sub


def classify_edges_between_conditions(
    scored_a: pd.DataFrame, scored_b: pd.DataFrame,
) -> pd.DataFrame:
    """Classify every pair scored in both conditions (orientation-invariant).

    ``conserved`` (significant in both, same sign), ``rewired`` (both,
    opposite sign), ``lost`` (A only), ``gained`` (B only) or
    ``ns_in_both``. Columns: :data:`EDGE_CLASS_COLS`.
    """
    cols = ["feature1", "feature2", "r_obs", "z_score", "p_value_perm", "significant"]
    a = _canonical_pairs(scored_a, cols)
    b = _canonical_pairs(scored_b, cols)
    m = a.merge(b, on=["feature1", "feature2"], suffixes=("_a", "_b"))
    sig_a = m["significant_a"].astype("boolean").fillna(value=False).to_numpy(dtype=bool)
    sig_b = m["significant_b"].astype("boolean").fillna(value=False).to_numpy(dtype=bool)
    same = np.sign(m["r_obs_a"].astype(float)) == np.sign(m["r_obs_b"].astype(float))
    out = m.rename(columns={
        "r_obs_a": "r_a", "z_score_a": "z_a", "p_value_perm_a": "p_a", "significant_a": "sig_a",
        "r_obs_b": "r_b", "z_score_b": "z_b", "p_value_perm_b": "p_b", "significant_b": "sig_b",
    })
    out["sig_a"] = sig_a
    out["sig_b"] = sig_b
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
    cl_raw = pd.Series("all", index=feature_matrix.index) if cluster_labels is None else cluster_labels.reindex(feature_matrix.index)
    valid = cl_raw.notna().to_numpy()
    if not valid.any():
        return pd.DataFrame(index=pd.Index([f"module_{m}" for m in sorted(modules)], name="module"))
    cl_str = cl_raw[valid].astype(str)
    activity = per_cell.loc[valid].groupby(cl_str.to_numpy()).mean().T[label_order(cl_str)]
    activity.columns = [f"cluster_{c}" for c in activity.columns]
    activity.index.name = "module"
    return activity
