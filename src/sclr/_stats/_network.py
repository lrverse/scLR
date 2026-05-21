"""Network construction primitives for coordination / differential
coordination tools.

The pipeline they implement, factored into pure composable pieces:

1. :func:`select_candidate_features` — pick features (genes / events
   / junctions) likely to show coordination, ranked by an over-
   dispersion score (e.g. ``rho_max`` from
   :func:`sclr.tl.splicing_variability`).
2. :func:`build_symmetric_pair_set` — for differential coordination,
   build the set of pairs that have enough non-NaN cells in BOTH
   conditions. Avoids spurious gained/lost classification.
3. :func:`score_pair_set` — observed correlation + permutation null +
   Z-score + Clopper-Pearson-upper-bounded p + significance flag for
   each pair.
4. :func:`build_network` — turn the scored pair table into edges /
   adjacency / nodes.
5. :func:`detect_leiden_modules` — community detection (igraph +
   leidenalg, call-time import; raises ImportError if extras missing).
6. :func:`classify_edges_between_conditions` — given two scored pair
   tables on the same pair set, emit per-edge class ∈
   {conserved, gained, lost, rewired, ns_in_both}.
7. :func:`summarize_modules` — per-module size + activity heatmap.
8. :func:`jaccard_overlap_modules` — module Jaccard for two partitions.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._stats._correlation import pairwise_spearman_nan_aware
from sclr._stats._permutation import (
    cell_shuffle_perm_null_cluster_aware,
    multinomial_perm_null_cluster_aware,
    perm_p_with_clopper_pearson_upper,
)


__all__ = [
    "select_candidate_features",
    "build_symmetric_pair_set",
    "score_pair_set",
    "build_network",
    "detect_leiden_modules",
    "classify_edges_between_conditions",
    "summarize_modules",
    "jaccard_overlap_modules",
]


# The canonical 4-class variability labels (addon §1.3). Coordination
# candidate selection by default accepts the two "overdispersed" labels.
DEFAULT_ACCEPTED_CLASSES = ("overdispersed_global", "overdispersed_contextual")


def select_candidate_features(
    variability_classification: pd.DataFrame,
    *,
    feature_axis: pd.Index,
    max_features: int = 500,
    min_converged_groups: int = 1,
    accepted_classes: Sequence[str] = DEFAULT_ACCEPTED_CLASSES,
    rank_by: str = "rho_max",
) -> list[str]:
    """Pick candidate features ranked by an over-dispersion score.

    Features must (i) belong to one of the ``accepted_classes`` (default:
    the canonical "overdispersed" labels), (ii) have at least
    ``min_converged_groups`` converged tests (so the rank statistic is
    reliable), and (iii) exist in ``feature_axis``. The top
    ``max_features`` (by ``rank_by`` descending) are returned.
    """
    gc = variability_classification
    if "classification" not in gc.columns:
        return []
    mask = gc["classification"].isin(list(accepted_classes))
    if "n_converged_groups" in gc.columns:
        mask = mask & (gc["n_converged_groups"] >= min_converged_groups)
    cands = gc[mask].sort_values(rank_by, ascending=False)
    feature_set = set(feature_axis.astype(str))
    return [str(g) for g in cands.index[:max_features] if str(g) in feature_set]


def build_symmetric_pair_set(
    feature_matrix: pd.DataFrame,
    candidates: Sequence[str],
    cells_a: Sequence[str],
    cells_b: Sequence[str],
    *,
    min_shared: int = 30,
) -> pd.DataFrame:
    """Pairs qualifying (≥ ``min_shared`` non-NaN cells) in BOTH subsets."""
    cells_a = list(feature_matrix.index.intersection(cells_a))
    cells_b = list(feature_matrix.index.intersection(cells_b))
    if not cells_a or not cells_b:
        return pd.DataFrame(
            columns=["feature1", "feature2", "n_shared_a", "n_shared_b"]
        )
    sub_a = feature_matrix.loc[cells_a, list(candidates)].to_numpy()
    sub_b = feature_matrix.loc[cells_b, list(candidates)].to_numpy()
    valid_a = ~np.isnan(sub_a)
    valid_b = ~np.isnan(sub_b)
    n = len(candidates)
    rows = []
    for i in range(n):
        a_i = valid_a[:, i]
        b_i = valid_b[:, i]
        for j in range(i + 1, n):
            n_a = int((a_i & valid_a[:, j]).sum())
            n_b = int((b_i & valid_b[:, j]).sum())
            if n_a >= min_shared and n_b >= min_shared:
                rows.append({
                    "feature1": candidates[i],
                    "feature2": candidates[j],
                    "n_shared_a": n_a,
                    "n_shared_b": n_b,
                })
    return pd.DataFrame(
        rows, columns=["feature1", "feature2", "n_shared_a", "n_shared_b"]
    )


_EMPTY_SCORE_COLS = [
    "feature1", "feature2", "r_obs", "n_shared_cells",
    "z_score", "p_value_perm", "p_value_perm_upper",
    "n_null_more_extreme", "n_null_valid", "significant",
]


def score_pair_set(
    *,
    counts_X,
    gene_groups: dict[str, np.ndarray],
    dominant_pos: dict[str, int],
    feature_matrix: pd.DataFrame,
    candidates: Sequence[str],
    cluster_labels: Optional[pd.Series],
    n_perms: int,
    rng: np.random.Generator,
    z_threshold: float = 3.0,
    p_threshold: float = 0.01,
    pair_set: Optional[pd.DataFrame] = None,
    min_shared: int = 30,
    verbose: bool = False,
    null_kind: str = "multinomial",
    corr_method: str = "spearman",
) -> pd.DataFrame:
    """Score each candidate pair: r_obs + permutation null + Z + CP-upper p.

    Parameters
    ----------
    counts_X
        Cells × isoforms count matrix backing the dominant-fraction
        feature matrix (used to regenerate per-permutation null draws).
    gene_groups
        gene_id → column indices into ``counts_X``.
    dominant_pos
        gene_id → integer position (within its ``gene_groups[gene_id]``
        list) of the dominant transcript.
    feature_matrix
        Cells × candidate-features dominant-fraction matrix (NaN-tolerant).
    candidates
        Feature ids to score. Pairs are unordered (i<j) drawn from this list.
    cluster_labels
        Per-cell cluster label, indexed by ``feature_matrix.index``.
        ``None`` ⇒ a single "global" cluster.
    n_perms, rng, z_threshold, p_threshold, min_shared
        See the public API ``tl.coordinated_splicing``.
    pair_set
        Optional restricted pair set (long-form DataFrame with
        ``feature1, feature2`` columns) — passed by
        :func:`sclr.tl.differential_coordination` to enforce a symmetric
        pair set across conditions.
    verbose
        Forward to the cluster-aware-null fallback diagnostics.

    Returns
    -------
    pandas.DataFrame
        Long-form score table; columns described in :data:`_EMPTY_SCORE_COLS`.
    """
    if not candidates:
        return pd.DataFrame(columns=_EMPTY_SCORE_COLS)

    corr_all = pairwise_spearman_nan_aware(
        feature_matrix[list(candidates)], list(candidates),
        min_shared=min_shared,
    )
    if corr_all.empty:
        return pd.DataFrame(columns=_EMPTY_SCORE_COLS)

    if pair_set is not None and len(pair_set) > 0:
        keys = set(zip(pair_set["feature1"], pair_set["feature2"]))
        keep = [
            (a, b) in keys for a, b in zip(corr_all["feature1"], corr_all["feature2"])
        ]
        corr = corr_all.loc[keep].reset_index(drop=True)
    else:
        corr = corr_all.reset_index(drop=True)

    if corr.empty:
        return pd.DataFrame(columns=_EMPTY_SCORE_COLS)

    pair_keys = list(zip(corr["feature1"], corr["feature2"]))
    if null_kind == "multinomial":
        null = multinomial_perm_null_cluster_aware(
            counts_X,
            gene_groups=gene_groups,
            dominant_idx=dominant_pos,
            candidates=list(candidates),
            pair_keys=pair_keys,
            cluster_labels=cluster_labels,
            n_perms=n_perms,
            rng=rng,
            verbose=verbose,
        )
    elif null_kind == "cell_shuffle":
        null = cell_shuffle_perm_null_cluster_aware(
            feature_matrix[list(candidates)],
            pair_keys=pair_keys,
            cluster_labels=cluster_labels,
            n_perms=n_perms,
            rng=rng,
            min_shared=min_shared,
            corr_method=corr_method,
        )
    else:
        raise ValueError(
            f"score_pair_set: unknown null_kind={null_kind!r}; "
            "expected 'multinomial' or 'cell_shuffle'."
        )

    n = len(corr)
    z = np.full(n, np.nan)
    p_point = np.full(n, np.nan)
    p_upper = np.full(n, np.nan)
    k_arr = np.zeros(n, dtype=np.int64)
    nv_arr = np.zeros(n, dtype=np.int64)
    for i in range(n):
        z_i, pp_i, pu_i, k_i, nv_i = perm_p_with_clopper_pearson_upper(
            float(corr.iloc[i]["r_obs"]), null[i]
        )
        z[i], p_point[i], p_upper[i] = z_i, pp_i, pu_i
        k_arr[i], nv_arr[i] = k_i, nv_i

    out = corr.copy()
    out["z_score"] = z
    out["p_value_perm"] = p_point
    out["p_value_perm_upper"] = p_upper
    out["n_null_more_extreme"] = k_arr
    out["n_null_valid"] = nv_arr
    sig = (
        ~np.isnan(z) & (np.abs(z) > z_threshold)
        & ~np.isnan(p_upper) & (p_upper < p_threshold)
    )
    out["significant"] = sig
    return out[_EMPTY_SCORE_COLS]


def build_network(scored_pairs: pd.DataFrame) -> dict:
    """Significant rows → edges + adjacency + nodes.

    The returned dict has:

    - ``edges``: DataFrame of significant rows with extra ``weight`` =
      ``|z_score|`` and ``sign`` = ``sign(r_obs)`` columns.
    - ``adjacency``: dict[feature, list[(neighbor, weight, sign)]].
    - ``nodes``: sorted feature ids in the edge set.
    """
    if scored_pairs.empty or "significant" not in scored_pairs.columns:
        return {"edges": pd.DataFrame(), "adjacency": {}, "nodes": []}
    sig = scored_pairs[scored_pairs["significant"]].copy()
    if sig.empty:
        return {"edges": sig, "adjacency": {}, "nodes": []}
    sig["sign"] = np.sign(sig["r_obs"])
    sig["weight"] = np.abs(sig["z_score"])
    adj: dict[str, list] = {}
    for _, r in sig.iterrows():
        adj.setdefault(r["feature1"], []).append(
            (r["feature2"], float(r["weight"]), int(r["sign"]))
        )
        adj.setdefault(r["feature2"], []).append(
            (r["feature1"], float(r["weight"]), int(r["sign"]))
        )
    nodes = sorted(adj.keys())
    return {"edges": sig, "adjacency": adj, "nodes": nodes}


def detect_leiden_modules(
    network: dict, *, resolution: float = 1.0, random_state: int = 0,
) -> tuple[dict[int, list[str]], dict[str, int]]:
    """Leiden community detection on a coordination network.

    Requires ``igraph`` and ``leidenalg`` (install via
    ``pip install sclr[coordination]``). Raises :class:`ImportError`
    if either is missing — no silent fallback to an inferior algorithm.
    """
    try:
        import igraph as ig
        import leidenalg
    except ImportError as exc:
        raise ImportError(
            "Leiden module detection requires the [coordination] extras. "
            "Install: `pip install sclr[coordination]` "
            f"(missing: {exc.name})."
        ) from exc

    nodes = list(network.get("nodes", []))
    if not nodes:
        return {}, {}
    edges = network.get("edges", pd.DataFrame())
    if edges.empty:
        return {}, {g: -1 for g in nodes}
    node_idx = {g: i for i, g in enumerate(nodes)}
    graph = ig.Graph(n=len(nodes), directed=False)
    el = []
    wt = []
    for _, r in edges.iterrows():
        i = node_idx.get(r["feature1"])
        j = node_idx.get(r["feature2"])
        if i is None or j is None:
            continue
        el.append((i, j))
        wt.append(float(r["weight"]))
    graph.add_edges(el)
    part = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=wt,
        resolution_parameter=resolution,
        seed=int(random_state),
    )
    modules: dict[int, list[str]] = {}
    g2m: dict[str, int] = {}
    for i, m in enumerate(part.membership):
        g = nodes[i]
        g2m[g] = int(m)
        modules.setdefault(int(m), []).append(g)
    return modules, g2m


def classify_edges_between_conditions(
    scored_a: pd.DataFrame,
    scored_b: pd.DataFrame,
    *,
    group_a_name: str,
    group_b_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify each pair tested in BOTH conditions.

    Classes: ``conserved`` (sig both, same sign), ``rewired`` (sig both,
    opposite sign), ``lost`` (sig A only), ``gained`` (sig B only),
    ``ns_in_both`` (neither). Pairs scored in only one condition are
    NOT classified — they go into the ``untestable_pairs`` table so
    they cannot be mistaken for gained/lost.
    """
    cols = [
        "feature1", "feature2", "r_obs", "z_score",
        "p_value_perm", "p_value_perm_upper", "significant",
    ]

    def _index(df):
        if df.empty:
            return {}
        return {
            (f1, f2): row
            for f1, f2, row in zip(df["feature1"], df["feature2"], df.to_dict("records"))
        }

    look_a = _index(scored_a[cols] if not scored_a.empty else scored_a)
    look_b = _index(scored_b[cols] if not scored_b.empty else scored_b)
    keys_a = set(look_a)
    keys_b = set(look_b)
    common = sorted(keys_a & keys_b)
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    rows = []
    for pair in common:
        a = look_a[pair]
        b = look_b[pair]
        sig_a, sig_b = bool(a["significant"]), bool(b["significant"])
        if sig_a and sig_b:
            cls = "conserved" if np.sign(a["r_obs"]) == np.sign(b["r_obs"]) else "rewired"
        elif sig_a:
            cls = "lost"
        elif sig_b:
            cls = "gained"
        else:
            cls = "ns_in_both"
        rows.append({
            "feature1": pair[0], "feature2": pair[1],
            "r_a": a["r_obs"], "z_a": a["z_score"],
            "p_a": a["p_value_perm"], "p_a_upper": a["p_value_perm_upper"],
            "sig_a": sig_a,
            "r_b": b["r_obs"], "z_b": b["z_score"],
            "p_b": b["p_value_perm"], "p_b_upper": b["p_value_perm_upper"],
            "sig_b": sig_b,
            "classification": cls,
        })
    edge_class = pd.DataFrame(rows, columns=[
        "feature1", "feature2", "r_a", "z_a", "p_a", "p_a_upper", "sig_a",
        "r_b", "z_b", "p_b", "p_b_upper", "sig_b", "classification",
    ])

    untest_rows = []
    for pair in only_a:
        r = look_a[pair]
        untest_rows.append({
            "feature1": pair[0], "feature2": pair[1],
            "scored_in": group_a_name,
            "r_obs": r["r_obs"], "z_score": r["z_score"],
        })
    for pair in only_b:
        r = look_b[pair]
        untest_rows.append({
            "feature1": pair[0], "feature2": pair[1],
            "scored_in": group_b_name,
            "r_obs": r["r_obs"], "z_score": r["z_score"],
        })
    untestable = pd.DataFrame(
        untest_rows,
        columns=["feature1", "feature2", "scored_in", "r_obs", "z_score"],
    )
    return edge_class, untestable


def summarize_modules(
    modules: dict[int, list[str]],
    *,
    feature_matrix: pd.DataFrame,
    cluster_labels: Optional[pd.Series],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Module size / activity statistics.

    Returns
    -------
    (module_stats, module_cluster_activity)
        ``module_stats``: index=module id, cols=[``n_features``,
        ``mean_activity``, ``std_across_clusters``].
        ``module_cluster_activity``: rows=``module_{id}``,
        cols=``cluster_{label}``, values=per-module mean dominant-tx
        fraction within each cluster (NaN-tolerant).
    """
    if not modules:
        return pd.DataFrame(), pd.DataFrame()
    if cluster_labels is None:
        clusters: list = ["all"]
        cell_to_cluster = pd.Series(
            "all", index=feature_matrix.index, name="cluster"
        )
    else:
        cell_to_cluster = cluster_labels.reindex(feature_matrix.index).astype(str)
        clusters = sorted(
            cell_to_cluster.dropna().unique(),
            key=lambda x: int(x) if str(x).isdigit() else x,
        )

    act_rows = []
    ms_rows = []
    mod_keys = sorted(modules.keys())
    for mid in mod_keys:
        feats = [f for f in modules[mid] if f in feature_matrix.columns]
        if not feats:
            continue
        mf = feature_matrix[feats].mean(axis=1)
        ca = {}
        for c in clusters:
            mask = (cell_to_cluster == str(c)).to_numpy()
            v = mf.values[mask]
            v = v[~np.isnan(v)]
            ca[c] = float(np.mean(v)) if len(v) else float("nan")
        act_rows.append(ca)
        vals = feature_matrix[feats].values
        valid_vals = vals[~np.isnan(vals)]
        ms_rows.append({
            "module": mid,
            "n_features": len(modules[mid]),
            "mean_activity": float(np.mean(valid_vals)) if len(valid_vals) else float("nan"),
            "std_across_clusters": float(np.nanstd(list(ca.values()))),
        })
    ms = pd.DataFrame(ms_rows).set_index("module") if ms_rows else pd.DataFrame()
    if act_rows:
        mca = pd.DataFrame(
            act_rows,
            index=[f"module_{r['module']}" for r in ms_rows],
        )
        mca.columns = [f"cluster_{c}" for c in clusters]
    else:
        mca = pd.DataFrame()
    return ms, mca


def jaccard_overlap_modules(
    mods_a: dict[int, list[str]],
    mods_b: dict[int, list[str]],
    *,
    label_a: str = "A",
    label_b: str = "B",
) -> pd.DataFrame:
    """Jaccard similarity matrix between two module partitions."""
    if not mods_a or not mods_b:
        return pd.DataFrame()
    keys_a = sorted(mods_a.keys())
    keys_b = sorted(mods_b.keys())
    M = np.zeros((len(keys_a), len(keys_b)), dtype=np.float64)
    for i, ka in enumerate(keys_a):
        sa = set(mods_a[ka])
        for j, kb in enumerate(keys_b):
            sb = set(mods_b[kb])
            u = sa | sb
            M[i, j] = len(sa & sb) / len(u) if u else 0.0
    return pd.DataFrame(
        M,
        index=[f"{label_a}_M{k}" for k in keys_a],
        columns=[f"{label_b}_M{k}" for k in keys_b],
    )
