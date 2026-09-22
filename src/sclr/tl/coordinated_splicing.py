"""Coordinated splicing networks.

:func:`coordinated_splicing` scores per-gene isoform-usage coordination
across cells and is scLR's own method:

  1. Candidate genes ranked by ``rho_max`` from a previous
     :func:`tl.splicing_variability` call (or a user-supplied list).
  2. Per-cell dominant-tx fraction matrix computed transiently
     (default) or read from ``gene.layers[layer]`` (opt-in cache).
  3. Pairwise Spearman r_obs across candidates (NaN-aware intersection
     with ``min_shared_cells`` floor).
  4. Cluster-aware Multinomial permutation null over ``n_perms`` draws —
     per-cell isoform counts are redrawn from per-cluster p-vectors,
     which is the right null because the underlying data *is*
     multinomial.
  5. Significance = ``|Z| > z_threshold`` AND BH-adjusted permutation
     p ``< p_threshold``, with BH run across every scored pair. The
     Clopper-Pearson 97.5% one-sided upper bound on the permutation p is
     reported next to it (``p_value_perm_upper``) as a Monte-Carlo error
     margin; it does not gate the call.
  6. Optional Leiden community detection via the ``[coordination]``
     extras — call-time import that raises when they are missing, so a
     result can never read as "no modules in the data" because a
     dependency was absent.

:func:`coordinated_features` runs steps 3, 5 and 6 on a per-cell
feature matrix that is already a bounded ratio — event ψ or a junction
CLR / proportion layer — against a per-cluster cell-shuffle null, since
the Multinomial null needs the count matrix behind a dominant fraction.

Storage: the result lives on the **feature-axis** modality (``gene`` for
:func:`coordinated_splicing`, the feature modality itself for
:func:`coordinated_features`). When the feature axis aligns to
``mod.var_names``, the significant-pair adjacency is also written as a
sparse ``mod.varp`` matrix.
"""

from __future__ import annotations

import warnings
from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from sclr._resolvers import (
    dense_subframe,
    edge_table_to_varp,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._network import (
    _EMPTY_SCORE_COLS,
    build_network,
    detect_leiden_modules,
    score_pair_set,
    select_candidate_features,
    summarize_modules,
)
from sclr._stats._usage import dominant_fraction_matrix, dominant_tx_per_gene
from lrdata import LongData


__all__ = ["coordinated_splicing", "coordinated_features"]

VARP_KEY = "coordinated_splicing_connectivities"
_EMPTY_EDGE_COLS = ["feature1", "feature2", "r_obs", "z_score", "weight", "sign"]


def coordinated_splicing(
    ldata: LongData,
    *,
    representation: Literal["dominant_fraction", "proportion"] = "dominant_fraction",
    groupby: Optional[str] = None,
    candidates: Optional[Sequence[str]] = None,
    candidate_key: str = "splicing_variability",
    max_candidate_features: int = 500,
    min_shared_cells: int = 30,
    min_total_count: int = 3,
    n_perms: int = 1000,
    z_threshold: float = 3.0,
    p_threshold: float = 0.01,
    random_state: Union[int, np.random.Generator] = 0,
    counts_layer: Optional[str] = None,
    cached_dominant_layer: Optional[str] = None,
    build_network_table: bool = True,
    detect_modules: bool = True,
    leiden_resolution: float = 1.0,
    n_jobs: int = 1,
    key_added: str = "coordinated_splicing",
    copy: bool = False,
) -> Optional[LongData]:
    """Detect coordinated isoform usage across genes.

    Parameters
    ----------
    ldata
        Target container with a ``transcript`` modality and
        ``tx.var['gene_id']``.
    representation
        Per-cell, per-gene feature value: ``"dominant_fraction"``
        (default) is the dominant transcript's share of the gene's
        counts, NaN below ``min_total_count``; ``"proportion"`` reads the
        dominant transcript's column of ``tx.layers['proportion']``.
    groupby
        Optional per-cell cluster column resolved via
        :func:`sclr._resolvers.resolve_obs_groups`. When provided, the
        permutation null is cluster-aware (per-cluster p-vectors instead
        of one global p_hat).
    candidates
        Genes to score. ``None`` (default) ranks the
        :func:`tl.splicing_variability` classification at
        ``gene.uns[candidate_key]`` by ``rho_max`` and raises if that key
        is absent; a sequence of gene ids is used as given (unknown ids
        dropped). Both are capped at ``max_candidate_features``.
    candidate_key
        ``uns`` key of the classification table read when
        ``candidates`` is ``None``.
    min_total_count
        Per-(cell, gene) count floor; cells below it contribute NaN
        instead of a ratio estimated from one or two reads.
    max_candidate_features, min_shared_cells, n_perms
        Scoring is :math:`O(n_{\\text{pairs}} \\times n_{\\text{perms}})`,
        so ``max_candidate_features`` is the main cost dial. A pair needs
        ``min_shared_cells`` non-NaN cells to be scored at all.
    z_threshold, p_threshold
        A pair is ``significant`` when ``|z_score| > z_threshold`` **and**
        ``p_adj < p_threshold``, where ``p_adj`` is BH-FDR over the
        point-estimate permutation p of every scored pair. The
        ``p_value_perm_upper`` column (Clopper-Pearson 97.5% one-sided
        bound) is reported as a Monte-Carlo error margin and does not
        gate the call; with ``n_perms=1000`` it bottoms out near 0.0037.
    random_state
        Seed (int) or pre-built :class:`numpy.random.Generator`. A
        Generator is consumed directly by the permutation null; the
        Leiden seed then falls back to 0 and ``params['random_state']``
        records ``None``.
    n_jobs
        Worker processes for the permutation null; ``1`` (default)
        runs in-process. The result is identical for any ``n_jobs``.
    counts_layer
        Source for transcript counts.
    cached_dominant_layer
        Optional cached cells × genes dominant-fraction layer name on the
        gene modality, skipping the transient recomputation. Must match
        ``pp.isoform_state(layer_added=...)``; ``representation``
        must be ``"dominant_fraction"``.
    build_network_table
        Whether to write the sparse adjacency to
        ``mod.varp['coordinated_splicing_connectivities']``. The
        long-form ``edges`` table is written either way.
    detect_modules
        Run Leiden community detection whenever the significance network
        has at least one edge. :mod:`igraph` and :mod:`leidenalg` are
        imported at that point and a missing one raises
        :class:`ImportError` naming the ``[coordination]`` extra — an
        absent dependency is never reported as "no modules found".
    leiden_resolution
        Forwarded to :func:`leidenalg.find_partition`.
    key_added, copy
        Standard scLR semantics.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None``.

    Notes
    -----
    The payload lands on the **gene** modality at ``uns[key_added]``,
    with tables

    ``candidate_features``
        Indexed by ``feature_id``, column ``candidate_rank``.
    ``scores``
        Every scored pair: ``feature1``, ``feature2``, ``r_obs``,
        ``n_shared_cells``, ``z_score``, ``p_value_perm``,
        ``p_value_perm_upper``, ``p_adj``, ``n_null_more_extreme``,
        ``n_null_valid``, ``significant``.
    ``edges``
        The ``significant`` subset of ``scores`` plus ``weight``
        (``|z_score|``) and ``sign`` (``sign(r_obs)``).
    ``modules``
        ``module`` → ``feature_id`` membership.
    ``module_stats``
        Indexed by ``module``: ``n_features``, ``mean_activity``,
        ``std_across_clusters``.
    ``module_activity``
        Rows ``module_{id}``, columns ``cluster_{label}``.

    When every node is in ``gene.var_names`` the adjacency also goes to
    ``gene.varp['coordinated_splicing_connectivities']``.

    Coordination here is **correlation between feature pairs across
    cells**. It does not imply a shared regulator, a direct interaction,
    or any causal relation; co-varying dominant-isoform usage is equally
    consistent with a shared upstream cell state.
    """
    if copy:
        ldata = ldata.copy()
    if cached_dominant_layer is not None and representation != "dominant_fraction":
        raise ValueError(
            "coordinated_splicing: cached_dominant_layer= is a dominant_fraction "
            f"cache; it cannot back representation={representation!r}."
        )

    tx_ad = resolve_modality(ldata, "transcript")
    gene_ad = resolve_modality(ldata, "gene")
    gene_groups = resolve_gene_groups(tx_ad)
    rng, seed_int, recorded_seed = _resolve_rng(random_state)

    params = {
        "representation": representation, "groupby": groupby,
        "candidates": "splicing_variability" if candidates is None else "<custom_list>",
        "candidate_key": candidate_key,
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells,
        "min_total_count": min_total_count,
        "n_perms": n_perms, "n_jobs": n_jobs, "z_threshold": z_threshold,
        "p_threshold": p_threshold, "random_state": recorded_seed,
        "counts_layer": counts_layer,
        "cached_dominant_layer": cached_dominant_layer,
        "build_network_table": build_network_table,
        "detect_modules": detect_modules,
        "leiden_resolution": leiden_resolution,
    }

    cand = _candidate_genes(
        gene_ad, candidates, candidate_key=candidate_key,
        max_candidate_features=max_candidate_features, caller="coordinated_splicing",
    )
    if len(cand) < 3:
        warnings.warn(
            f"coordinated_splicing: only {len(cand)} candidate(s) — need ≥3 "
            "to score any pair. Returning empty result.",
            UserWarning,
            stacklevel=2,
        )
        _write_empty(
            gene_ad, key_added, params=params,
            source_modality="transcript", feature_axis="gene",
            n_candidates=len(cand),
        )
        return ldata if copy else None

    counts_X = resolve_counts_matrix(
        tx_ad, counts_layer, caller="coordinated_splicing",
        require_nonnegative_int=True,
    )
    feature_matrix, dominant_pos = _dominant_fraction_features(
        tx_ad, counts_layer=counts_layer, representation=representation,
        candidates=cand, gene_groups=gene_groups,
        min_total_count=min_total_count,
        cached_layer=cached_dominant_layer, gene_ad=gene_ad,
    )
    cluster_labels = (
        None if groupby is None
        else resolve_obs_groups(ldata, groupby, modality="transcript")
    )
    scored = score_pair_set(
        counts_X=counts_X,
        gene_groups=gene_groups,
        dominant_pos=dominant_pos,
        feature_matrix=feature_matrix,
        candidates=list(feature_matrix.columns),
        cluster_labels=cluster_labels,
        n_perms=n_perms,
        rng=rng,
        z_threshold=z_threshold,
        p_threshold=p_threshold,
        pair_set=None,
        min_shared=min_shared_cells,
        verbose=False,
        null_kind="multinomial",
        n_jobs=n_jobs,
    )
    _write_coordination(
        gene_ad, scored, feature_matrix=feature_matrix,
        cluster_labels=cluster_labels, n_candidates=len(cand),
        detect_modules=detect_modules, leiden_resolution=leiden_resolution,
        seed_int=seed_int, build_network_table=build_network_table,
        key_added=key_added, params=params,
        source_modality="transcript", feature_axis="gene",
    )
    return ldata if copy else None


def coordinated_features(
    ldata: LongData,
    *,
    on: Literal["event", "junction"],
    layer: Optional[str] = None,
    method: Literal["spearman", "pearson"] = "spearman",
    groupby: Optional[str] = None,
    candidates: Optional[Sequence[str]] = None,
    max_candidate_features: int = 500,
    min_shared_cells: int = 30,
    n_perms: int = 1000,
    z_threshold: float = 3.0,
    p_threshold: float = 0.01,
    random_state: Union[int, np.random.Generator] = 0,
    build_network_table: bool = True,
    detect_modules: bool = True,
    leiden_resolution: float = 1.0,
    n_jobs: int = 1,
    key_added: str = "coordinated_splicing",
    copy: bool = False,
) -> Optional[LongData]:
    """Detect coordinated feature pairs on a per-cell ratio matrix.

    The event / junction counterpart of :func:`coordinated_splicing`:
    the feature values are already bounded ratios (event ψ, junction
    CLR or proportion), so pairs are scored against a per-cluster
    cell-shuffle null instead of the Multinomial one.

    Parameters
    ----------
    ldata
        Container with ``mod[on]``.
    on
        Feature modality: ``"event"`` or ``"junction"``.
    layer
        Which matrix of ``mod[on]`` holds the per-cell values: ``None``
        reads ``.X`` (the ψ matrix of an ``event`` modality); a layer
        name reads ``layers[layer]``. Junction features must name a
        ratio layer (``"clr"`` / ``"proportion"``) — junction ``.X`` is
        counts.
    method
        Per-pair correlation, ``"spearman"`` (default, conservative) or
        ``"pearson"``.
    groupby
        Optional per-cell cluster column; the cell shuffle is then done
        within clusters.
    candidates
        Features to score. ``None`` (default) takes every feature of
        ``mod[on]``; a sequence of feature ids is used as given (unknown
        ids dropped). Both are capped at ``max_candidate_features``.
    max_candidate_features, min_shared_cells, n_perms, z_threshold,
    p_threshold, random_state, build_network_table, detect_modules,
    leiden_resolution, n_jobs, key_added, copy
        As in :func:`coordinated_splicing`.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None``.

    Notes
    -----
    The payload lands on ``mod[on].uns[key_added]`` with the tables
    described in :func:`coordinated_splicing`; when every node is in
    ``mod[on].var_names`` the adjacency also goes to
    ``mod[on].varp['coordinated_splicing_connectivities']``.
    """
    if copy:
        ldata = ldata.copy()
    if on not in ("event", "junction"):
        raise ValueError(
            f"coordinated_features: on={on!r}; expected 'event' or 'junction'."
        )
    if on == "junction" and layer is None:
        raise ValueError(
            "coordinated_features: junction features need layer= naming a "
            "ratio layer ('clr' or 'proportion'); junction .X holds counts."
        )
    feature_ad = resolve_modality(ldata, on)
    if layer is None:
        matrix = feature_ad.X
    else:
        if layer not in feature_ad.layers:
            raise ValueError(
                f"coordinated_features: mod[{on!r}] has no layer {layer!r} "
                f"(have: {sorted(feature_ad.layers)})."
            )
        matrix = feature_ad.layers[layer]
    rng, seed_int, recorded_seed = _resolve_rng(random_state)

    params = {
        "on": on, "layer": layer, "method": method, "groupby": groupby,
        "candidates": "all" if candidates is None else "<custom_list>",
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells,
        "n_perms": n_perms, "n_jobs": n_jobs, "z_threshold": z_threshold,
        "p_threshold": p_threshold, "random_state": recorded_seed,
        "build_network_table": build_network_table,
        "detect_modules": detect_modules,
        "leiden_resolution": leiden_resolution,
    }

    feature_axis_index = pd.Index(feature_ad.var_names.astype(str))
    if candidates is None:
        cand = list(feature_axis_index)[:max_candidate_features]
    else:
        valid = set(feature_axis_index)
        cand = [str(f) for f in candidates if str(f) in valid][:max_candidate_features]
    if len(cand) < 3:
        warnings.warn(
            f"coordinated_features: only {len(cand)} candidate(s) — need ≥3 "
            "to score any pair. Returning empty result.",
            UserWarning,
            stacklevel=2,
        )
        _write_empty(
            feature_ad, key_added, params=params,
            source_modality=on, feature_axis=on, n_candidates=len(cand),
        )
        return ldata if copy else None

    feature_matrix = dense_subframe(feature_ad, matrix, cand)
    cluster_labels = (
        None if groupby is None else resolve_obs_groups(ldata, groupby, modality=on)
    )
    scored = score_pair_set(
        counts_X=None,
        gene_groups={},
        dominant_pos={},
        feature_matrix=feature_matrix,
        candidates=list(feature_matrix.columns),
        cluster_labels=cluster_labels,
        n_perms=n_perms,
        rng=rng,
        z_threshold=z_threshold,
        p_threshold=p_threshold,
        pair_set=None,
        min_shared=min_shared_cells,
        verbose=False,
        null_kind="cell_shuffle",
        corr_method=method,
        n_jobs=n_jobs,
    )
    _write_coordination(
        feature_ad, scored, feature_matrix=feature_matrix,
        cluster_labels=cluster_labels, n_candidates=len(cand),
        detect_modules=detect_modules, leiden_resolution=leiden_resolution,
        seed_int=seed_int, build_network_table=build_network_table,
        key_added=key_added, params=params,
        source_modality=on, feature_axis=on,
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_rng(random_state):
    """``(rng, leiden_seed, recorded_seed)`` from an int or a Generator."""
    if isinstance(random_state, np.random.Generator):
        return random_state, 0, None
    seed = int(random_state)
    return np.random.default_rng(seed), seed, seed


def _candidate_genes(
    gene_ad, candidates: Optional[Sequence[str]], *,
    candidate_key: str, max_candidate_features: int, caller: str,
) -> list[str]:
    """Candidate gene list: the ``splicing_variability`` ranking when
    ``candidates`` is ``None``, else the given ids restricted to the
    gene axis. Capped at ``max_candidate_features``."""
    feature_axis_index = pd.Index(gene_ad.var_names.astype(str))
    if candidates is None:
        if candidate_key not in gene_ad.uns:
            raise ValueError(
                f"{caller}: candidates=None reads gene.uns[{candidate_key!r}] "
                "but it is absent. Run sclr.tl.splicing_variability first or "
                "pass candidates=."
            )
        cl = gene_ad.uns[candidate_key]["tables"]["feature_classification"]
        return select_candidate_features(
            cl, feature_axis=feature_axis_index,
            max_features=max_candidate_features,
        )
    valid = set(feature_axis_index)
    return [str(g) for g in candidates if str(g) in valid][:max_candidate_features]


def _dominant_fraction_features(
    tx_ad, *, counts_layer: Optional[str], representation: str,
    candidates: Sequence[str], gene_groups: dict[str, np.ndarray],
    min_total_count: int,
    cached_layer: Optional[str], gene_ad,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build the (cells × candidate genes) feature matrix.

    Returns ``(feature_matrix, dominant_pos)`` where ``dominant_pos``
    maps each candidate gene_id to the integer position (within its
    ``gene_groups[gene_id]`` list) of the dominant transcript — fed to
    the permutation null so its multinomial draws use the same dominant
    index as the observed correlation.
    """
    dom_tx = dominant_tx_per_gene(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
    )
    if representation == "dominant_fraction":
        if cached_layer is None:
            df = dominant_fraction_matrix(
                tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
                dominant_tx=dom_tx, min_total_count=min_total_count,
                genes=[g for g in candidates if g in dom_tx.index],
            )
        else:
            if cached_layer not in gene_ad.layers:
                raise ValueError(
                    f"coordinated_splicing: cached layer {cached_layer!r} "
                    "not found in gene.layers."
                )
            df = dense_subframe(gene_ad, gene_ad.layers[cached_layer], candidates)
    elif representation == "proportion":
        from sclr._stats._usage import _get_layer
        prop = _get_layer(tx_ad, "proportion")
        cand = [g for g in candidates if g in dom_tx.index]
        dom_cols = [
            gene_groups[g][int(dom_tx.loc[g, "dominant_tx_pos"])] for g in cand
        ]
        df = pd.DataFrame(
            np.asarray(prop[:, dom_cols], dtype=np.float64),
            index=tx_ad.obs_names.to_numpy(), columns=cand,
        )
    else:
        raise ValueError(
            f"coordinated_splicing: representation={representation!r}; "
            "expected 'dominant_fraction' or 'proportion'."
        )
    dominant_pos = {
        g: int(dom_tx.loc[g, "dominant_tx_pos"])
        for g in df.columns if g in dom_tx.index
    }
    return df, dominant_pos


def _write_coordination(
    feature_ad, scored: pd.DataFrame, *,
    feature_matrix: pd.DataFrame, cluster_labels, n_candidates: int,
    detect_modules: bool, leiden_resolution: float, seed_int: int,
    build_network_table: bool, key_added: str, params: dict,
    source_modality: str, feature_axis: str,
) -> None:
    """Network, modules, tables and payload from a scored pair set."""
    network = build_network(scored)

    modules: dict[int, list[str]] = {}
    if detect_modules and network["nodes"]:
        # A missing [coordination] extra raises out of here on purpose:
        # silently returning zero modules would read as "the data has no
        # co-splicing modules".
        modules, _ = detect_leiden_modules(
            network, resolution=leiden_resolution, random_state=seed_int,
        )

    module_stats, module_activity = summarize_modules(
        modules, feature_matrix=feature_matrix, cluster_labels=cluster_labels,
    )

    candidate_df = pd.DataFrame(
        {"feature_id": list(feature_matrix.columns)}
    ).set_index("feature_id")
    candidate_df["candidate_rank"] = np.arange(1, len(candidate_df) + 1)

    edges_df = network["edges"]
    if edges_df.empty:
        edges_df = pd.DataFrame(columns=_EMPTY_EDGE_COLS)

    modules_df = pd.DataFrame(
        [
            {"module": mid, "feature_id": g}
            for mid, members in modules.items()
            for g in members
        ],
        columns=["module", "feature_id"],
    )

    if module_stats.empty:
        module_stats = pd.DataFrame(
            columns=["n_features", "mean_activity", "std_across_clusters"],
            index=pd.Index([], name="module"),
        )
    if module_activity.empty:
        module_activity = pd.DataFrame(index=pd.Index([], name="module"))
    else:
        module_activity = module_activity.copy()
        module_activity.index.name = "module"
    tables = {
        "candidate_features": candidate_df,
        "scores": scored,
        "edges": edges_df,
        "modules": modules_df,
        "module_stats": module_stats,
        "module_activity": module_activity,
    }

    summary = {
        "n_candidates": int(n_candidates),
        "n_scored_pairs": int(len(scored)),
        "n_significant_pairs": int(scored["significant"].sum()) if len(scored) else 0,
        "n_modules": int(len(modules)),
        "n_nodes_in_network": int(len(network["nodes"])),
        "cluster_aware_null": bool(cluster_labels is not None),
    }

    write_uns_payload(
        feature_ad,
        key_added,
        params=params,
        tables=tables,
        source_modality=source_modality,
        feature_axis=feature_axis,
        summary=summary,
    )

    if build_network_table and not edges_df.empty:
        nodes = set(network["nodes"])
        var_set = set(feature_ad.var_names.astype(str))
        if nodes.issubset(var_set):
            edge_table_to_varp(
                feature_ad, edges=edges_df, key=VARP_KEY,
                feature_id_cols=("feature1", "feature2"),
                weight_col="weight",
            )


def _write_empty(
    feature_ad, key_added, *, params, source_modality, feature_axis,
    n_candidates,
):
    """Write a payload-shaped empty result so downstream tools can detect
    'I ran but found nothing'."""
    write_uns_payload(
        feature_ad, key_added, params=params,
        tables={
            "candidate_features": pd.DataFrame(
                columns=["candidate_rank"], index=pd.Index([], name="feature_id"),
            ),
            "scores": pd.DataFrame(columns=_EMPTY_SCORE_COLS),
            "edges": pd.DataFrame(columns=_EMPTY_EDGE_COLS),
            "modules": pd.DataFrame(columns=["module", "feature_id"]),
            "module_stats": pd.DataFrame(
                columns=["n_features", "mean_activity", "std_across_clusters"],
                index=pd.Index([], name="module"),
            ),
            "module_activity": pd.DataFrame(index=pd.Index([], name="module")),
        },
        source_modality=source_modality,
        feature_axis=feature_axis,
        summary={
            "n_candidates": int(n_candidates),
            "n_scored_pairs": 0,
            "n_significant_pairs": 0,
            "n_modules": 0,
            "n_nodes_in_network": 0,
            "empty_reason": "fewer_than_3_candidates",
        },
    )
