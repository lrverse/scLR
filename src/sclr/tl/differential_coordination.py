"""Compare splicing coordination networks between two conditions.

Scores the same set of candidate gene pairs independently in ``group_a``
and ``group_b`` against condition-specific Multinomial permutation nulls,
then classifies every pair as ``conserved``, ``rewired``, ``gained`` or
``lost``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import (
    edge_table_to_varp,
    resolve_gene_groups,
    resolve_group_labels,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._network import (
    SCORE_COLS,
    build_symmetric_pair_set,
    classify_edges_between_conditions,
    score_pair_set,
)
from sclr._stats._testing import multinomial_perm_null_cluster_aware
from sclr.pp._mudata_utils import safe_copy
from sclr.tl.coordinated_splicing import (
    _candidate_genes,
    _leiden_modules,
    _leiden_seed,
    _prepare_dominant_counts,
    _rng,
    _validate_common_params,
)

__all__ = ["differential_coordination"]

VARP_KEY = "differential_coordination_connectivities"

#: varp weight per edge class: sign separates rewiring from preservation,
#: magnitude 2 marks an edge significant on one side only.
_CLASS_WEIGHT = {"conserved": 1.0, "rewired": -1.0, "gained": 2.0, "lost": -2.0}


def differential_coordination(  # noqa: PLR0913
    ldata: LongData,
    condition: str,
    group_a: str,
    group_b: str,
    *,
    sub_groupby: str | None = None,
    candidates: Sequence[str] | None = None,
    max_candidate_features: int = 200,
    min_shared_cells: int = 30,
    min_total_count: float = 3.0,
    n_perms: int = 1000,
    z_threshold: float = 3.0,
    p_threshold: float = 0.01,
    random_state: int | np.random.Generator = 0,
    counts_layer: str | None = None,
    detect_modules: bool = True,
    leiden_resolution: float = 1.0,
    n_jobs: int = 1,
    key_added: str = "differential_coordination",
    copy: bool = False,
) -> LongData | None:
    """Compare gene-level splicing coordination between ``group_a`` and ``group_b``.

    Parameters
    ----------
    ldata
        Container with ``mod['transcript']`` (bearing ``var['gene_id']``)
        and ``mod['gene']``.
    condition
        Column of ``obs`` naming the two conditions.
    group_a, group_b
        Values in ``condition`` to compare (must be distinct).
    sub_groupby
        Optional sub-cluster column within each condition; when given, the
        per-condition Multinomial null is stratified by sub-cluster.
    candidates
        Gene IDs to score, capped at ``max_candidate_features``. ``None``
        reads the overdispersed genes from :func:`sclr.tl.splicing_variability`.
    min_shared_cells
        Cells where both genes meet ``min_total_count`` needed in each
        condition for a pair to enter the shared pair set.
    min_total_count
        Minimum reads a cell needs in a gene to enter its dominant fraction.
    n_perms
        Draws of each condition's Multinomial permutation null.
    z_threshold, p_threshold
        Per-condition edge-calling thresholds (``|z| >= z_threshold`` and
        ``p < p_threshold``).
    random_state
        Seed or ``numpy.random.Generator``.
    counts_layer
        Raw transcript count layer; ``None`` reads ``.X``.
    detect_modules, leiden_resolution
        Run Leiden clustering on each condition's positive-weight edges.
    n_jobs
        Parallel workers (joblib processes) across permutation chunks.
    key_added
        Key under ``mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the modified copy. Writes ``mod['gene'].uns[key_added]``
    with tables ``scored_pair_a``, ``scored_pair_b``, ``edge_class`` and
    ``modules``, and the classified adjacency to
    ``mod['gene'].varp['differential_coordination_connectivities']``.
    """
    _validate_common_params(
        max_candidate_features=max_candidate_features,
        min_shared_cells=min_shared_cells,
        n_perms=n_perms,
        z_threshold=z_threshold,
        p_threshold=p_threshold,
        n_jobs=n_jobs,
    )
    if not np.isfinite(min_total_count) or min_total_count < 0.0:
        msg = f"min_total_count must be finite and >= 0; got {min_total_count!r}"
        raise ValueError(msg)
    ga, gb = str(group_a), str(group_b)
    if ga == gb:
        msg = f"group_a and group_b must be distinct; both are {ga!r}."
        raise ValueError(msg)

    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_group_labels(ldata, condition, modality="transcript")
    rows_a = np.flatnonzero(labels == ga)
    rows_b = np.flatnonzero(labels == gb)
    if rows_a.size == 0 or rows_b.size == 0:
        msg = (
            f"condition={condition!r} has {rows_a.size} cell(s) in group_a={group_a!r} "
            f"and {rows_b.size} in group_b={group_b!r}."
        )
        raise ValueError(msg)

    sub_clusters = (
        None if sub_groupby is None else resolve_obs_groups(ldata, sub_groupby, modality="transcript")
    )
    cand = _candidate_genes(gene_ad, candidates, max_candidate_features)
    if len(cand) < 2:
        msg = f"need at least 2 candidate genes; got {len(cand)}."
        raise ValueError(msg)

    X_cand, sub_groups, dom, feature_matrix = _prepare_dominant_counts(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        candidates=cand, min_total_count=min_total_count,
    )
    dominant_pos = {g: int(dom.at[g, "dominant_tx_pos"]) for g in feature_matrix.columns}
    rng, seed = _rng(random_state)
    null_seed = seed if seed is not None else int(rng.integers(0, 2**31 - 1))
    leiden_seed = _leiden_seed(rng, seed)

    params = {
        "condition": condition, "group_a": ga, "group_b": gb,
        "sub_groupby": sub_groupby,
        "candidates": "splicing_variability" if candidates is None else "<custom_list>",
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells, "min_total_count": min_total_count,
        "n_perms": n_perms, "z_threshold": z_threshold, "p_threshold": p_threshold,
        "random_state": seed, "counts_layer": counts_layer,
        "detect_modules": detect_modules, "leiden_resolution": leiden_resolution,
        "n_jobs": n_jobs,
    }
    fa = feature_matrix.iloc[rows_a]
    fb = feature_matrix.iloc[rows_b]
    pair_set = build_symmetric_pair_set(
        feature_matrix, fa.index, fb.index, min_shared=min_shared_cells,
    )
    if not pair_set:
        warnings.warn(
            "no candidate pair has min_shared_cells cells in both conditions; "
            "the result is empty.", UserWarning, stacklevel=2,
        )
        scored_a = pd.DataFrame(columns=SCORE_COLS)
        scored_b = pd.DataFrame(columns=SCORE_COLS)
    else:
        def score(rows_idx, sub_fm):
            clusters = None if sub_clusters is None else sub_clusters.iloc[rows_idx]
            null = partial(
                multinomial_perm_null_cluster_aware, X_cand[rows_idx, :].tocsc(),
                gene_groups=sub_groups, dominant_idx=dominant_pos,
                candidates=list(feature_matrix.columns), cluster_labels=clusters,
                n_perms=n_perms, rng=np.random.default_rng(null_seed),
                min_shared=min_shared_cells, min_count=min_total_count, n_jobs=n_jobs,
            )
            return score_pair_set(
                sub_fm, null=null, z_threshold=z_threshold,
                p_threshold=p_threshold, min_shared=min_shared_cells, pair_set=pair_set,
            )

        scored_a, scored_b = score(rows_a, fa), score(rows_b, fb)

    edge_class = classify_edges_between_conditions(scored_a, scored_b)
    modules = {
        g: _leiden_modules(s, detect=detect_modules, resolution=leiden_resolution, seed=leiden_seed)[1]
        for g, s in ((ga, scored_a), (gb, scored_b))
    }
    modules_long = pd.DataFrame(
        [(g, m, f) for g, mods in modules.items() for m, fs in mods.items() for f in fs],
        columns=["group", "module", "feature_id"],
    )

    if copy:
        ldata = safe_copy(ldata)
        gene_ad = ldata.require("gene")
    write_uns_payload(
        gene_ad, key_added, params=params,
        tables={
            "scored_pair_a": scored_a, "scored_pair_b": scored_b,
            "edge_class": edge_class, "modules": modules_long,
        },
        summary={
            "n_candidates": len(feature_matrix.columns),
            "n_pairs_tested": len(pair_set),
            "n_classified_pairs": len(edge_class),
            "classification_counts": edge_class["classification"].value_counts().to_dict(),
            "group_a": ga, "group_b": gb,
        },
    )
    weight = edge_class["classification"].map(_CLASS_WEIGHT)
    varp_key = VARP_KEY if key_added == "differential_coordination" else f"{key_added}_connectivities"
    edge_table_to_varp(
        gene_ad, edges=edge_class[weight.notna()].assign(weight=weight.dropna()),
        key=varp_key, weight_col="weight",
    )
    return ldata if copy else None
