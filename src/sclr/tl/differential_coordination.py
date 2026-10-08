"""Coordination-network rewiring between two conditions.

One candidate set and one symmetric pair set (pairs with enough cells
in both conditions) are scored per condition with the
:func:`tl.coordinated_splicing` kernel from the same seed, then every
pair is classified as conserved, rewired, lost, gained or not
significant in either.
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
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._network import (
    build_symmetric_pair_set,
    classify_edges_between_conditions,
    score_pair_set,
)
from sclr._stats._testing import multinomial_perm_null_cluster_aware
from sclr._stats._usage import dominant_fraction
from sclr.tl.coordinated_splicing import _candidate_genes, _leiden_modules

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
    min_total_count: int = 3,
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
    """Compare coordination networks between two conditions.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality carrying ``var['gene_id']``.
    condition, group_a, group_b
        Condition column and the two values to compare.
    sub_groupby
        Cluster column that stratifies the Multinomial null inside each
        condition.
    candidates, max_candidate_features
        Genes to score, capped; ``None`` ranks the over-dispersed genes of
        ``mod['gene'].uns['splicing_variability']``.
    min_shared_cells
        Non-NaN cells a pair needs in **both** conditions to be scored.
    min_total_count
        Per-(cell, gene) count floor below which the dominant fraction is NaN.
    n_perms, z_threshold, p_threshold
        Per-condition significance as in :func:`tl.coordinated_splicing`,
        with BH run within each condition.
    random_state
        Seed; both conditions are scored from the same seed so the
        classification is paired.
    counts_layer
        Transcript count layer; ``None`` reads ``.X``.
    detect_modules, leiden_resolution
        Run Leiden per condition (needs the ``[coordination]`` extra).
    n_jobs
        Worker processes for the permutation nulls.
    key_added, copy
        ``uns`` key of the result; return a modified copy.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes
    ``mod['gene'].uns[key_added]`` with tables ``scored_pair_a`` /
    ``scored_pair_b`` (per-condition ``scores`` tables), ``edge_class``
    (``r_a``, ``z_a``, ``p_a``, ``sig_a``, the ``_b`` counterparts and
    ``classification`` ∈ conserved / rewired / lost / gained /
    ns_in_both) and ``modules`` (``group`` / ``module`` / ``feature_id``).
    Classified edges also go to
    ``mod['gene'].varp['differential_coordination_connectivities']``
    weighted conserved +1, rewired −1, gained +2, lost −2.
    """
    if copy:
        ldata = ldata.copy()
    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    counts_X = resolve_counts_matrix(tx_ad, counts_layer)
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_group_labels(ldata, condition, modality="transcript")
    cells_a = tx_ad.obs_names[labels == str(group_a)]
    cells_b = tx_ad.obs_names[labels == str(group_b)]
    if not len(cells_a) or not len(cells_b):
        msg = (
            f"condition={condition!r} has {len(cells_a)} cell(s) in group_a={group_a!r} "
            f"and {len(cells_b)} in group_b={group_b!r}."
        )
        raise ValueError(msg)
    sub_clusters = (
        None if sub_groupby is None
        else resolve_obs_groups(ldata, sub_groupby, modality="transcript")
    )
    cand = _candidate_genes(gene_ad, candidates, max_candidate_features)
    if len(cand) < 3:
        msg = f"only {len(cand)} candidate gene(s); at least 3 are needed."
        raise ValueError(msg)
    dom, feature_matrix = dominant_fraction(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        min_total_count=min_total_count, genes=cand,
    )
    dominant_pos = {g: int(dom.at[g, "dominant_tx_pos"]) for g in feature_matrix.columns}
    seed = (
        int(random_state.integers(0, 2**31 - 1))
        if isinstance(random_state, np.random.Generator) else int(random_state)
    )
    params = {
        "condition": condition, "group_a": group_a, "group_b": group_b,
        "sub_groupby": sub_groupby,
        "candidates": "splicing_variability" if candidates is None else "<custom_list>",
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells, "min_total_count": min_total_count,
        "n_perms": n_perms, "z_threshold": z_threshold, "p_threshold": p_threshold,
        "random_state": seed, "counts_layer": counts_layer,
        "detect_modules": detect_modules, "leiden_resolution": leiden_resolution,
        "n_jobs": n_jobs,
    }
    pair_set = build_symmetric_pair_set(
        feature_matrix, cells_a, cells_b, min_shared=min_shared_cells,
    )
    if not pair_set:
        warnings.warn(
            "no candidate pair has min_shared_cells cells in both conditions; "
            "the result is empty.", UserWarning, stacklevel=2,
        )

    def score(cells, label):
        rows = tx_ad.obs_names.get_indexer(cells)
        clusters = (
            sub_clusters.reindex(cells) if sub_clusters is not None
            else pd.Series(label, index=cells)
        )
        null = partial(
            multinomial_perm_null_cluster_aware, counts_X[rows],
            gene_groups=gene_groups, dominant_idx=dominant_pos,
            candidates=list(feature_matrix.columns), cluster_labels=clusters,
            n_perms=n_perms, rng=np.random.default_rng(seed),
            min_shared=min_shared_cells, min_count=min_total_count, n_jobs=n_jobs,
        )
        return score_pair_set(
            feature_matrix.loc[cells], null=null, z_threshold=z_threshold,
            p_threshold=p_threshold, min_shared=min_shared_cells, pair_set=pair_set,
        )

    scored_a, scored_b = score(cells_a, str(group_a)), score(cells_b, str(group_b))
    edge_class = classify_edges_between_conditions(scored_a, scored_b)
    modules = {
        str(g): _leiden_modules(s, detect=detect_modules, resolution=leiden_resolution, seed=seed)[1]
        for g, s in ((group_a, scored_a), (group_b, scored_b))
    }
    modules_long = pd.DataFrame(
        [(g, m, f) for g, mods in modules.items() for m, fs in mods.items() for f in fs],
        columns=["group", "module", "feature_id"],
    )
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
            "group_a": str(group_a), "group_b": str(group_b),
        },
    )
    weight = edge_class["classification"].map(_CLASS_WEIGHT)
    edge_table_to_varp(
        gene_ad, edges=edge_class[weight.notna()].assign(weight=weight.dropna()),
        key=VARP_KEY, weight_col="weight",
    )
    return ldata if copy else None
