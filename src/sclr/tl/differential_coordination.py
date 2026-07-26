"""Differential coordination — network rewiring between two conditions.

Builds one shared candidate set, then a **symmetric pair set** that
qualifies in BOTH conditions (so a pair scored in only one condition is
``untestable``, never ``gained`` / ``lost`` by accident), then runs the
:func:`tl.coordinated_splicing` scoring kernel on each condition with
the same resolved RNG state — paired Monte Carlo reduces classification
variance.

The result lives on the **feature-axis** modality (gene for transcript
mode). The per-edge classification, per-condition module partitions,
module Jaccard overlap, and the untestable-pairs bucket are all stored
in the canonical payload schema.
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
    resolve_group_labels,
    resolve_modality,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._network import (
    _EMPTY_SCORE_COLS,
    build_network,
    build_symmetric_pair_set,
    classify_edges_between_conditions,
    detect_leiden_modules,
    jaccard_overlap_modules,
    score_pair_set,
    select_candidate_features,
)
from sclr._stats._usage import dominant_fraction_matrix, dominant_tx_per_gene
from lrdata import LongData


__all__ = ["differential_coordination"]

VARP_KEY = "differential_coordination_connectivities"

#: varp weight per edge class. Signs separate rewiring (negative) from
#: preservation (positive); magnitude 2 marks a one-sided edge.
_CLASS_WEIGHT = {"conserved": 1.0, "rewired": -1.0, "gained": 2.0, "lost": -2.0}

_EMPTY_EDGE_CLASS_COLS = [
    "feature1", "feature2", "r_a", "z_a", "p_a", "p_a_upper", "sig_a",
    "r_b", "z_b", "p_b", "p_b_upper", "sig_b", "classification",
]
_EMPTY_UNTESTABLE_COLS = ["feature1", "feature2", "scored_in", "r_obs", "z_score"]
_EMPTY_MODULE_COLS = ["group", "module", "feature_id"]


def differential_coordination(
    ldata: LongData,
    condition: str,
    group_a: str,
    group_b: str,
    *,
    on: Literal["transcript"] = "transcript",
    representation: Literal["dominant_fraction"] = "dominant_fraction",
    sub_groupby: Optional[str] = None,
    method: Literal["spearman_multinomial_perm"] = "spearman_multinomial_perm",
    candidate_source: Literal["splicing_variability", "all", "list"] = "splicing_variability",
    candidate_key: str = "splicing_variability",
    candidates: Optional[Sequence[str]] = None,
    max_candidate_features: int = 200,
    min_shared_cells: int = 30,
    min_total_count: int = 3,
    n_perms: int = 1000,
    z_threshold: float = 3.0,
    p_threshold: float = 0.01,
    random_state: Union[int, np.random.Generator] = 0,
    counts_layer: Optional[str] = None,
    cached_dominant_layer: Optional[str] = None,
    detect_modules: Union[bool, Literal["auto"]] = "auto",
    leiden_resolution: float = 1.0,
    key_added: str = "differential_coordination",
    copy: bool = False,
) -> Optional[LongData]:
    """Compare per-condition coordination networks.

    Parameters
    ----------
    ldata
        Target container with a ``transcript`` modality.
    condition, group_a, group_b
        Condition column (resolved via
        :func:`sclr._resolvers.resolve_obs_groups`) and the two values
        to compare.
    on
        Currently only ``"transcript"`` is supported.
    representation
        Currently only ``"dominant_fraction"`` is supported.
    sub_groupby
        Optional per-condition sub-cluster column for the cluster-aware
        Multinomial null INSIDE each condition. If ``None``, each
        condition gets a single global p_hat.
    method
        Only ``"spearman_multinomial_perm"`` is supported.
    candidate_source
        See :func:`tl.coordinated_splicing` for the three modes.
    candidate_key, candidates, max_candidate_features
        See :func:`tl.coordinated_splicing`.
    min_shared_cells
        Pairs need this many non-NaN cells in BOTH conditions to enter
        the symmetric pair set; otherwise they go to ``untestable``.
    min_total_count
        Per-(cell, gene) count floor for the dominant-tx fraction; cells
        below it are NaN for that gene.
    n_perms, z_threshold, p_threshold
        Per-condition scoring thresholds, applied exactly as in
        :func:`tl.coordinated_splicing`: a pair is significant in a
        condition when ``|z| > z_threshold`` and its BH-adjusted
        permutation p is ``< p_threshold``. BH runs **within** each
        condition, over that condition's scored pairs.
    random_state
        Seed (int) or Generator. Both per-condition score runs are
        seeded from the same root — paired Monte Carlo reduces the
        per-edge classification variance. A Generator is reduced to one
        int seed up front, so the two runs stay paired.
    counts_layer
        Source for transcript counts.
    cached_dominant_layer
        Optional cached cells × genes dominant-fraction layer on the gene
        modality; skips recomputing it. Must match
        ``pp.isoform_state(layer_added=...)``.
    detect_modules
        ``True`` / ``"auto"`` (equivalent) run Leiden detection per
        condition whenever that condition's network has an edge;
        ``False`` skips it. A missing ``[coordination]`` extra raises
        :class:`ImportError` rather than reporting zero modules.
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
    The payload lands on ``ldata.mod['gene'].uns[key_added]`` with tables

    ``scored_pair_a`` / ``scored_pair_b``
        Per-condition score tables, same columns as the
        :func:`tl.coordinated_splicing` ``scores`` table.
    ``edge_class``
        Pairs scored in both conditions: ``feature1``, ``feature2``,
        ``r_a``, ``z_a``, ``p_a``, ``p_a_upper``, ``sig_a``, the ``_b``
        counterparts, and ``classification`` ∈ ``conserved`` (significant
        in both, same sign), ``rewired`` (both, opposite sign), ``lost``
        (A only), ``gained`` (B only), ``ns_in_both``.
    ``untestable_pairs``
        Pairs scored in one condition only — deliberately **not**
        classified, so a coverage gap can never masquerade as
        gained/lost.
    ``module_jaccard``
        Module-by-module Jaccard overlap, rows ``{group_a}_M*``, columns
        ``{group_b}_M*``.
    ``modules``
        Long-form ``group`` / ``module`` / ``feature_id`` membership for
        both conditions.

    Classified edges are also written to
    ``ldata.mod['gene'].varp['differential_coordination_connectivities']``
    with the weight encoding ``conserved=+1``, ``rewired=-1``,
    ``gained=+2``, ``lost=-2``; ``ns_in_both`` contributes no entry.

    "Rewiring" is a statement about **correlation structure changing
    between conditions**, not about a regulatory circuit being altered.
    A pair can also change class because its power changed — read
    ``n_shared_cells`` in the per-condition score tables before
    interpreting a ``gained`` / ``lost`` call.
    """
    if copy:
        ldata = ldata.copy()
    if detect_modules not in (True, False, "auto"):
        raise ValueError(
            f"differential_coordination: detect_modules={detect_modules!r} "
            "not understood; expected True, False or 'auto'."
        )
    if on != "transcript":
        raise NotImplementedError(
            f"differential_coordination: on={on!r} not implemented."
        )
    if representation != "dominant_fraction":
        raise NotImplementedError(
            f"differential_coordination: representation={representation!r} not implemented."
        )
    if method != "spearman_multinomial_perm":
        raise NotImplementedError(
            f"differential_coordination: method={method!r} not implemented."
        )

    tx_ad = resolve_modality(ldata, "transcript")
    gene_ad = resolve_modality(ldata, "gene")
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.differential_coordination requires tx.var['gene_id']."
        )

    counts_X = resolve_counts_matrix(
        tx_ad, counts_layer, caller="tl.differential_coordination",
        require_nonnegative_int=True,
    )
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_group_labels(
        ldata, condition, caller="tl.differential_coordination",
        modality="transcript",
    )
    cells = tx_ad.obs_names.to_numpy()
    cells_a = list(cells[labels == str(group_a)])
    cells_b = list(cells[labels == str(group_b)])
    if not cells_a or not cells_b:
        raise ValueError(
            f"tl.differential_coordination: condition={condition!r} contains "
            f"no cells in group_a={group_a!r} ({len(cells_a)}) or "
            f"group_b={group_b!r} ({len(cells_b)})."
        )

    sub_clusters = None
    if sub_groupby is not None:
        sub_clusters = resolve_obs_groups(ldata, sub_groupby, modality="transcript")

    # ------------------------------------------------------------------
    # Candidate selection (shared across conditions)
    # ------------------------------------------------------------------
    feature_axis_index = pd.Index(gene_ad.var_names.astype(str))
    if candidate_source == "splicing_variability":
        if candidate_key not in gene_ad.uns:
            raise ValueError(
                f"differential_coordination: candidate_source='splicing_variability' "
                f"but {candidate_key!r} not in gene.uns. Run sclr.tl.splicing_variability "
                "first or pass candidate_source='all'/'list'."
            )
        cl = gene_ad.uns[candidate_key]["tables"]["feature_classification"]
        cand = select_candidate_features(
            cl, feature_axis=feature_axis_index,
            max_features=max_candidate_features,
        )
    elif candidate_source == "all":
        cand = list(feature_axis_index)[:max_candidate_features]
    elif candidate_source == "list":
        if candidates is None:
            raise ValueError(
                "differential_coordination: candidate_source='list' requires candidates=..."
            )
        valid = set(feature_axis_index)
        cand = [str(g) for g in candidates if str(g) in valid][:max_candidate_features]
    else:
        raise ValueError(
            f"differential_coordination: unknown candidate_source={candidate_source!r}."
        )

    if len(cand) < 3:
        raise ValueError(
            f"differential_coordination: only {len(cand)} candidate(s) — need ≥3."
        )

    # ------------------------------------------------------------------
    # Feature matrix (cells × candidates) — transcript dominant fractions
    # ------------------------------------------------------------------
    dom_tx = dominant_tx_per_gene(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
    )
    if cached_dominant_layer is None:
        feature_matrix = dominant_fraction_matrix(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
            dominant_tx=dom_tx, min_total_count=min_total_count,
            genes=[g for g in cand if g in dom_tx.index],
        )
    else:
        if cached_dominant_layer not in gene_ad.layers:
            raise ValueError(
                f"differential_coordination: cached_dominant_layer="
                f"{cached_dominant_layer!r} not in gene.layers."
            )
        feature_matrix = dense_subframe(
            gene_ad, gene_ad.layers[cached_dominant_layer], cand,
        )
    dominant_pos = {
        g: int(dom_tx.loc[g, "dominant_tx_pos"])
        for g in feature_matrix.columns if g in dom_tx.index
    }
    cand_in_matrix = list(feature_matrix.columns)

    # One root seed for both conditions: paired Monte Carlo cancels most
    # of the per-edge classification variance.
    seed_int = (
        int(random_state.integers(0, 2**31 - 1))
        if isinstance(random_state, np.random.Generator)
        else int(random_state)
    )

    # Single source of truth — the empty and the full payload must not be
    # able to drift apart.
    params = {
        "condition": condition,
        "group_a": group_a, "group_b": group_b,
        "on": on, "representation": representation,
        "sub_groupby": sub_groupby, "method": method,
        "candidate_source": candidate_source,
        "candidate_key": candidate_key,
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells,
        "min_total_count": min_total_count,
        "n_perms": n_perms,
        "z_threshold": z_threshold, "p_threshold": p_threshold,
        "random_state": seed_int,
        "counts_layer": counts_layer,
        "cached_dominant_layer": cached_dominant_layer,
        "detect_modules": detect_modules,
        "leiden_resolution": leiden_resolution,
    }

    # ------------------------------------------------------------------
    # Symmetric pair set: pairs that qualify in BOTH conditions
    # ------------------------------------------------------------------
    pair_set = build_symmetric_pair_set(
        feature_matrix, cand_in_matrix, cells_a, cells_b,
        min_shared=min_shared_cells,
    )
    if pair_set.empty:
        warnings.warn(
            "differential_coordination: no candidate pair qualifies in both "
            "conditions with ≥min_shared_cells. Returning empty result.",
            UserWarning, stacklevel=2,
        )
        empty_scored = pd.DataFrame(columns=_EMPTY_SCORE_COLS)
        write_uns_payload(
            gene_ad,
            key_added,
            params=params,
            tables={
                "scored_pair_a": empty_scored,
                "scored_pair_b": empty_scored,
                "edge_class": pd.DataFrame(columns=_EMPTY_EDGE_CLASS_COLS),
                "untestable_pairs": pd.DataFrame(columns=_EMPTY_UNTESTABLE_COLS),
                "module_jaccard": pd.DataFrame(index=pd.Index([], name="module")),
                "modules": pd.DataFrame(columns=_EMPTY_MODULE_COLS),
            },
            source_modality="transcript",
            feature_axis="gene",
            summary={
                "n_candidates": int(len(cand_in_matrix)),
                "n_symmetric_pairs": 0,
                "n_classified_pairs": 0,
                "n_untestable_pairs": 0,
                "classification_counts": {},
                "n_modules_a": 0,
                "n_modules_b": 0,
                "group_a": str(group_a), "group_b": str(group_b),
                "condition": str(condition),
            },
        )
        return ldata if copy else None

    cell_to_row = {c: i for i, c in enumerate(tx_ad.obs_names)}

    def _score_one(cells: list[str], label: str) -> pd.DataFrame:
        rows_idx = np.asarray([cell_to_row[c] for c in cells], dtype=np.int64)
        X_sub = counts_X[rows_idx]
        fm_sub = feature_matrix.loc[cells]
        if sub_clusters is not None:
            cl_sub = sub_clusters.reindex(cells)
        else:
            cl_sub = pd.Series([label] * len(cells), index=cells, name="condition")
        rng_sub = np.random.default_rng(seed_int)
        return score_pair_set(
            counts_X=X_sub,
            gene_groups=gene_groups,
            dominant_pos=dominant_pos,
            feature_matrix=fm_sub,
            candidates=cand_in_matrix,
            cluster_labels=cl_sub,
            n_perms=n_perms,
            rng=rng_sub,
            z_threshold=z_threshold,
            p_threshold=p_threshold,
            pair_set=pair_set,
            min_shared=min_shared_cells,
            verbose=False,
        )

    scored_a = _score_one(cells_a, str(group_a))
    scored_b = _score_one(cells_b, str(group_b))

    # ------------------------------------------------------------------
    # Edge classification + per-condition networks/modules + Jaccard
    # ------------------------------------------------------------------
    edge_class, untestable_pairs = classify_edges_between_conditions(
        scored_a, scored_b,
        group_a_name=str(group_a), group_b_name=str(group_b),
    )

    net_a = build_network(scored_a)
    net_b = build_network(scored_b)

    def _modules(net: dict) -> dict[int, list[str]]:
        # A missing [coordination] extra raises out of here on purpose:
        # silently returning zero modules would read as "this condition
        # has no co-splicing modules".
        if not (detect_modules and net["nodes"]):
            return {}
        mods, _ = detect_leiden_modules(
            net, resolution=leiden_resolution, random_state=seed_int,
        )
        return mods

    modules_a = _modules(net_a)
    modules_b = _modules(net_b)

    jaccard = jaccard_overlap_modules(
        modules_a, modules_b, label_a=str(group_a), label_b=str(group_b),
    )
    if jaccard.empty:
        jaccard = pd.DataFrame(index=pd.Index([], name="module"))
    else:
        jaccard.index.name = "module"

    modules_long = pd.DataFrame(
        [
            {"group": group, "module": mid, "feature_id": g}
            for group, mods in ((str(group_a), modules_a), (str(group_b), modules_b))
            for mid, members in mods.items()
            for g in members
        ],
        columns=_EMPTY_MODULE_COLS,
    )

    summary = {
        "n_candidates": int(len(cand_in_matrix)),
        "n_symmetric_pairs": int(len(pair_set)),
        "n_classified_pairs": int(len(edge_class)),
        "n_untestable_pairs": int(len(untestable_pairs)),
        "classification_counts": (
            edge_class["classification"].value_counts().to_dict()
            if not edge_class.empty else {}
        ),
        "n_modules_a": int(len(modules_a)),
        "n_modules_b": int(len(modules_b)),
        "group_a": str(group_a), "group_b": str(group_b),
        "condition": str(condition),
    }

    write_uns_payload(
        gene_ad,
        key_added,
        params=params,
        tables={
            "scored_pair_a": scored_a,
            "scored_pair_b": scored_b,
            "edge_class": edge_class,
            "untestable_pairs": untestable_pairs,
            "module_jaccard": jaccard,
            "modules": modules_long,
        },
        source_modality="transcript",
        feature_axis="gene",
        summary=summary,
    )

    weight = edge_class["classification"].map(_CLASS_WEIGHT)
    diff_edges = edge_class.loc[weight.notna()].assign(weight=weight.dropna())
    if not diff_edges.empty:
        var_set = set(gene_ad.var_names.astype(str))
        endpoints = set(diff_edges["feature1"]) | set(diff_edges["feature2"])
        if endpoints.issubset(var_set):
            edge_table_to_varp(
                gene_ad, edges=diff_edges, key=VARP_KEY,
                feature_id_cols=("feature1", "feature2"),
                weight_col="weight",
            )

    return ldata if copy else None
