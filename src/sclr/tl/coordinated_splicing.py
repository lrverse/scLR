"""Coordinated isoform usage across genes.

:func:`coordinated_splicing` correlates per-gene dominant-transcript
fractions across cells and calibrates every pair against a
cluster-aware Multinomial permutation null; :func:`coordinated_features`
does the same on a bounded-ratio matrix (event ψ, junction CLR or
proportion) against a within-cluster cell-shuffle null. Both write the
scored pairs, significant edges and Leiden modules to ``uns`` and the
edge adjacency to ``varp``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import (
    dense_subframe,
    edge_table_to_varp,
    require_layer,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._network import (
    SCORE_COLS,
    build_network,
    detect_leiden_modules,
    score_pair_set,
    select_candidate_features,
    summarize_modules,
)
from sclr._stats._testing import (
    cell_shuffle_perm_null_cluster_aware,
    multinomial_perm_null_cluster_aware,
)
from sclr._stats._usage import dominant_fraction

__all__ = ["coordinated_features", "coordinated_splicing"]

VARP_KEY = "coordinated_splicing_connectivities"


def coordinated_splicing(  # noqa: PLR0913
    ldata: LongData,
    *,
    groupby: str | None = None,
    candidates: Sequence[str] | None = None,
    max_candidate_features: int = 500,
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
    key_added: str = "coordinated_splicing",
    copy: bool = False,
) -> LongData | None:
    """Detect coordinated dominant-isoform usage across genes.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality carrying ``var['gene_id']``.
    groupby
        Per-cell cluster column; the permutation null is then stratified by
        cluster.
    candidates
        Genes to score, capped at ``max_candidate_features``. ``None`` ranks
        the over-dispersed genes of ``mod['gene'].uns['splicing_variability']``
        by ``rho_max``.
    min_shared_cells
        Non-NaN cells a pair needs to be scored.
    min_total_count
        Per-(cell, gene) count floor below which the dominant fraction
        is NaN.
    n_perms, z_threshold, p_threshold
        A pair is ``significant`` when ``|z_score| > z_threshold`` and its
        BH-adjusted permutation p is ``< p_threshold``.
    random_state
        Seed or :class:`numpy.random.Generator` for the null and the Leiden
        partition.
    counts_layer
        Transcript count layer; ``None`` reads ``.X``.
    detect_modules, leiden_resolution
        Run Leiden on the significant-pair network (needs the
        ``[coordination]`` extra; a missing one raises).
    n_jobs
        Worker processes for the permutation null; the result is identical
        for any value.
    key_added
        ``uns`` key of the result and ``varp`` key of the adjacency.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes
    ``mod['gene'].uns[key_added]`` with tables ``scores`` (every scored
    pair), ``edges`` (the significant subset with ``weight`` / ``sign``),
    ``modules`` (``module`` / ``feature_id``) and ``module_activity``
    (modules × clusters), and the adjacency to
    ``mod['gene'].varp['coordinated_splicing_connectivities']``.
    """
    if copy:
        ldata = ldata.copy()
    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    gene_groups = resolve_gene_groups(tx_ad)
    rng, seed = _rng(random_state)
    params = {
        "groupby": groupby,
        "candidates": "splicing_variability" if candidates is None else "<custom_list>",
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells, "min_total_count": min_total_count,
        "n_perms": n_perms, "z_threshold": z_threshold, "p_threshold": p_threshold,
        "random_state": seed, "counts_layer": counts_layer,
        "detect_modules": detect_modules, "leiden_resolution": leiden_resolution,
        "n_jobs": n_jobs,
    }
    cand = _candidate_genes(gene_ad, candidates, max_candidate_features)
    cluster_labels = (
        None if groupby is None else resolve_obs_groups(ldata, groupby, modality="transcript")
    )
    if len(cand) < 3:
        warnings.warn(
            f"only {len(cand)} candidate gene(s); at least 3 are needed to score a pair.",
            UserWarning, stacklevel=2,
        )
        feature_matrix = pd.DataFrame(index=tx_ad.obs_names)
        null = None
    else:
        counts_X = resolve_counts_matrix(tx_ad, counts_layer)
        dom, feature_matrix = dominant_fraction(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
            min_total_count=min_total_count, genes=cand,
        )
        null = partial(
            multinomial_perm_null_cluster_aware, counts_X,
            gene_groups=gene_groups,
            dominant_idx={g: int(dom.at[g, "dominant_tx_pos"]) for g in feature_matrix.columns},
            candidates=list(feature_matrix.columns), cluster_labels=cluster_labels,
            n_perms=n_perms, rng=rng, min_shared=min_shared_cells, min_count=min_total_count,
            n_jobs=n_jobs,
        )
    _write_coordination(
        gene_ad, feature_matrix, null=null, cluster_labels=cluster_labels,
        z_threshold=z_threshold, p_threshold=p_threshold, min_shared=min_shared_cells,
        detect_modules=detect_modules, leiden_resolution=leiden_resolution, seed=seed,
        key_added=key_added, params=params, n_candidates=len(cand),
    )
    return ldata if copy else None


def coordinated_features(  # noqa: PLR0913
    ldata: LongData,
    *,
    on: Literal["event", "junction"],
    layer: str | None = None,
    method: Literal["spearman", "pearson"] = "spearman",
    groupby: str | None = None,
    candidates: Sequence[str] | None = None,
    max_candidate_features: int = 500,
    min_shared_cells: int = 30,
    n_perms: int = 1000,
    z_threshold: float = 3.0,
    p_threshold: float = 0.01,
    random_state: int | np.random.Generator = 0,
    detect_modules: bool = True,
    leiden_resolution: float = 1.0,
    n_jobs: int = 1,
    key_added: str = "coordinated_splicing",
    copy: bool = False,
) -> LongData | None:
    """Detect coordinated pairs on a per-cell ratio matrix (event ψ, junction CLR / proportion).

    Parameters
    ----------
    ldata
        Container with ``mod[on]``.
    on
        ``"event"`` or ``"junction"``.
    layer
        Matrix of ``mod[on]`` holding the ratios; ``None`` reads ``.X``.
        Junction features must name a ratio layer, since junction ``.X``
        holds counts.
    method
        Per-pair correlation, ``"spearman"`` or ``"pearson"``.
    groupby
        Per-cell cluster column; the permutation null is then stratified by
        cluster.
    candidates
        Features to score, capped at ``max_candidate_features``. ``None``
        takes every feature of ``mod[on]``.
    min_shared_cells
        Non-NaN cells a pair needs to be scored.
    n_perms, z_threshold, p_threshold
        A pair is ``significant`` when ``|z_score| > z_threshold`` and its
        BH-adjusted permutation p is ``< p_threshold``.
    random_state
        Seed or :class:`numpy.random.Generator` for the null and the Leiden
        partition.
    detect_modules, leiden_resolution
        Run Leiden on the significant-pair network (needs the
        ``[coordination]`` extra; a missing one raises).
    n_jobs
        Worker processes for the permutation null; the result is identical
        for any value.
    key_added
        ``uns`` key of the result and ``varp`` key of the adjacency.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes
    ``mod[on].uns[key_added]`` with tables ``scores`` (every scored pair),
    ``edges`` (the significant subset with ``weight`` / ``sign``),
    ``modules`` (``module`` / ``feature_id``) and ``module_activity``
    (modules × clusters), and the adjacency to
    ``mod[on].varp['coordinated_splicing_connectivities']``.
    """
    if copy:
        ldata = ldata.copy()
    if on not in ("event", "junction"):
        msg = f"on={on!r}; expected 'event' or 'junction'."
        raise ValueError(msg)
    if on == "junction" and layer is None:
        msg = "junction features need layer= naming a ratio layer ('clr' or 'proportion')."
        raise ValueError(msg)
    feature_ad = ldata.require(on)
    matrix = require_layer(feature_ad, layer, modality=on)
    rng, seed = _rng(random_state)
    params = {
        "on": on, "layer": layer, "method": method, "groupby": groupby,
        "candidates": "all" if candidates is None else "<custom_list>",
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells, "n_perms": n_perms,
        "z_threshold": z_threshold, "p_threshold": p_threshold, "random_state": seed,
        "detect_modules": detect_modules, "leiden_resolution": leiden_resolution,
        "n_jobs": n_jobs,
    }
    var_names = pd.Index(feature_ad.var_names.astype(str))
    cand = (
        list(var_names) if candidates is None
        else [str(f) for f in candidates if str(f) in set(var_names)]
    )[:max_candidate_features]
    cluster_labels = None if groupby is None else resolve_obs_groups(ldata, groupby, modality=on)
    if len(cand) < 3:
        warnings.warn(
            f"only {len(cand)} candidate feature(s); at least 3 are needed to score a pair.",
            UserWarning, stacklevel=2,
        )
        feature_matrix = pd.DataFrame(index=feature_ad.obs_names)
        null = None
    else:
        feature_matrix = dense_subframe(feature_ad, matrix, cand)
        null = partial(
            cell_shuffle_perm_null_cluster_aware, feature_matrix,
            cluster_labels=cluster_labels, n_perms=n_perms, rng=rng,
            min_shared=min_shared_cells, corr_method=method, n_jobs=n_jobs,
        )
    _write_coordination(
        feature_ad, feature_matrix, null=null, method=method, cluster_labels=cluster_labels,
        z_threshold=z_threshold, p_threshold=p_threshold, min_shared=min_shared_cells,
        detect_modules=detect_modules, leiden_resolution=leiden_resolution, seed=seed,
        key_added=key_added, params=params, n_candidates=len(cand),
    )
    return ldata if copy else None


def _rng(random_state) -> tuple[np.random.Generator, int | None]:
    """Return ``(generator, recorded_seed)``.

    A Generator is used as given and recorded as ``None``.
    """
    if isinstance(random_state, np.random.Generator):
        return random_state, None
    return np.random.default_rng(int(random_state)), int(random_state)


def _candidate_genes(gene_ad, candidates: Sequence[str] | None, max_n: int) -> list[str]:
    """Candidate gene ids: the ``splicing_variability`` ranking, or the given ids present on the gene axis."""
    var_names = pd.Index(gene_ad.var_names.astype(str))
    if candidates is not None:
        known = set(var_names)
        return [str(g) for g in candidates if str(g) in known][:max_n]
    if "splicing_variability" not in gene_ad.uns:
        msg = (
            "candidates=None reads mod['gene'].uns['splicing_variability']; "
            "run tl.splicing_variability first or pass candidates=."
        )
        raise ValueError(msg)
    classification = gene_ad.uns["splicing_variability"]["tables"]["feature_classification"]
    return select_candidate_features(classification, var_names=var_names, max_features=max_n)


def _leiden_modules(scored: pd.DataFrame, *, detect: bool, resolution: float, seed: int | None):
    """``(edges, modules)`` of the significant-pair network of ``scored``."""
    edges, nodes = build_network(scored)
    modules = (
        detect_leiden_modules(edges, nodes, resolution=resolution, random_state=seed or 0)
        if detect and nodes else {}
    )
    return edges, modules


def _write_coordination(  # noqa: PLR0913
    feature_ad, feature_matrix: pd.DataFrame, *, null, cluster_labels, z_threshold, p_threshold,
    min_shared, detect_modules, leiden_resolution, seed, key_added, params, n_candidates,
    method: str = "spearman",
) -> None:
    """Score the pairs of ``feature_matrix`` (none when ``null`` is ``None``), build modules, write ``uns`` and ``varp``."""
    scored = (
        score_pair_set(
            feature_matrix, null=null, method=method, z_threshold=z_threshold,
            p_threshold=p_threshold, min_shared=min_shared,
        ) if null is not None else pd.DataFrame(columns=SCORE_COLS)
    )
    edges, modules = _leiden_modules(
        scored, detect=detect_modules, resolution=leiden_resolution, seed=seed,
    )
    modules_df = pd.DataFrame(
        [(m, g) for m, members in modules.items() for g in members],
        columns=["module", "feature_id"],
    )
    activity = summarize_modules(
        modules, feature_matrix=feature_matrix, cluster_labels=cluster_labels,
    )
    write_uns_payload(
        feature_ad, key_added, params=params,
        tables={"scores": scored, "edges": edges, "modules": modules_df, "module_activity": activity},
        summary={
            "n_candidates": int(n_candidates), "n_scored_pairs": len(scored),
            "n_significant_pairs": len(edges), "n_modules": len(modules),
        },
    )
    edge_table_to_varp(feature_ad, edges=edges, key=VARP_KEY, weight_col="weight")
