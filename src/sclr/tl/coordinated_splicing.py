"""Coordinated splicing across genes or features.

Pairs of genes whose dominant-isoform usage co-varies across cells more
strongly than cell-type composition and Binomial read-depth sampling
alone predict. :func:`coordinated_splicing` runs on ``mod['transcript']``
with a cluster-aware Multinomial permutation null;
:func:`coordinated_features` runs on a per-cell ratio matrix
(``mod['event']`` ψ or a ratio layer of ``mod['junction']``) with a
cluster-stratified cell-shuffle null.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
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
from sclr._stats._association import CORR_METHODS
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
from sclr.pp._mudata_utils import safe_copy

__all__ = ["coordinated_features", "coordinated_splicing"]

VARP_KEY = "coordinated_splicing_connectivities"


def _validate_common_params(
    *,
    max_candidate_features: int,
    min_shared_cells: int,
    n_perms: int,
    z_threshold: float,
    p_threshold: float,
    n_jobs: int,
) -> None:
    if max_candidate_features < 1:
        msg = f"max_candidate_features must be >= 1; got {max_candidate_features!r}"
        raise ValueError(msg)
    if min_shared_cells < 2:
        msg = f"min_shared_cells must be >= 2; got {min_shared_cells!r}"
        raise ValueError(msg)
    if n_perms < 10:
        msg = f"n_perms must be >= 10 (perm_z_p requires >= 10 valid draws); got {n_perms!r}"
        raise ValueError(msg)
    if not np.isfinite(z_threshold) or z_threshold < 0.0:
        msg = f"z_threshold must be finite and >= 0; got {z_threshold!r}"
        raise ValueError(msg)
    if not np.isfinite(p_threshold) or not (0.0 < p_threshold <= 1.0):
        msg = f"p_threshold must be in (0, 1]; got {p_threshold!r}"
        raise ValueError(msg)
    if n_jobs == 0:
        msg = "n_jobs must be non-zero."
        raise ValueError(msg)


def _prepare_dominant_counts(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: dict[str, np.ndarray],
    candidates: Sequence[str],
    min_total_count: float,
) -> tuple[sp.csc_matrix, dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Extract a compact candidate-only CSC count matrix, dominant tx, and fractions.

    Validates ``counts_layer`` sparsely (avoiding dense ``(n_cells, n_tx)``
    materialisation) and slices only columns belonging to ``candidates``.
    """
    X_csr = resolve_counts_matrix(tx_ad, counts_layer, sparse=True)
    present = [g for g in candidates if g in gene_groups]
    if not present:
        empty_csc = sp.csc_matrix((tx_ad.n_obs, 0), dtype=np.float64)
        empty_dom = pd.DataFrame(index=pd.Index([], name="gene_id"))
        empty_frac = pd.DataFrame(index=tx_ad.obs_names)
        return empty_csc, {}, empty_dom, empty_frac

    col_parts: list[np.ndarray] = []
    sub_groups: dict[str, np.ndarray] = {}
    offset = 0
    for g in present:
        idx = gene_groups[g]
        k = len(idx)
        col_parts.append(idx)
        sub_groups[g] = np.arange(offset, offset + k, dtype=np.int64)
        offset += k
    cand_cols = np.concatenate(col_parts)
    X_cand = X_csr[:, cand_cols].tocsc()
    tx_sub = AnnData(
        X=X_cand,
        obs=pd.DataFrame(index=tx_ad.obs_names),
        var=pd.DataFrame(index=tx_ad.var_names[cand_cols]),
    )
    dom, feature_matrix = dominant_fraction(
        tx_sub, counts_layer=None, gene_groups=sub_groups,
        min_total_count=min_total_count, genes=present, X=X_cand,
    )
    return X_cand, sub_groups, dom, feature_matrix


def coordinated_splicing(  # noqa: PLR0913
    ldata: LongData,
    *,
    groupby: str | None = None,
    candidates: Sequence[str] | None = None,
    max_candidate_features: int = 500,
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
    key_added: str = "coordinated_splicing",
    copy: bool = False,
) -> LongData | None:
    """Detect coordinated isoform-usage pairs across genes.

    Parameters
    ----------
    ldata
        Container with ``mod['transcript']`` (bearing ``var['gene_id']``)
        and ``mod['gene']``.
    groupby
        Per-cell cluster column; the Multinomial null draws each cluster
        with its own pooled isoform proportions so cell-type co-expression
        cannot masquerade as splicing coordination.
    candidates
        Gene IDs to score, capped at ``max_candidate_features``. ``None``
        uses the overdispersed genes from :func:`sclr.tl.splicing_variability`,
        ranked by ``score``.
    min_shared_cells
        Cells where both genes meet ``min_total_count`` needed to score a pair.
    min_total_count
        Minimum reads a cell needs in a gene to enter its dominant fraction.
    n_perms
        Draws of the cluster-aware Multinomial null.
    z_threshold, p_threshold
        Cutoffs keeping significant edges (``|z| >= z_threshold`` and
        ``p_value < p_threshold``).
    random_state
        Seed or ``numpy.random.Generator``.
    counts_layer
        Raw transcript count layer; ``None`` reads ``.X``.
    detect_modules, leiden_resolution
        Run Leiden clustering on the positive-weight subgraph.
    n_jobs
        Parallel workers (joblib processes) across permutation chunks.
    key_added
        Key under ``mod['gene'].uns``. The adjacency is written to
        ``mod['gene'].varp['coordinated_splicing_connectivities']`` for
        the default ``key_added``, or ``f'{key_added}_connectivities'``
        for custom keys.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the modified copy. Writes ``mod['gene'].uns[key_added]``
    with tables ``scores`` (every scored pair), ``edges`` (the significant
    subset with ``weight`` / ``sign``), ``modules`` (``module`` /
    ``feature_id``) and ``module_activity`` (modules × clusters).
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

    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    gene_groups = resolve_gene_groups(tx_ad)
    rng, seed = _rng(random_state)
    leiden_seed = _leiden_seed(rng, seed)
    cand = _candidate_genes(gene_ad, candidates, max_candidate_features)
    cluster_labels = (
        None if groupby is None else resolve_obs_groups(ldata, groupby, modality="transcript")
    )
    # Validate counts_layer upfront even when < 3 candidates remain.
    X_cand, sub_groups, dom, feature_matrix = _prepare_dominant_counts(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        candidates=cand, min_total_count=min_total_count,
    )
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
    n_active = int(feature_matrix.shape[1])
    if n_active < 3:
        warnings.warn(
            f"only {n_active} candidate gene(s); "
            "fewer than 3 candidates yields at most 1 pair (skipping null scoring).",
            UserWarning, stacklevel=2,
        )
        feature_matrix = pd.DataFrame(index=tx_ad.obs_names)
        null = None
    else:
        null = partial(
            multinomial_perm_null_cluster_aware, X_cand,
            gene_groups=sub_groups,
            dominant_idx={g: int(dom.at[g, "dominant_tx_pos"]) for g in feature_matrix.columns},
            candidates=list(feature_matrix.columns), cluster_labels=cluster_labels,
            n_perms=n_perms, rng=rng, min_shared=min_shared_cells, min_count=min_total_count,
            n_jobs=n_jobs,
        )

    if copy:
        ldata = safe_copy(ldata)
        gene_ad = ldata.require("gene")
    _write_coordination(
        gene_ad, feature_matrix, null=null, cluster_labels=cluster_labels,
        z_threshold=z_threshold, p_threshold=p_threshold, min_shared=min_shared_cells,
        detect_modules=detect_modules, leiden_resolution=leiden_resolution,
        seed=leiden_seed, key_added=key_added, params=params, n_candidates=n_active,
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
        takes the first ``max_candidate_features`` features of ``mod[on]``.
    min_shared_cells
        Non-NaN cells a pair needs to be scored.
    n_perms, z_threshold, p_threshold, random_state, detect_modules, leiden_resolution, n_jobs
        Same as :func:`coordinated_splicing`.
    key_added
        Key under ``mod[on].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the modified copy. Same payload structure as
    :func:`coordinated_splicing`, stored on ``mod[on]``.
    """
    if on not in ("event", "junction"):
        msg = f"on={on!r}; expected 'event' or 'junction'."
        raise ValueError(msg)
    if on == "junction" and layer is None:
        msg = (
            "coordinated_features(on='junction') requires an explicit ratio layer "
            "(e.g. layer='clr' or a per-gene proportion layer); junction .X holds counts."
        )
        raise ValueError(msg)
    if method not in CORR_METHODS:
        msg = f"method={method!r}; expected one of {list(CORR_METHODS)}."
        raise ValueError(msg)
    _validate_common_params(
        max_candidate_features=max_candidate_features,
        min_shared_cells=min_shared_cells,
        n_perms=n_perms,
        z_threshold=z_threshold,
        p_threshold=p_threshold,
        n_jobs=n_jobs,
    )

    ad = ldata.require(on)
    mat = require_layer(ad, layer, modality=on)
    rng, seed = _rng(random_state)
    leiden_seed = _leiden_seed(rng, seed)
    if candidates is None:
        all_names = list(ad.var_names.astype(str))
        if len(all_names) > max_candidate_features:
            warnings.warn(
                f"mod[{on!r}] has {len(all_names)} features; capping to the first "
                f"{max_candidate_features} (pass candidates= to select specific features).",
                UserWarning, stacklevel=2,
            )
        cand = all_names[:max_candidate_features]
    else:
        known = set(ad.var_names.astype(str))
        cand = list(dict.fromkeys(str(f) for f in candidates if str(f) in known))[:max_candidate_features]

    cluster_labels = (
        None if groupby is None else resolve_obs_groups(ldata, groupby, modality=on)
    )
    params = {
        "on": on, "layer": layer, "method": method, "groupby": groupby,
        "candidates": "<all>" if candidates is None else "<custom_list>",
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells,
        "n_perms": n_perms, "z_threshold": z_threshold, "p_threshold": p_threshold,
        "random_state": seed, "detect_modules": detect_modules,
        "leiden_resolution": leiden_resolution, "n_jobs": n_jobs,
    }
    if len(cand) < 3:
        warnings.warn(
            f"only {len(cand)} candidate feature(s); "
            "fewer than 3 candidates yields at most 1 pair (skipping null scoring).",
            UserWarning, stacklevel=2,
        )
        feature_matrix = pd.DataFrame(index=ad.obs_names)
        null = None
    else:
        feature_matrix = dense_subframe(ad, mat, cand)
        null = partial(
            cell_shuffle_perm_null_cluster_aware, feature_matrix,
            cluster_labels=cluster_labels, n_perms=n_perms, rng=rng,
            min_shared=min_shared_cells, corr_method=method, n_jobs=n_jobs,
        )

    if copy:
        ldata = safe_copy(ldata)
        ad = ldata.require(on)
    _write_coordination(
        ad, feature_matrix, null=null, cluster_labels=cluster_labels,
        z_threshold=z_threshold, p_threshold=p_threshold, min_shared=min_shared_cells,
        detect_modules=detect_modules, leiden_resolution=leiden_resolution,
        seed=leiden_seed, key_added=key_added, params=params, n_candidates=len(cand),
        method=method,
    )
    return ldata if copy else None


def _rng(random_state) -> tuple[np.random.Generator, int | None]:
    if isinstance(random_state, np.random.Generator):
        return random_state, None
    if isinstance(random_state, (int, np.integer)) and not isinstance(random_state, bool):
        s = int(random_state)
        return np.random.default_rng(s), s
    return np.random.default_rng(random_state), None


def _leiden_seed(rng: np.random.Generator, seed: int | None) -> int:
    return seed if seed is not None else int(rng.integers(0, 2**31 - 1))


def _candidate_genes(gene_ad, candidates: Sequence[str] | None, max_n: int) -> list[str]:
    var_names = gene_ad.var_names
    if candidates is not None:
        known = set(var_names.astype(str))
        return list(dict.fromkeys(str(g) for g in candidates if str(g) in known))[:max_n]
    sv = gene_ad.uns.get("splicing_variability")
    if not isinstance(sv, dict) or "feature_classification" not in sv.get("tables", {}):
        msg = (
            "candidates=None requires mod['gene'].uns['splicing_variability']; "
            "run sclr.tl.splicing_variability first or pass candidates=[...]."
        )
        raise ValueError(msg)
    classification = sv["tables"]["feature_classification"]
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
    varp_key = VARP_KEY if key_added == "coordinated_splicing" else f"{key_added}_connectivities"
    edge_table_to_varp(feature_ad, edges=edges, key=varp_key, weight_col="weight")
