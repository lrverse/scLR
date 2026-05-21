"""Coordinated splicing networks.

Modality-aware coordination test dispatcher across transcript / event
/ junction features. The default mode —
``on='transcript', representation='dominant_fraction',
method='spearman_multinomial_perm'`` — runs:

  1. Candidate genes ranked by ``rho_max`` from a previous
     :func:`tl.splicing_variability` call (or any user-supplied list).
  2. Per-cell dominant-tx fraction matrix computed transiently
     (default) or read from ``gene.layers[layer]`` (opt-in cache).
  3. Pairwise Spearman r_obs across candidates (NaN-aware intersection
     with ``min_shared_cells`` floor).
  4. Cluster-aware Multinomial permutation null over ``n_perms`` draws.
  5. Z-score + Clopper-Pearson 97.5% one-sided upper-bounded
     permutation p-value as the significance call (robust to MC noise).
  6. Optional Leiden community detection via the ``[coordination]``
     extras — call-time import, no silent fallback.

Storage: result lives on the **feature-axis** modality (gene for
transcript-mode, event for event-mode, junction for junction-mode).
When the feature axis aligns to ``mod.var_names``, the significant-pair
adjacency is also written as a sparse ``mod.varp`` matrix.
"""

from __future__ import annotations

import warnings
from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._constants import EVENT, GENE, JUNCTION, TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr._resolvers import (
    edge_table_to_varp,
    resolve_counts_matrix,
    resolve_event_groups,
    resolve_gene_groups,
    resolve_modality,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._network import (
    build_network,
    detect_leiden_modules,
    jaccard_overlap_modules,
    score_pair_set,
    select_candidate_features,
    summarize_modules,
)
from sclr._stats._topology import dominant_fraction_matrix, dominant_tx_per_gene
from sclr.core.longdata import LongData


__all__ = ["coordinated_splicing"]


def _build_feature_matrix_transcript(
    tx_ad, *, counts_layer: Optional[str], representation: str,
    candidates: Sequence[str], gene_groups: dict[str, np.ndarray],
    min_total_count: int,
    cached_layer: Optional[str], gene_ad,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build the (cells × candidates) feature matrix for transcript mode.

    Returns ``(feature_matrix, dominant_pos)`` where ``dominant_pos``
    maps each candidate gene_id to the integer position (within its
    ``gene_groups[gene_id]`` list) of the dominant transcript — fed to
    the permutation null so its multinomial draws use the same dominant
    index as the observed correlation.
    """
    if representation == "dominant_fraction":
        if cached_layer is not None:
            if cached_layer not in gene_ad.layers:
                raise ValidationError(
                    f"coordinated_splicing: cached layer {cached_layer!r} "
                    "not found in gene.layers."
                )
            arr = np.asarray(gene_ad.layers[cached_layer], dtype=np.float64)
            df_all = pd.DataFrame(arr, index=gene_ad.obs_names, columns=gene_ad.var_names)
            cand_cols = [g for g in candidates if g in df_all.columns]
            df = df_all.loc[:, cand_cols]
        else:
            dom_tx = dominant_tx_per_gene(
                tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
            )
            df = dominant_fraction_matrix(
                tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
                dominant_tx=dom_tx, min_total_count=min_total_count,
                genes=[g for g in candidates if g in dom_tx.index],
            )
        # dominant_pos for permutation null
        dom_tx2 = dominant_tx_per_gene(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        )
        dominant_pos = {
            g: int(dom_tx2.loc[g, "dominant_tx_pos"])
            for g in df.columns if g in dom_tx2.index
        }
        return df, dominant_pos
    if representation == "proportion":
        # Per-gene proportion already lives in tx.layers['proportion'];
        # we collapse it to one column per gene by taking the dominant tx.
        from sclr._stats._topology import _get_layer
        prop = _get_layer(tx_ad, "proportion")
        dom_tx = dominant_tx_per_gene(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        )
        cells = tx_ad.obs_names.to_numpy()
        n_cells = len(cells)
        cand = [g for g in candidates if g in dom_tx.index]
        out = np.full((n_cells, len(cand)), np.nan, dtype=np.float64)
        for col, gene_id in enumerate(cand):
            idx = gene_groups[gene_id]
            dom_pos = int(dom_tx.loc[gene_id, "dominant_tx_pos"])
            out[:, col] = prop[:, idx[dom_pos]]
        df = pd.DataFrame(out, index=cells, columns=cand)
        dominant_pos = {
            g: int(dom_tx.loc[g, "dominant_tx_pos"]) for g in cand
        }
        return df, dominant_pos
    raise ValidationError(
        f"coordinated_splicing: representation={representation!r} not "
        f"supported for on='transcript'."
    )


def _build_feature_matrix_event(
    event_ad, *, representation: str, candidates: Sequence[str],
) -> pd.DataFrame:
    """Build (cells × candidate events) PSI matrix for event mode."""
    if representation != "psi":
        raise ValidationError(
            "coordinated_splicing: only representation='psi' is supported "
            "for on='event'."
        )
    X = event_ad.X
    arr = X.toarray() if sp.issparse(X) else np.asarray(X)
    df_all = pd.DataFrame(
        np.asarray(arr, dtype=np.float64),
        index=event_ad.obs_names, columns=event_ad.var_names,
    )
    return df_all.loc[:, [c for c in candidates if c in df_all.columns]]


def _build_feature_matrix_junction(
    jc_ad, *, representation: str, candidates: Sequence[str],
) -> pd.DataFrame:
    """Build (cells × candidate junctions) matrix from clr/proportion layer."""
    if representation == "clr":
        layer = "clr"
    elif representation == "proportion":
        layer = "proportion"
    else:
        raise ValidationError(
            "coordinated_splicing: representation must be 'clr' or "
            "'proportion' for on='junction'."
        )
    if layer not in jc_ad.layers:
        raise ValidationError(
            f"coordinated_splicing: junction modality lacks "
            f"layers[{layer!r}]; run pp.normalize_{layer.split('_')[0]} first."
        )
    arr = jc_ad.layers[layer]
    arr = arr.toarray() if sp.issparse(arr) else np.asarray(arr)
    df_all = pd.DataFrame(
        np.asarray(arr, dtype=np.float64),
        index=jc_ad.obs_names, columns=jc_ad.var_names,
    )
    return df_all.loc[:, [c for c in candidates if c in df_all.columns]]


def coordinated_splicing(
    ldata: LongData,
    *,
    on: Literal["transcript", "event", "junction"] = "transcript",
    representation: Literal[
        "dominant_fraction", "proportion", "psi", "clr"
    ] = "dominant_fraction",
    groupby: Optional[str] = None,
    method: Literal["spearman_multinomial_perm"] = "spearman_multinomial_perm",
    candidate_source: Literal["splicing_variability", "all", "list"] = "splicing_variability",
    candidate_key: str = "splicing_variability",
    candidates: Optional[Sequence[str]] = None,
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
    detect_modules: Union[bool, Literal["auto"]] = "auto",
    leiden_resolution: float = 1.0,
    key_added: str = "coordinated_splicing",
    copy: bool = False,
) -> Optional[LongData]:
    """Detect coordinated splicing across features.

    Parameters
    ----------
    on
        Feature modality. ``"transcript"`` (default) summarises each gene
        by its dominant-tx fraction; ``"event"`` correlates per-event PSI;
        ``"junction"`` correlates per-junction CLR / proportion.
    representation
        How the per-cell feature value is computed. See the module-level
        mode table.
    groupby
        Optional per-cell cluster column resolved via
        :func:`sclr._resolvers.resolve_obs_groups`. When provided, the
        permutation null is cluster-aware (per-cluster p-vectors instead
        of one global p_hat).
    method
        Currently only ``"spearman_multinomial_perm"`` is implemented.
    candidate_source
        - ``"splicing_variability"``: read candidates from
          ``ldata.gene.uns[candidate_key]['tables']['feature_classification']``
          (transcript mode) and rank by ``rho_max`` desc.
        - ``"all"``: every feature in the relevant modality.
        - ``"list"``: use the explicit ``candidates`` argument.
    max_candidate_features, min_shared_cells, n_perms, z_threshold,
    p_threshold
        Default ``n_perms=1000`` and ``p_threshold=0.01`` give a
        Clopper-Pearson upper bound that can safely fall below threshold
        when zero null draws are extreme.
    random_state
        Seed (int) or pre-built :class:`numpy.random.Generator`.
    counts_layer
        Source for transcript counts (transcript mode).
    cached_dominant_layer
        Optional cached cells × genes dominant-fraction layer name
        (transcript mode). Skips the transient recomputation. Must match
        ``pp.isoform_state(layer_added=...)``.
    build_network_table
        If True, write a long-form edges table and, when feature axis
        aligns to ``mod.var_names``, also a sparse ``mod.varp`` matrix.
    detect_modules
        - ``True``  ⇒ require :mod:`igraph` + :mod:`leidenalg`;
        - ``False`` ⇒ skip module detection;
        - ``"auto"``⇒ try; on missing extras, fall through with a warning
          (the ONLY try/except policy in the integration).
    leiden_resolution
        Forwarded to :func:`leidenalg.find_partition`.
    key_added, copy
        Standard scLR semantics.

    Returns
    -------
    LongData or None
        ``ldata`` if ``copy=True``, else ``None``.
    """
    if copy:
        ldata = ldata.copy()
    _supported_methods = {
        "spearman_multinomial_perm", "spearman", "pearson",
    }
    if method not in _supported_methods:
        raise NotImplementedError(
            f"coordinated_splicing: method={method!r} not implemented. "
            f"Supported: {sorted(_supported_methods)}."
        )
    # spearman_multinomial_perm only makes sense in transcript dominant-
    # fraction mode (the null model is built from per-cluster Multinomial
    # draws of isoform counts). For event/junction modes the value space
    # is continuous, so we run a cell-shuffle null instead and accept
    # method='spearman' or method='pearson' as the per-pair statistic.
    if on != TRANSCRIPT and method == "spearman_multinomial_perm":
        method = "spearman"

    # Resolve target modality + feature-axis modality
    if on == TRANSCRIPT:
        tx_ad = resolve_modality(ldata, TRANSCRIPT)
        gene_ad = resolve_modality(ldata, GENE)
        feature_modality = GENE
        gene_groups = resolve_gene_groups(tx_ad)
        feature_axis_index = pd.Index(gene_ad.var_names.astype(str))
    elif on == EVENT:
        event_ad = resolve_modality(ldata, EVENT)
        feature_modality = EVENT
        feature_axis_index = pd.Index(event_ad.var_names.astype(str))
        # event groups are not used for permutation null directly; gene grouping
        # via resolve_event_groups is informational.
    elif on == JUNCTION:
        jc_ad = resolve_modality(ldata, JUNCTION)
        feature_modality = JUNCTION
        feature_axis_index = pd.Index(jc_ad.var_names.astype(str))
    else:
        raise ValidationError(
            f"coordinated_splicing: on={on!r} not supported."
        )

    rng = np.random.default_rng(random_state) if not isinstance(
        random_state, np.random.Generator
    ) else random_state

    # ------------------------------------------------------------------
    # Candidate selection
    # ------------------------------------------------------------------
    feature_modality_ad = ldata.mod[feature_modality]
    if candidate_source == "splicing_variability":
        if candidate_key not in feature_modality_ad.uns:
            raise ValidationError(
                f"coordinated_splicing: candidate_source='splicing_variability' "
                f"but {candidate_key!r} not in {feature_modality}.uns. "
                "Run sclr.tl.splicing_variability first or pass "
                "candidate_source='all'/'list'."
            )
        cl = feature_modality_ad.uns[candidate_key]["tables"]["feature_classification"]
        cand = select_candidate_features(
            cl, feature_axis=feature_axis_index,
            max_features=max_candidate_features,
        )
    elif candidate_source == "all":
        cand = list(feature_axis_index)[:max_candidate_features]
    elif candidate_source == "list":
        if candidates is None:
            raise ValidationError(
                "coordinated_splicing: candidate_source='list' requires candidates=..."
            )
        valid = set(feature_axis_index)
        cand = [str(g) for g in candidates if str(g) in valid][:max_candidate_features]
    else:
        raise ValidationError(
            f"coordinated_splicing: unknown candidate_source={candidate_source!r}."
        )

    if len(cand) < 3:
        warnings.warn(
            f"coordinated_splicing: only {len(cand)} candidate(s) — need ≥3 "
            "to score any pair. Returning empty result.",
            UserWarning,
            stacklevel=2,
        )
        _write_empty(
            feature_modality_ad, key_added, params={
                "on": on, "representation": representation, "groupby": groupby,
                "method": method, "candidate_source": candidate_source,
                "candidate_key": candidate_key,
                "max_candidate_features": max_candidate_features,
                "min_shared_cells": min_shared_cells, "n_perms": n_perms,
                "z_threshold": z_threshold, "p_threshold": p_threshold,
                "random_state": int(random_state) if isinstance(random_state, int) else None,
                "counts_layer": counts_layer,
                "cached_dominant_layer": cached_dominant_layer,
                "detect_modules": detect_modules,
                "leiden_resolution": leiden_resolution,
            },
            source_modality=on, feature_axis=feature_modality,
            n_candidates=len(cand),
        )
        return ldata if copy else None

    # ------------------------------------------------------------------
    # Build the feature matrix
    # ------------------------------------------------------------------
    if on == TRANSCRIPT:
        counts_X = resolve_counts_matrix(
            tx_ad, counts_layer, caller="coordinated_splicing",
            require_nonnegative_int=True,
        )
        feature_matrix, dominant_pos = _build_feature_matrix_transcript(
            tx_ad, counts_layer=counts_layer, representation=representation,
            candidates=cand, gene_groups=gene_groups,
            min_total_count=min_total_count,
            cached_layer=cached_dominant_layer, gene_ad=gene_ad,
        )
    elif on == EVENT:
        counts_X = None  # null is data-driven for event PSI
        feature_matrix = _build_feature_matrix_event(
            event_ad, representation=representation, candidates=cand,
        )
        gene_groups = {}
        dominant_pos = {}
    else:  # junction
        counts_X = None
        feature_matrix = _build_feature_matrix_junction(
            jc_ad, representation=representation, candidates=cand,
        )
        gene_groups = {}
        dominant_pos = {}

    # ------------------------------------------------------------------
    # Cluster labels (for cluster-aware null in transcript mode)
    # ------------------------------------------------------------------
    if groupby is None:
        cluster_labels = None
    else:
        cluster_labels = resolve_obs_groups(
            ldata, groupby, modality=on,
        )

    # ------------------------------------------------------------------
    # Score pairs — dispatch the null model on `on`
    # ------------------------------------------------------------------
    if on == TRANSCRIPT:
        # Cluster-aware Multinomial null: per-cell isoform counts are
        # redrawn from cluster-specific p-vectors. The right null for
        # dominant-tx-fraction features because the underlying data IS
        # multinomial.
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
        )
    else:
        # Cell-shuffle null: per-cluster row-shuffle of each feature
        # column. The right null for event-PSI and junction-CLR
        # coordination — values are continuous ratios, not counts.
        # The Pearson alternative is offered explicitly because event
        # PSI is bounded and Pearson behaves predictably; Spearman is
        # the conservative default.
        if method == "spearman_multinomial_perm":
            corr_method = "spearman"
        elif method == "pearson":
            corr_method = "pearson"
        elif method == "spearman":
            corr_method = "spearman"
        else:
            raise ValidationError(
                f"coordinated_splicing: method={method!r} not supported "
                f"for on={on!r}; use 'spearman' or 'pearson'."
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
            corr_method=corr_method,
        )

    # ------------------------------------------------------------------
    # Network + modules
    # ------------------------------------------------------------------
    network = build_network(scored)

    modules: dict[int, list[str]] = {}
    g2m: dict[str, int] = {}
    if detect_modules and network["nodes"]:
        if detect_modules == "auto":
            try:
                modules, g2m = detect_leiden_modules(
                    network, resolution=leiden_resolution,
                    random_state=int(random_state) if isinstance(random_state, int) else 0,
                )
            except ImportError as exc:
                warnings.warn(
                    "coordinated_splicing: Leiden module detection requires "
                    "the [coordination] extras (igraph + leidenalg) — "
                    f"falling through. Original error: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            # detect_modules=True ⇒ explicit opt-in; let ImportError propagate.
            modules, g2m = detect_leiden_modules(
                network, resolution=leiden_resolution,
                random_state=int(random_state) if isinstance(random_state, int) else 0,
            )

    module_stats, module_activity = summarize_modules(
        modules, feature_matrix=feature_matrix, cluster_labels=cluster_labels,
    )

    # ------------------------------------------------------------------
    # Assemble tables
    # ------------------------------------------------------------------
    candidate_df = pd.DataFrame(
        {"feature_id": list(feature_matrix.columns)}
    ).set_index("feature_id")
    candidate_df["candidate_rank"] = np.arange(1, len(candidate_df) + 1)

    edges_df = network["edges"] if isinstance(network["edges"], pd.DataFrame) else pd.DataFrame()
    if not edges_df.empty:
        edges_df = edges_df.copy()
    else:
        edges_df = pd.DataFrame(
            columns=["feature1", "feature2", "r_obs", "z_score", "weight", "sign"]
        )

    if modules:
        modules_df = pd.DataFrame(
            [
                {"module": mid, "feature_id": g}
                for mid, members in modules.items()
                for g in members
            ]
        )
    else:
        modules_df = pd.DataFrame(columns=["module", "feature_id"])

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
        "n_candidates": int(len(cand)),
        "n_scored_pairs": int(len(scored)),
        "n_significant_pairs": int(scored["significant"].sum()) if len(scored) else 0,
        "n_modules": int(len(modules)),
        "n_nodes_in_network": int(len(network["nodes"])),
        "cluster_aware_null": bool(cluster_labels is not None),
    }

    write_uns_payload(
        feature_modality_ad,
        key_added,
        params={
            "on": on, "representation": representation,
            "groupby": groupby, "method": method,
            "candidate_source": candidate_source,
            "candidate_key": candidate_key,
            "max_candidate_features": max_candidate_features,
            "min_shared_cells": min_shared_cells,
            "n_perms": n_perms, "z_threshold": z_threshold,
            "p_threshold": p_threshold,
            "random_state": int(random_state) if isinstance(random_state, int) else None,
            "counts_layer": counts_layer,
            "cached_dominant_layer": cached_dominant_layer,
            "detect_modules": detect_modules,
            "leiden_resolution": leiden_resolution,
        },
        tables=tables,
        source_modality=on,
        feature_axis=feature_modality,
        summary=summary,
    )

    # ------------------------------------------------------------------
    # Optional varp adjacency (only when nodes are a subset of var_names)
    # ------------------------------------------------------------------
    if build_network_table and not edges_df.empty:
        nodes = set(network["nodes"])
        var_set = set(feature_modality_ad.var_names.astype(str))
        if nodes.issubset(var_set):
            edge_table_to_varp(
                feature_modality_ad, edges=edges_df,
                key="coordinated_splicing_connectivities",
                feature_id_cols=("feature1", "feature2"),
                weight_col="weight",
            )

    return ldata if copy else None


def _write_empty(
    feature_modality_ad, key_added, *, params, source_modality, feature_axis,
    n_candidates,
):
    """Write a payload-shaped empty result so downstream tools can detect
    'I ran but found nothing'."""
    empty_scores = pd.DataFrame(columns=[
        "feature1", "feature2", "r_obs", "n_shared_cells",
        "z_score", "p_value_perm", "p_value_perm_upper",
        "n_null_more_extreme", "n_null_valid", "significant",
    ])
    write_uns_payload(
        feature_modality_ad, key_added, params=params,
        tables={
            "candidate_features": pd.DataFrame(
                columns=["candidate_rank"], index=pd.Index([], name="feature_id"),
            ),
            "scores": empty_scores,
            "edges": pd.DataFrame(columns=["feature1", "feature2", "r_obs", "z_score", "weight", "sign"]),
            "modules": pd.DataFrame(columns=["module", "feature_id"]),
            "module_stats": pd.DataFrame(columns=["n_features", "mean_activity", "std_across_clusters"], index=pd.Index([], name="module")),
            "module_activity": pd.DataFrame(),
        },
        source_modality=source_modality,
        feature_axis=feature_axis,
        summary={
            "n_candidates": int(n_candidates),
            "n_scored_pairs": 0,
            "n_significant_pairs": 0,
            "n_modules": 0,
            "n_nodes_in_network": 0,
            "empty_reason": "fewer_than_3_candidates" if n_candidates < 3 else "no_pairs",
        },
    )
