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
  5. Significance = ``|Z| > z_threshold`` AND BH-adjusted permutation
     p ``< p_threshold``, with BH run across every scored pair. The
     Clopper-Pearson 97.5% one-sided upper bound on the permutation p is
     reported next to it (``p_value_perm_upper``) as a Monte-Carlo error
     margin; it does not gate the call.
  6. Optional Leiden community detection via the ``[coordination]``
     extras — call-time import that raises when they are missing, so a
     result can never read as "no modules in the data" because a
     dependency was absent.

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


__all__ = ["coordinated_splicing"]

VARP_KEY = "coordinated_splicing_connectivities"
_EMPTY_EDGE_COLS = ["feature1", "feature2", "r_obs", "z_score", "weight", "sign"]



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
    if representation not in ("dominant_fraction", "proportion"):
        raise ValueError(
            f"coordinated_splicing: representation={representation!r} not "
            "supported for on='transcript'; use 'dominant_fraction' or "
            "'proportion'."
        )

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
            df = dense_subframe(
                gene_ad, gene_ad.layers[cached_layer], candidates,
            )
    else:
        # Per-gene proportions already live in tx.layers['proportion'];
        # collapse to one column per gene by taking the dominant tx.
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

    dominant_pos = {
        g: int(dom_tx.loc[g, "dominant_tx_pos"])
        for g in df.columns if g in dom_tx.index
    }
    return df, dominant_pos


def _build_feature_matrix_event(
    event_ad, *, representation: str, candidates: Sequence[str],
) -> pd.DataFrame:
    """Build (cells × candidate events) PSI matrix for event mode."""
    if representation != "psi":
        raise ValueError(
            "coordinated_splicing: only representation='psi' is supported "
            "for on='event'."
        )
    return dense_subframe(event_ad, event_ad.X, candidates)


def _build_feature_matrix_junction(
    jc_ad, *, representation: str, candidates: Sequence[str],
) -> pd.DataFrame:
    """Build (cells × candidate junctions) matrix from clr/proportion layer."""
    if representation not in ("clr", "proportion"):
        raise ValueError(
            "coordinated_splicing: representation must be 'clr' or "
            "'proportion' for on='junction'."
        )
    if representation not in jc_ad.layers:
        raise ValueError(
            f"coordinated_splicing: junction modality lacks "
            f"layers[{representation!r}]; run pp.normalize_{representation} "
            "first."
        )
    return dense_subframe(jc_ad, jc_ad.layers[representation], candidates)


def coordinated_splicing(
    ldata: LongData,
    *,
    on: Literal["transcript", "event", "junction"] = "transcript",
    representation: Literal[
        "dominant_fraction", "proportion", "psi", "clr"
    ] = "dominant_fraction",
    groupby: Optional[str] = None,
    method: Literal[
        "spearman_multinomial_perm", "spearman", "pearson"
    ] = "spearman_multinomial_perm",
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
    ldata
        Target container with a ``transcript`` modality and
        ``tx.var['gene_id']``.
    on
        Feature modality. ``"transcript"`` (default) summarises each gene
        by its dominant-tx fraction; ``"event"`` correlates per-event PSI;
        ``"junction"`` correlates per-junction CLR / proportion.
    representation
        How the per-cell feature value is computed:
        ``"dominant_fraction"`` / ``"proportion"`` for ``on="transcript"``,
        ``"psi"`` for ``on="event"``, ``"clr"`` / ``"proportion"`` for
        ``on="junction"``.
    groupby
        Optional per-cell cluster column resolved via
        :func:`sclr._resolvers.resolve_obs_groups`. When provided, the
        permutation null is cluster-aware (per-cluster p-vectors instead
        of one global p_hat).
    method
        Per-pair statistic and null model, constrained by ``on``:

        - ``on="transcript"`` accepts only
          ``"spearman_multinomial_perm"`` — the null redraws per-cell
          isoform counts from per-cluster Multinomial p-vectors, which
          needs the count matrix behind the dominant-tx fraction.
        - ``on="event"`` / ``on="junction"`` accept ``"spearman"``
          (default, conservative) or ``"pearson"``, both against a
          per-cluster cell-shuffle null. These values are bounded
          continuous ratios, not counts, so the Multinomial null does not
          apply; the default ``"spearman_multinomial_perm"`` is therefore
          rewritten to ``"spearman"`` and recorded that way in ``params``.
    candidate_source
        - ``"splicing_variability"``: read candidates from
          ``ldata.mod["gene"].uns[candidate_key]['tables']['feature_classification']``
          (transcript mode) and rank by ``rho_max`` desc.
        - ``"all"``: every feature in the relevant modality.
        - ``"list"``: use the explicit ``candidates`` argument.
    candidate_key
        ``uns`` key holding that classification table. Only consulted
        by ``candidate_source="splicing_variability"``, and it raises if
        the key is absent rather than silently falling back to "all".
    candidates
        Explicit feature list, used by ``candidate_source="list"``.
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
    counts_layer
        Source for transcript counts (transcript mode).
    cached_dominant_layer
        Optional cached cells × genes dominant-fraction layer name
        (transcript mode). Skips the transient recomputation. Must match
        ``pp.isoform_state(layer_added=...)``.
    build_network_table
        Whether to write the sparse adjacency to
        ``mod.varp['coordinated_splicing_connectivities']``. The
        long-form ``edges`` table is written either way.
    detect_modules
        ``True`` / ``"auto"`` (equivalent) run Leiden community detection
        whenever the significance network has at least one edge; ``False``
        skips it. When detection runs, :mod:`igraph` and :mod:`leidenalg`
        are imported and a missing one raises :class:`ImportError` naming
        the ``[coordination]`` extra — an absent dependency is never
        reported as "no modules found".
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
    The payload lands on the **feature-axis** modality — ``gene`` for
    ``on="transcript"``, otherwise the source modality itself — at
    ``uns[key_added]``, with tables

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

    When every node is in ``mod.var_names`` the adjacency also goes to
    ``mod.varp['coordinated_splicing_connectivities']``.

    Coordination here is **correlation between feature pairs across
    cells**. It does not imply a shared regulator, a direct interaction,
    or any causal relation; co-varying dominant-isoform usage is equally
    consistent with a shared upstream cell state.
    """
    if copy:
        ldata = ldata.copy()
    if detect_modules not in (True, False, "auto"):
        raise ValueError(
            f"coordinated_splicing: detect_modules={detect_modules!r} not "
            "understood; expected True, False or 'auto'."
        )
    if on == "transcript":
        if method != "spearman_multinomial_perm":
            raise ValueError(
                f"coordinated_splicing: method={method!r} is not available "
                "for on='transcript'. The Multinomial null is Spearman-only; "
                "use method='spearman_multinomial_perm', or switch to "
                "on='event'/'junction' for the cell-shuffle nulls."
            )
    elif method == "spearman_multinomial_perm":
        method = "spearman"
    elif method not in ("spearman", "pearson"):
        raise ValueError(
            f"coordinated_splicing: method={method!r} not supported for "
            f"on={on!r}; use 'spearman' or 'pearson'."
        )

    # Resolve target modality + feature-axis modality
    if on == "transcript":
        tx_ad = resolve_modality(ldata, "transcript")
        gene_ad = resolve_modality(ldata, "gene")
        feature_modality = "gene"
        gene_groups = resolve_gene_groups(tx_ad)
        feature_axis_index = pd.Index(gene_ad.var_names.astype(str))
    elif on == "event":
        event_ad = resolve_modality(ldata, "event")
        feature_modality = "event"
        feature_axis_index = pd.Index(event_ad.var_names.astype(str))
    elif on == "junction":
        jc_ad = resolve_modality(ldata, "junction")
        feature_modality = "junction"
        feature_axis_index = pd.Index(jc_ad.var_names.astype(str))
    else:
        raise ValueError(
            f"coordinated_splicing: on={on!r} not supported."
        )

    if isinstance(random_state, np.random.Generator):
        rng, seed_int, recorded_seed = random_state, 0, None
    else:
        rng = np.random.default_rng(random_state)
        seed_int = recorded_seed = int(random_state)

    # Single source of truth — the empty and the full payload must not
    # be able to drift apart. Never pass locals(): that would serialize
    # the AnnData and the count matrix into uns.
    params = {
        "on": on, "representation": representation, "groupby": groupby,
        "method": method, "candidate_source": candidate_source,
        "candidate_key": candidate_key,
        "max_candidate_features": max_candidate_features,
        "min_shared_cells": min_shared_cells,
        "min_total_count": min_total_count,
        "n_perms": n_perms, "z_threshold": z_threshold,
        "p_threshold": p_threshold, "random_state": recorded_seed,
        "counts_layer": counts_layer,
        "cached_dominant_layer": cached_dominant_layer,
        "build_network_table": build_network_table,
        "detect_modules": detect_modules,
        "leiden_resolution": leiden_resolution,
    }

    # ------------------------------------------------------------------
    # Candidate selection
    # ------------------------------------------------------------------
    feature_modality_ad = ldata.mod[feature_modality]
    if candidate_source == "splicing_variability":
        if candidate_key not in feature_modality_ad.uns:
            raise ValueError(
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
            raise ValueError(
                "coordinated_splicing: candidate_source='list' requires candidates=..."
            )
        valid = set(feature_axis_index)
        cand = [str(g) for g in candidates if str(g) in valid][:max_candidate_features]
    else:
        raise ValueError(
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
            feature_modality_ad, key_added, params=params,
            source_modality=on, feature_axis=feature_modality,
            n_candidates=len(cand),
        )
        return ldata if copy else None

    # ------------------------------------------------------------------
    # Build the feature matrix
    # ------------------------------------------------------------------
    if on == "transcript":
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
    elif on == "event":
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
    if on == "transcript":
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
        )

    # ------------------------------------------------------------------
    # Network + modules
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Assemble tables
    # ------------------------------------------------------------------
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
        params=params,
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
                feature_modality_ad, edges=edges_df, key=VARP_KEY,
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
    write_uns_payload(
        feature_modality_ad, key_added, params=params,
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
