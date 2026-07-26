"""RBP-target association (NOT causal driver inference).

Four target modes:

- ``target='module'``               correlate RBP expression with the
  activity of each coordination module produced by
  :func:`sclr.tl.coordinated_splicing`.
- ``target='feature'``              correlate RBP expression with the
  per-cell dominant-tx fraction of an explicit gene list.
- ``target='event'``                correlate RBP expression with the
  per-cell PSI (ψ) of each splicing event in ``mod["event"]`` —
  directly asks "which RBP's expression is associated with this
  exon's inclusion level?" at exon resolution.
- ``target='differential_feature'`` per-(target, RBP) condition-
  stratified Spearman comparison (r_a vs r_b + delta).

Naming firewall
---------------
The function name and every output column use ``association`` /
``correlation`` / ``delta_*`` language. The words ``driver``,
``regulator``, ``causal`` are deliberately absent. Future
evidence-aware methods (binding-data fusion, perturbation overlays)
will use names like ``rbp_evidence_score`` — those are out of scope
here.

Storage
-------
Result lives at ``ldata.uns[key_added]`` (top-level on the LongData,
not inside any modality) because the tool combines transcript-derived
target features with gene_sr/gene expression of RBP candidates. The
single table is ``tables["per_target_rbp"]``, keyed by
``(target_id, rbp)``.

Untested is not un-associated
-----------------------------
An RBP symbol absent from ``mod[expression_modality].var_names``, a
requested ``target_features`` id with no dominant-tx fraction, and a
module whose member genes are all uncovered each produce **no row** in
the result. Every one of those drops raises a :class:`UserWarning`
naming the count and examples, and ``params`` records
``n_rbps_resolved`` vs ``n_rbps_in_expression``, so a missing pair can
always be told apart from a tested-but-null one.
"""

from __future__ import annotations

import warnings
from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._resolvers import (
    resolve_gene_groups,
    resolve_modality,
    resolve_obs_groups,
    resolve_rbp_list,
    write_uns_payload,
)
from sclr._stats._testing import bh_fdr
from sclr._stats._association import (
    rbp_differential_correlation,
    rbp_target_correlation,
)
from sclr._stats._usage import dominant_fraction_matrix, dominant_tx_per_gene
from lrdata import LongData


__all__ = ["rbp_association"]


def _warn_unmatched(kind: str, requested: Sequence[str], found: Sequence[str],
                    where: str) -> None:
    """Report requested ids that did not match, so drops are never silent.

    A gene symbol that misses ``var_names`` produces no row at all in
    the result table, which is indistinguishable from "tested, no
    association" unless we say so.
    """
    found_set = set(found)
    missing = [g for g in requested if g not in found_set]
    if not missing:
        return
    warnings.warn(
        f"rbp_association: {len(missing)}/{len(requested)} {kind} not found "
        f"in {where} and therefore not tested (e.g. {missing[:8]!r}). This is "
        "usually a symbol/id convention mismatch (HGNC symbol vs Ensembl id, "
        "or human vs mouse casing).",
        UserWarning,
        stacklevel=3,
    )


def _expression_matrix(
    ldata: LongData,
    *,
    expression_modality: str,
    rbp_genes: list[str],
    layer: Optional[str],
) -> pd.DataFrame:
    """Pull a (cells × rbps_available) expression DataFrame.

    `layer=None` reads ``.X``; a string reads ``.layers[layer]``. RBP
    gene names not present in ``mod[expression_modality].var_names``
    are dropped with a :class:`UserWarning` naming the count and a
    sample of the misses; the function returns the available subset.
    """
    ad = resolve_modality(ldata, expression_modality)
    if not ad.var_names.is_unique:
        raise ValueError(
            f"rbp_association: mod[{expression_modality!r}].var_names contains "
            "duplicates, so an RBP symbol cannot be resolved to one column. "
            "Deduplicate first (e.g. `ad.var_names_make_unique()`)."
        )
    var_names = set(ad.var_names)
    avail = [g for g in rbp_genes if g in var_names]
    _warn_unmatched("RBP gene symbol(s)", rbp_genes, avail,
                    f"mod[{expression_modality!r}].var_names")
    if not avail:
        return pd.DataFrame(index=ad.obs_names)
    if layer is None:
        X = ad.X
    else:
        if layer not in ad.layers:
            raise ValueError(
                f"rbp_association: expression_layer={layer!r} not in "
                f"{expression_modality}.layers (have "
                f"{sorted(ad.layers.keys())})."
            )
        X = ad.layers[layer]
    cols = ad.var.index.get_indexer(avail)
    if sp.issparse(X):
        Xv = X[:, cols].toarray().astype(np.float64, copy=False)
    else:
        Xv = np.asarray(X)[:, cols].astype(np.float64)
    return pd.DataFrame(Xv, index=ad.obs_names, columns=avail)


def _module_activity_matrix(
    ldata: LongData,
    *,
    target_key: str,
    feature_modality: str = "gene",
    counts_layer: Optional[str] = None,
    cached_dominant_layer: Optional[str] = None,
) -> pd.DataFrame:
    """Per-cell mean dominant-tx fraction over each module's member genes.

    Reads modules from ``ldata.mod["gene"].uns[target_key]["tables"]["modules"]``
    (long-form: module, feature_id) and the dominant-fraction matrix
    from either the cached gene layer or recomputed transiently from
    transcript counts. Columns are named ``module_<id>``, matching
    ``coordinated_splicing``'s own ``module_activity`` table. Modules
    whose members all lack a dominant-tx fraction are reported via a
    :class:`UserWarning` rather than dropped in silence.
    """
    mod_ad = resolve_modality(ldata, feature_modality)
    if target_key not in mod_ad.uns:
        raise ValueError(
            f"rbp_association: target='module' but {target_key!r} not "
            f"in {feature_modality}.uns. Run sclr.tl.coordinated_splicing first."
        )
    payload = mod_ad.uns[target_key]
    modules_df = payload["tables"].get("modules", pd.DataFrame())
    if modules_df.empty:
        return pd.DataFrame(index=mod_ad.obs_names)

    if cached_dominant_layer is not None and cached_dominant_layer in mod_ad.layers:
        arr = np.asarray(mod_ad.layers[cached_dominant_layer], dtype=np.float64)
        dfm = pd.DataFrame(arr, index=mod_ad.obs_names, columns=mod_ad.var_names)
    else:
        tx_ad = resolve_modality(ldata, "transcript")
        gene_groups = resolve_gene_groups(tx_ad)
        dom = dominant_tx_per_gene(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        )
        dfm = dominant_fraction_matrix(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
            dominant_tx=dom, min_total_count=3,
            genes=list(mod_ad.var_names),
        )

    known = set(dfm.columns)
    out_cols: dict[str, pd.Series] = {}
    dropped: list[int] = []
    for mid, sub in modules_df.groupby("module"):
        members = [g for g in sub["feature_id"] if g in known]
        if not members:
            dropped.append(mid)
            continue
        out_cols[f"module_{int(mid)}"] = dfm[members].mean(axis=1, skipna=True)
    if dropped:
        warnings.warn(
            f"rbp_association: {len(dropped)} module(s) {dropped!r} have no "
            "member gene with a dominant-tx fraction and were not tested. "
            "Their absence from the result table is a coverage gap, not a "
            "lack of association.",
            UserWarning,
            stacklevel=3,
        )
    if not out_cols:
        return pd.DataFrame(index=mod_ad.obs_names)
    return pd.DataFrame(out_cols)


def _feature_usage_matrix(
    ldata: LongData,
    *,
    feature_ids: Sequence[str],
    counts_layer: Optional[str] = None,
    cached_dominant_layer: Optional[str] = None,
) -> pd.DataFrame:
    """Per-cell dominant-tx fraction for an explicit list of gene_ids.

    Requested ids with no dominant-tx fraction are reported via a
    :class:`UserWarning` rather than dropped in silence.
    """
    gene_ad = resolve_modality(ldata, "gene")
    if cached_dominant_layer is not None and cached_dominant_layer in gene_ad.layers:
        arr = np.asarray(gene_ad.layers[cached_dominant_layer], dtype=np.float64)
        dfm = pd.DataFrame(arr, index=gene_ad.obs_names, columns=gene_ad.var_names)
        avail = [g for g in feature_ids if g in dfm.columns]
        _warn_unmatched("target feature(s)", feature_ids, avail,
                        f"gene.layers[{cached_dominant_layer!r}] columns")
        return dfm.loc[:, avail]
    tx_ad = resolve_modality(ldata, "transcript")
    gene_groups = resolve_gene_groups(tx_ad)
    dom = dominant_tx_per_gene(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
    )
    avail = [g for g in feature_ids if g in dom.index]
    _warn_unmatched("target feature(s)", feature_ids, avail,
                    "the transcript-derived dominant-tx table")
    return dominant_fraction_matrix(
        tx_ad, counts_layer=counts_layer, gene_groups=gene_groups,
        dominant_tx=dom, min_total_count=3, genes=avail,
    )


def _event_psi_matrix(
    ldata: LongData,
) -> pd.DataFrame:
    """Per-cell PSI (ψ) matrix from ``mod["event"]``.

    Returns a ``cells × events`` DataFrame with the ψ values in
    ``.X``.  NaN entries (under-coverage) are preserved — the
    downstream correlation helper drops them per-pair.
    """
    event_ad = resolve_modality(ldata, "event")
    if event_ad.n_vars == 0:
        return pd.DataFrame(index=event_ad.obs_names)
    X = event_ad.X
    if sp.issparse(X):
        arr = X.toarray().astype(np.float64, copy=False)
    else:
        arr = np.asarray(X, dtype=np.float64)
    return pd.DataFrame(arr, index=event_ad.obs_names,
                        columns=event_ad.var_names.astype(str))


def rbp_association(
    ldata: LongData,
    *,
    target: Literal["module", "feature", "differential_feature", "event"] = "module",
    target_key: Optional[str] = None,
    target_features: Optional[Sequence[str]] = None,
    expression_modality: str = "gene",
    expression_layer: Optional[str] = None,
    rbp_list: Union[str, Sequence[str]] = "curated_splicing_human",
    groupby: Optional[str] = None,
    condition: Optional[str] = None,
    group_a: Optional[str] = None,
    group_b: Optional[str] = None,
    method: Literal["spearman_fisher_z"] = "spearman_fisher_z",
    counts_layer: Optional[str] = None,
    cached_dominant_layer: Optional[str] = None,
    min_cells_per_group: int = 20,
    fdr_threshold: float = 0.05,
    key_added: str = "rbp_association",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-(target, RBP) Spearman association (NOT a causal claim).

    A significant row means the RBP's expression co-varies with the
    target's splicing readout across cells. It does **not** mean the
    RBP regulates, binds, or causes that splicing change: the two could
    share an upstream driver, or track the same cell-state gradient.
    Column names are deliberately correlational
    (``spearman_r`` / ``r_diff`` / ``delta_expr``).

    Parameters
    ----------
    ldata
        Target container with a ``gene`` modality holding the RBP
        expression.
    target
        - ``"module"`` — correlate each coordination-module activity
          with every RBP. Requires ``target_key`` pointing at a
          ``coordinated_splicing`` result (default
          ``"coordinated_splicing"``).
        - ``"feature"`` — correlate per-gene dominant-tx fraction
          with every RBP. Requires ``target_features``.
        - ``"event"`` — correlate per-event PSI (ψ) from
          ``mod["event"]`` with every RBP.  Works at exon resolution —
          no additional parameters required beyond a populated event
          modality.
        - ``"differential_feature"`` — per-(target, RBP) condition
          stratified correlation comparison; requires ``condition``,
          ``group_a``, ``group_b``, and ``target_features``.
    target_key, target_features
        See ``target``.
    expression_modality
        Where RBP expression is read (``"gene"`` for the long-read
        gene matrix or ``"gene_sr"`` for the paired short-read matrix
        when available).
    expression_layer
        Layer name on the expression modality (``None`` = ``.X``).
        Recommended: ``"log1p"`` for compositional smoothness.
    rbp_list
        Built-in list name (see :data:`sclr.resources.BUILTIN_RBP_LISTS`)
        or an explicit list of gene symbols. Symbols absent from
        ``mod[expression_modality].var_names`` are reported via a
        :class:`UserWarning` and excluded — they never appear in the
        result table, so "absent" means "not tested", not "not
        associated".
    groupby
        Optional per-cell cluster column for Fisher-Z aggregation in
        ``target ∈ {"module", "feature", "event"}`` mode.
    condition, group_a, group_b
        Required for ``target='differential_feature'``.
    method
        Currently only ``"spearman_fisher_z"``; anything else raises
        :class:`NotImplementedError`.
    counts_layer
        Transcript-modality count layer used to recompute dominant-tx
        fractions (``None`` = ``.X``). Ignored for ``target='event'``.
    cached_dominant_layer
        Name of a pre-computed ``gene.layers`` dominant-fraction matrix
        (e.g. from ``pp.isoform_state(layer_added=...)``) to reuse
        instead of recomputing. Ignored for ``target='event'``.
    min_cells_per_group, fdr_threshold
        Per-cluster cell count floor and BH-FDR threshold.
    key_added, copy
        Standard scLR semantics.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.

    Notes
    -----
    The payload is written to ``ldata.uns[key_added]`` — **top-level on
    the LongData**, not inside a modality, because the tool joins
    transcript-derived targets with gene expression. It holds one table,
    ``tables["per_target_rbp"]``, keyed by ``(target_id, rbp)``:

    - ``target ∈ {"module", "feature", "event"}`` —
      ``target_id, target_type, target_modality, rbp, spearman_r,
      p_value, n_cells, n_groups_used, expression_modality``
      plus ``p_adj`` and ``significant`` (``p_adj < fdr_threshold``).
    - ``target="differential_feature"`` —
      ``target_id, target_type, target_modality, rbp, r_a, r_b, r_diff,
      p_a, p_b, screen_p, n_a, n_b, mean_expr_a, mean_expr_b,
      delta_expr, wilcoxon_pvalue, expression_modality`` plus ``p_adj``
      (BH over ``screen_p``) and ``significant``
      (``p_adj < fdr_threshold`` **and** ``|r_diff| > 0.1``).

    ``summary`` carries ``n_associations``, ``n_significant`` and
    ``n_rbps_used``; ``params`` additionally records
    ``n_rbps_resolved`` vs ``n_rbps_in_expression`` so the size of the
    symbol-matching loss is always recoverable from the result.
    """
    if copy:
        ldata = ldata.copy()
    if method != "spearman_fisher_z":
        raise NotImplementedError(
            f"rbp_association: method={method!r} not implemented; only "
            "'spearman_fisher_z' is available."
        )

    rbp_genes = resolve_rbp_list(rbp_list)
    expr = _expression_matrix(
        ldata, expression_modality=expression_modality,
        rbp_genes=rbp_genes, layer=expression_layer,
    )
    if expr.empty:
        raise ValueError(
            "rbp_association: no requested RBP gene symbol is present in "
            f"mod[{expression_modality!r}].var_names. Pass a different "
            "expression_modality or a list compatible with your panel."
        )

    cluster_labels = (
        resolve_obs_groups(ldata, groupby, modality="gene")
        if groupby is not None else None
    )

    if target == "module":
        if target_key is None:
            target_key = "coordinated_splicing"
        target_matrix = _module_activity_matrix(
            ldata, target_key=target_key,
            counts_layer=counts_layer,
            cached_dominant_layer=cached_dominant_layer,
        )
        if target_matrix.empty:
            raise ValueError(
                "rbp_association: target='module' but no module activity "
                f"found in gene.uns[{target_key!r}]. Run "
                "sclr.tl.coordinated_splicing with detect_modules=True."
            )
        res = rbp_target_correlation(
            target_matrix=target_matrix,
            expression_matrix=expr,
            cluster_labels=cluster_labels,
            min_cells_per_group=min_cells_per_group,
            target_type="module",
            target_modality="gene",
            expression_modality=expression_modality,
        )
    elif target == "feature":
        if target_features is None:
            raise ValueError(
                "rbp_association: target='feature' requires target_features=..."
            )
        target_matrix = _feature_usage_matrix(
            ldata, feature_ids=target_features,
            counts_layer=counts_layer,
            cached_dominant_layer=cached_dominant_layer,
        )
        if target_matrix.empty:
            raise ValueError(
                "rbp_association: no usable target features after dominant-"
                "fraction computation."
            )
        res = rbp_target_correlation(
            target_matrix=target_matrix,
            expression_matrix=expr,
            cluster_labels=cluster_labels,
            min_cells_per_group=min_cells_per_group,
            target_type="feature",
            target_modality="gene",
            expression_modality=expression_modality,
        )
    elif target == "event":
        target_matrix = _event_psi_matrix(ldata)
        if target_matrix.empty:
            raise ValueError(
                "rbp_association: target='event' but mod['event'] is empty."
            )
        res = rbp_target_correlation(
            target_matrix=target_matrix,
            expression_matrix=expr,
            cluster_labels=cluster_labels,
            min_cells_per_group=min_cells_per_group,
            target_type="event",
            target_modality="event",
            expression_modality=expression_modality,
        )
    elif target == "differential_feature":
        missing_args = [
            name for name, value in (
                ("condition", condition), ("group_a", group_a),
                ("group_b", group_b), ("target_features", target_features),
            ) if value is None
        ]
        if missing_args or not len(target_features or ()):
            raise ValueError(
                "rbp_association: target='differential_feature' requires "
                "condition=, group_a=, group_b=, target_features= "
                f"(missing/empty: {missing_args or ['target_features']})."
            )
        target_matrix = _feature_usage_matrix(
            ldata, feature_ids=target_features,
            counts_layer=counts_layer,
            cached_dominant_layer=cached_dominant_layer,
        )
        if target_matrix.empty:
            raise ValueError(
                "rbp_association: no usable target features after dominant-"
                "fraction computation."
            )
        cond_series = resolve_obs_groups(ldata, condition, modality="gene")
        res = rbp_differential_correlation(
            target_matrix=target_matrix,
            expression_matrix=expr,
            condition_labels=cond_series,
            group_a=str(group_a), group_b=str(group_b),
            min_cells_per_group=min_cells_per_group,
            target_type="differential_feature",
            target_modality="gene",
            expression_modality=expression_modality,
        )
    else:
        raise ValueError(
            f"rbp_association: unknown target={target!r}."
        )

    if not res.empty:
        # "module"/"feature"/"event" report `p_value`;
        # "differential_feature" reports `screen_p` = min(p_a, p_b).
        pcol = "p_value" if "p_value" in res.columns else "screen_p"
        res["p_adj"] = bh_fdr(res[pcol].to_numpy())
        if target == "differential_feature":
            res["significant"] = (
                (res["p_adj"] < fdr_threshold) & (res["r_diff"].abs() > 0.1)
            ).fillna(False)
        else:
            res["significant"] = (res["p_adj"] < fdr_threshold).fillna(False)

    write_uns_payload(
        ldata,
        key_added,
        params={
            "target": target,
            "target_key": target_key,
            "expression_modality": expression_modality,
            "expression_layer": expression_layer,
            "rbp_list": rbp_list if isinstance(rbp_list, str) else "<custom_list>",
            "n_rbps_resolved": int(len(rbp_genes)),
            "n_rbps_in_expression": int(expr.shape[1]),
            "groupby": groupby,
            "condition": condition,
            "group_a": group_a, "group_b": group_b,
            "method": method,
            "counts_layer": counts_layer,
            "cached_dominant_layer": cached_dominant_layer,
            "min_cells_per_group": min_cells_per_group,
            "fdr_threshold": fdr_threshold,
        },
        # An empty result still needs a stable ID for write_uns_payload;
        # keep the real column schema when the helper produced one.
        tables={"per_target_rbp": res if len(res.columns) else pd.DataFrame(
            columns=["target_id", "rbp"]
        )},
        source_modality=expression_modality,
        feature_axis="rbp",
        summary={
            "n_associations": int(len(res)),
            "n_significant": int(res["significant"].sum()) if "significant" in res else 0,
            "n_rbps_used": int(expr.shape[1]),
        },
    )

    return ldata if copy else None
