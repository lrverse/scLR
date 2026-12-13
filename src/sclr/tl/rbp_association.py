"""Association between RBP expression and a splicing readout.

Every statistic here is a correlation across cells; it does not
establish that the RBP regulates, binds or causes the splicing change.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import pandas as pd
from lrdata import LongData

from sclr._resolvers import (
    dense_subframe,
    read_uns_payload,
    require_layer,
    resolve_gene_groups,
    resolve_obs_groups,
    resolve_rbp_list,
    write_uns_payload,
)
from sclr._stats._association import rbp_target_correlation
from sclr._stats._testing import bh_fdr
from sclr._stats._usage import dominant_fraction

__all__ = ["rbp_association"]


def rbp_association(  # noqa: PLR0913
    ldata: LongData,
    *,
    target: Literal["module", "feature", "event"] = "module",
    target_key: str = "coordinated_splicing",
    target_features: Sequence[str] | None = None,
    expression_modality: str = "gene",
    expression_layer: str | None = None,
    rbp_list: str | Sequence[str] = "curated_splicing_human",
    groupby: str | None = None,
    counts_layer: str | None = None,
    min_cells_per_group: int = 20,
    fdr_threshold: float = 0.05,
    key_added: str = "rbp_association",
    copy: bool = False,
) -> LongData | None:
    """Spearman association of RBP expression with a per-cell splicing readout.

    Parameters
    ----------
    ldata
        Container holding the RBP expression on ``mod[expression_modality]``.
    target
        ``"module"``: activity of each module of the
        :func:`tl.coordinated_splicing` result at
        ``mod['gene'].uns[target_key]``; ``"feature"``: dominant-transcript
        fraction of each gene in ``target_features``; ``"event"``: ψ of
        every event in ``mod['event']``.
    target_key, target_features
        See ``target``.
    expression_modality, expression_layer
        Where RBP expression is read (``"gene"`` or ``"gene_sr"``; a
        ``log1p`` layer is a good choice). ``None`` reads ``.X``.
    rbp_list
        Built-in list name (:data:`sclr.resources.BUILTIN_RBP_LISTS`) or
        gene symbols. Symbols absent from the expression modality are
        reported in a warning and not tested.
    groupby
        Cluster column; correlations are then computed per cluster and
        combined by Fisher-z.
    counts_layer
        Transcript count layer for the dominant fractions (``None`` reads ``.X``).
    min_cells_per_group, fdr_threshold
        Per-cluster cell floor for a pair, and the BH threshold of ``significant``.
    key_added, copy
        ``ldata.uns`` key of the result; return a modified copy.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes the
    container-level ``ldata.uns[key_added]`` with table ``per_target_rbp``:
    ``target_id``, ``rbp``, ``spearman_r``, ``p_value``, ``n_cells``,
    ``p_adj`` and ``significant``.
    """
    if copy:
        ldata = ldata.copy()
    rbp_genes = resolve_rbp_list(rbp_list)
    expr_ad = ldata.require(expression_modality)
    expr = dense_subframe(
        expr_ad, require_layer(expr_ad, expression_layer, modality=expression_modality), rbp_genes,
    )
    _warn_unmatched("RBP gene symbol(s)", rbp_genes, expr.columns, f"mod[{expression_modality!r}].var_names")
    if expr.shape[1] == 0:
        msg = f"no requested RBP symbol is in mod[{expression_modality!r}].var_names."
        raise ValueError(msg)
    cluster_labels = None if groupby is None else resolve_obs_groups(ldata, groupby)

    if target == "module":
        target_matrix = _module_activity(ldata, target_key, counts_layer)
    elif target == "feature":
        if not target_features:
            msg = "target='feature' needs target_features=."
            raise ValueError(msg)
        target_matrix = _feature_usage(ldata, target_features, counts_layer)
    elif target == "event":
        event_ad = ldata.require("event")
        target_matrix = dense_subframe(event_ad, event_ad.X, event_ad.var_names)
    else:
        msg = f"target={target!r}; expected 'module', 'feature' or 'event'."
        raise ValueError(msg)
    if target_matrix.shape[1] == 0:
        msg = f"target={target!r} yields no column to test."
        raise ValueError(msg)

    res = rbp_target_correlation(
        target_matrix=target_matrix, expression_matrix=expr,
        cluster_labels=cluster_labels, min_cells_per_group=min_cells_per_group,
    )
    res["p_adj"] = bh_fdr(res["p_value"].to_numpy(dtype=float))
    res["significant"] = res["p_adj"] < fdr_threshold
    write_uns_payload(
        ldata, key_added,
        params={
            "target": target, "target_key": target_key,
            "expression_modality": expression_modality, "expression_layer": expression_layer,
            "rbp_list": rbp_list if isinstance(rbp_list, str) else "<custom_list>",
            "groupby": groupby, "counts_layer": counts_layer,
            "min_cells_per_group": min_cells_per_group, "fdr_threshold": fdr_threshold,
        },
        tables={"per_target_rbp": res},
        summary={
            "n_associations": len(res), "n_significant": int(res["significant"].sum()),
            "n_rbps_used": int(expr.shape[1]),
        },
    )
    return ldata if copy else None


def _warn_unmatched(kind: str, requested: Sequence[str], found, where: str) -> None:
    """Warn about requested ids that match nothing, since they produce no result row."""
    found = set(found)
    missing = [g for g in requested if g not in found]
    if missing:
        warnings.warn(
            f"{len(missing)}/{len(requested)} {kind} not found in {where} and not tested "
            f"(e.g. {missing[:8]!r}); check the symbol / id convention.",
            UserWarning, stacklevel=3,
        )


def _module_activity(ldata: LongData, target_key: str, counts_layer: str | None) -> pd.DataFrame:
    """Cells × ``module_<id>`` mean dominant-transcript fraction over each module's genes."""
    _, modules_df = read_uns_payload(ldata, target_key, modality="gene", table="modules", producer="sclr.tl.coordinated_splicing")
    if modules_df.empty:
        msg = f"mod['gene'].uns[{target_key!r}] holds no module; run tl.coordinated_splicing with detect_modules=True."
        raise ValueError(msg)
    tx_ad = ldata.require("transcript")
    _, dfm = dominant_fraction(
        tx_ad, counts_layer=counts_layer, gene_groups=resolve_gene_groups(tx_ad),
        genes=list(pd.unique(modules_df["feature_id"])),
    )
    members = modules_df.groupby("module")["feature_id"].apply(list)
    return pd.DataFrame({
        f"module_{int(m)}": dfm[[g for g in fs if g in dfm.columns]].mean(axis=1)
        for m, fs in members.items()
    })


def _feature_usage(ldata: LongData, feature_ids: Sequence[str], counts_layer: str | None) -> pd.DataFrame:
    """Cells × genes dominant-transcript fraction for ``feature_ids``."""
    tx_ad = ldata.require("transcript")
    _, dfm = dominant_fraction(
        tx_ad, counts_layer=counts_layer, gene_groups=resolve_gene_groups(tx_ad),
        genes=list(feature_ids),
    )
    _warn_unmatched("target feature(s)", list(feature_ids), dfm.columns, "the transcript modality")
    return dfm
