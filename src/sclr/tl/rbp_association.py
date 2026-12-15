"""Association between RBP expression and a splicing readout.

Every statistic here is a correlation across cells; it does not
establish that the RBP regulates, binds or causes the splicing change.
"""

from __future__ import annotations

import numbers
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
from sclr.pp._mudata_utils import safe_copy

__all__ = ["rbp_association"]

_EVENT_CHUNK_SIZE = 512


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
        every event (or ``target_features`` subset) in ``mod['event']``.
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
        Per-cluster cell floor for a pair (>= 4), and the BH threshold of ``significant``.
    key_added, copy
        ``ldata.uns`` key of the result; return a modified copy.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes the
    container-level ``ldata.uns[key_added]`` with table ``per_target_rbp``:
    ``target_id``, ``rbp``, ``spearman_r``, ``p_value``, ``n_cells``,
    ``p_adj`` and ``significant``.
    """
    if target not in ("module", "feature", "event"):
        msg = f"target={target!r}; expected 'module', 'feature' or 'event'."
        raise ValueError(msg)
    if min_cells_per_group < 4:
        msg = f"min_cells_per_group must be >= 4, got {min_cells_per_group}"
        raise ValueError(msg)
    if not (0.0 < float(fdr_threshold) <= 1.0):
        msg = f"fdr_threshold must be in (0, 1], got {fdr_threshold}"
        raise ValueError(msg)
    if isinstance(target_features, str):
        msg = "target_features must be a sequence of feature ids, not a bare string."
        raise ValueError(msg)
    if target == "module" and target_features is not None:
        msg = "target_features is not used with target='module'; pass target='feature' or target='event'."
        raise ValueError(msg)
    if target == "feature" and (target_features is None or len(target_features) == 0):
        msg = "target='feature' needs target_features=."
        raise ValueError(msg)

    rbp_genes = resolve_rbp_list(rbp_list)
    expr_ad = ldata.require(expression_modality)
    expr = dense_subframe(
        expr_ad, require_layer(expr_ad, expression_layer, modality=expression_modality), rbp_genes,
    )
    _warn_unmatched("RBP gene symbol(s)", rbp_genes, expr.columns, f"mod[{expression_modality!r}].var_names")
    if expr.shape[1] == 0:
        msg = f"no requested RBP symbol is in mod[{expression_modality!r}].var_names."
        raise ValueError(msg)
    cluster_labels = (
        None if groupby is None else resolve_obs_groups(ldata, groupby, modality=expression_modality)
    )

    if target == "event":
        res = _correlate_events_chunked(
            ldata,
            expr=expr,
            target_features=target_features,
            cluster_labels=cluster_labels,
            min_cells_per_group=min_cells_per_group,
        )
    else:
        target_matrix = (
            _module_activity(ldata, target_key, counts_layer)
            if target == "module"
            else _feature_usage(ldata, target_features, counts_layer)
        )
        if target_matrix.shape[1] == 0:
            msg = f"target={target!r} yields no column to test."
            raise ValueError(msg)
        if target_matrix.index.intersection(expr.index).empty:
            msg = (
                f"target={target!r} and mod[{expression_modality!r}] share no cell barcodes; "
                "align modalities before running tl.rbp_association."
            )
            raise ValueError(msg)
        res = rbp_target_correlation(
            target_matrix=target_matrix, expression_matrix=expr,
            cluster_labels=cluster_labels, min_cells_per_group=min_cells_per_group,
        )

    res["p_adj"] = bh_fdr(res["p_value"].to_numpy(dtype=float))
    res["significant"] = res["p_adj"] < fdr_threshold

    target_ld = safe_copy(ldata) if copy else ldata
    write_uns_payload(
        target_ld, key_added,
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
    return target_ld if copy else None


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


def _correlate_events_chunked(
    ldata: LongData,
    *,
    expr: pd.DataFrame,
    target_features: Sequence[str] | None,
    cluster_labels: pd.Series | None,
    min_cells_per_group: int,
) -> pd.DataFrame:
    """Correlate RBP expression against ``mod['event']`` in bounded column chunks."""
    event_ad = ldata.require("event")
    ev_X = require_layer(event_ad, None, modality="event")
    if event_ad.obs_names.intersection(expr.index).empty:
        msg = (
            "mod['event'] and the expression modality share no cell barcodes; "
            "align modalities before running tl.rbp_association."
        )
        raise ValueError(msg)

    if target_features is None:
        ev_names = list(event_ad.var_names)
    else:
        req = list(dict.fromkeys(str(f) for f in target_features))
        avail = set(event_ad.var_names)
        ev_names = [f for f in req if f in avail]
        _warn_unmatched("target event(s)", req, ev_names, "mod['event'].var_names")
    if not ev_names:
        msg = "target='event' yields no column to test."
        raise ValueError(msg)

    parts: list[pd.DataFrame] = []
    for start in range(0, len(ev_names), _EVENT_CHUNK_SIZE):
        chunk_names = ev_names[start : start + _EVENT_CHUNK_SIZE]
        sub = dense_subframe(event_ad, ev_X, chunk_names)
        parts.append(
            rbp_target_correlation(
                target_matrix=sub,
                expression_matrix=expr,
                cluster_labels=cluster_labels,
                min_cells_per_group=min_cells_per_group,
            )
        )
    return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]


def _module_activity(ldata: LongData, target_key: str, counts_layer: str | None) -> pd.DataFrame:
    """Cells × ``module_<id>`` mean dominant-transcript fraction over each module's genes."""
    _, modules_df = read_uns_payload(
        ldata, target_key, modality="gene", table="modules", producer="sclr.tl.coordinated_splicing",
    )
    if modules_df.empty:
        msg = f"mod['gene'].uns[{target_key!r}] holds no module; run tl.coordinated_splicing with detect_modules=True."
        raise ValueError(msg)
    tx_ad = ldata.require("transcript")
    all_groups = resolve_gene_groups(tx_ad)
    req_genes = list(dict.fromkeys(str(g) for g in modules_df["feature_id"]))
    sub_groups = {g: all_groups[g] for g in req_genes if g in all_groups}
    if not sub_groups:
        return pd.DataFrame(index=tx_ad.obs_names)
    _, dfm = dominant_fraction(
        tx_ad, counts_layer=counts_layer, gene_groups=sub_groups,
        genes=list(sub_groups),
    )
    members = modules_df.groupby("module", observed=True)["feature_id"].apply(
        lambda s: list(dict.fromkeys(str(g) for g in s))
    )
    cols: dict[str, pd.Series] = {}
    for m, fs in members.items():
        present = [g for g in fs if g in dfm.columns]
        if not present:
            continue
        label = f"module_{int(m)}" if isinstance(m, numbers.Real) and not isinstance(m, bool) else f"module_{m}"
        cols[label] = dfm[present].mean(axis=1)
    return pd.DataFrame(cols, index=tx_ad.obs_names)


def _feature_usage(ldata: LongData, feature_ids: Sequence[str], counts_layer: str | None) -> pd.DataFrame:
    """Cells × genes dominant-transcript fraction for ``feature_ids``."""
    tx_ad = ldata.require("transcript")
    all_groups = resolve_gene_groups(tx_ad)
    req = list(dict.fromkeys(str(g) for g in feature_ids))
    sub_groups = {g: all_groups[g] for g in req if g in all_groups}
    if not sub_groups:
        _warn_unmatched("target feature(s)", req, (), "the transcript modality")
        return pd.DataFrame(index=tx_ad.obs_names)
    _, dfm = dominant_fraction(
        tx_ad, counts_layer=counts_layer, gene_groups=sub_groups,
        genes=list(sub_groups),
    )
    _warn_unmatched("target feature(s)", req, dfm.columns, "the transcript modality")
    return dfm
