"""Translate container-level inputs into typed objects.

Modality aliases, count layers, ``groupby`` columns and ``gene_id``
mappings resolve here to AnnData, ndarray, Series and dict objects, and
every ``tl`` result is written and read through :func:`write_uns_payload`
/ :func:`read_uns_payload`. Private: public entry points import from
here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

__all__ = [
    "dense_matrix",
    "dense_subframe",
    "distinct_events",
    "edge_table_to_varp",
    "gene_modality",
    "mirror_obsm",
    "read_uns_payload",
    "require_layer",
    "resolve_counts_matrix",
    "resolve_gene_groups",
    "resolve_group_labels",
    "resolve_group_pairs",
    "resolve_obs_groups",
    "resolve_rbp_list",
    "resolve_tx_gene_mapping",
    "write_uns_payload",
]


def gene_modality(ldata: LongData) -> AnnData:
    """Return the ``gene`` modality, or raise a :class:`ValueError` naming what is present."""
    return ldata.require("gene")


def require_layer(
    adata: AnnData,
    layer: str | None,
    *,
    modality: str | None = None,
    producer: str | None = None,
):
    """Return ``adata.X`` when ``layer is None``, else ``adata.layers[layer]``.

    Raises :class:`ValueError` listing the available layers (and an optional
    ``producer`` function) when ``layer`` is absent.
    """
    if layer is None:
        return adata.X
    if layer not in adata.layers:
        where = f"mod[{modality!r}].layers" if modality else "adata.layers"
        have = sorted(map(str, adata.layers.keys()))
        hint = f"; run {producer} first." if producer else "."
        msg = f"{where}[{layer!r}] not found (have: {have}){hint}"
        raise ValueError(msg)
    return adata.layers[layer]


def resolve_counts_matrix(
    adata: AnnData,
    counts_layer: str | None,
    *,
    require_nonnegative_int: bool = True,
    allow_fractional: bool = False,
    sparse: bool = False,
) -> np.ndarray | sp.csr_matrix:
    """``float64`` ``adata.X`` or ``adata.layers[counts_layer]``: a dense copy, or CSR with ``sparse``.

    With ``require_nonnegative_int`` the values must be non-negative and
    integer-like (``atol=1e-9``, ``rtol=0``, so the gate means the same
    thing at every expression level); ``allow_fractional`` keeps only the
    non-negativity check, for EM output that is fractional by construction.
    The CSR form shares the stored matrix when it already is ``float64`` CSR.
    """
    X = require_layer(adata, counts_layer)
    if sparse:
        out = sp.csr_matrix(X, dtype=np.float64)
        arr = out.data
    else:
        out = arr = (X.toarray() if sp.issparse(X) else np.asarray(X)).astype(np.float64, copy=True)
    if require_nonnegative_int:
        if np.any(arr < 0):
            msg = f"counts must be non-negative; got min={float(arr.min())}."
            raise ValueError(msg)
        if not allow_fractional and not np.allclose(arr, np.round(arr), rtol=0, atol=1e-9):
            bad = arr[~np.isclose(arr, np.round(arr), rtol=0, atol=1e-9)]
            msg = (
                f"counts_layer={counts_layer!r} contains {bad.size} non-integer "
                f"value(s) (e.g. {bad[0]!r}); a proportion / log1p / clr layer is "
                "not a valid input. Pass allow_fractional_counts=True for "
                "fractional EM output (oarfish, lr_kallisto)."
            )
            raise ValueError(msg)
    return out


def resolve_tx_gene_mapping(ldata: LongData) -> pd.Series:
    """``Series(index=tx var_name, value=gene_id)`` from ``var['gene_id']`` or the catalog."""
    tx = ldata.require("transcript")
    if "gene_id" in tx.var.columns:
        return tx.var["gene_id"].astype(str)
    if ldata.catalog is None:
        msg = "cannot map transcripts to genes: set mod['transcript'].var['gene_id'] or attach a catalog."
        raise ValueError(msg)
    mapping = ldata.catalog.transcripts["gene_id"].reindex(tx.var_names)
    if mapping.isna().any():
        msg = (
            f"{int(mapping.isna().sum())} transcript(s) not in catalog.transcripts "
            f"(e.g. {list(mapping.index[mapping.isna()][:3])})."
        )
        raise ValueError(msg)
    return mapping.astype(str)


def resolve_gene_groups(tx_ad: AnnData) -> dict[str, np.ndarray]:
    """``gene_id`` → column positions on a transcript AnnData, in first-occurrence order."""
    if "gene_id" not in tx_ad.var.columns:
        msg = "transcript modality lacks var['gene_id']."
        raise ValueError(msg)
    codes, genes = pd.factorize(tx_ad.var["gene_id"].astype(str).to_numpy())
    order = np.argsort(codes, kind="stable").astype(np.int64)
    bounds = np.cumsum(np.bincount(codes, minlength=len(genes)))
    return dict(zip(map(str, genes), np.split(order, bounds[:-1]), strict=False))


def resolve_obs_groups(
    ldata: LongData, groupby: str, *, modality: str | None = None,
) -> pd.Series:
    """Per-cell labels for ``groupby``, indexed by ``mod[modality].obs_names``.

    The column is looked up in ``ldata.obs``, then the modality's own
    ``obs``, then ``mod['gene'].obs``.
    """
    target_ad = ldata.require(modality or "gene")
    if groupby in ldata.obs.columns:
        series = ldata.obs[groupby]
    elif groupby in target_ad.obs.columns:
        series = target_ad.obs[groupby]
    elif groupby in ldata.require("gene").obs.columns:
        series = ldata.require("gene").obs[groupby]
    else:
        msg = (
            f"groupby={groupby!r} not found in ldata.obs, "
            f"mod[{modality or 'gene'!r}].obs or mod['gene'].obs."
        )
        raise ValueError(msg)
    return series.reindex(target_ad.obs_names).rename(groupby)


def resolve_group_labels(
    ldata: LongData, groupby: str, *, modality: str | None = None,
) -> np.ndarray:
    """:func:`resolve_obs_groups` as a string array; an unlabelled cell raises."""
    labels = resolve_obs_groups(ldata, groupby, modality=modality)
    n_missing = int(labels.isna().sum())
    if n_missing:
        msg = (
            f"obs[{groupby!r}] has {n_missing} cell(s) without a group label; "
            "drop or label them before testing."
        )
        raise ValueError(msg)
    return labels.astype(str).to_numpy()


def distinct_events(events: pd.DataFrame) -> pd.DataFrame:
    """One event per (gene, inclusion junctions, exclusion junctions), the first in catalog order.

    Events with the same junctions are one junction measurement: SUPPA2 keeps
    first / last exons that differ only in their outer end as separate AF /
    AL events, and an A5SS at a first exon is also an AF.
    """
    key = pd.Series(
        [(g, frozenset(i), frozenset(e)) for g, i, e in
         zip(events["gene_id"], events["inclusion_junctions"], events["exclusion_junctions"], strict=True)],
        index=events.index,
    )
    return events[~key.duplicated()]


def dense_matrix(matrix) -> np.ndarray:
    """Dense ``float64`` copy of ``matrix`` (``.X`` or a layer, sparse or not)."""
    return np.asarray(matrix.toarray() if sp.issparse(matrix) else matrix, dtype=np.float64)


def dense_subframe(ad: AnnData, matrix, candidates: Sequence[str]) -> pd.DataFrame:
    """Dense ``float64`` DataFrame of the ``candidates`` columns of ``matrix``.

    ``matrix`` is any cells × ``ad.var_names`` array (``.X`` or a layer);
    ids absent from ``ad.var_names`` are dropped. Columns are selected on
    the source matrix, so a wide modality is never densified whole.
    """
    cand_index = pd.Index(candidates)
    pos = ad.var_names.get_indexer(cand_index)
    present = pos >= 0
    sub = matrix[:, pos[present]]
    if sp.issparse(sub):
        sub = sub.toarray()
    return pd.DataFrame(
        np.asarray(sub, dtype=np.float64), index=ad.obs_names, columns=cand_index[present],
    )


def mirror_obsm(ldata: LongData, key: str = "spatial") -> None:
    """Copy ``mod['gene'].obsm[key]`` onto every other modality, in place.

    A no-op when ``gene`` is absent or carries no such key, so a pipeline
    can call it before coordinates are attached.
    """
    if "gene" not in ldata.mod or key not in ldata.mod["gene"].obsm:
        return
    coords = ldata.mod["gene"].obsm[key]
    for name, adata in ldata.mod.items():
        if name != "gene":
            adata.obsm[key] = coords.copy() if hasattr(coords, "copy") else coords


def resolve_group_pairs(
    labels: Iterable,
    *,
    reference: str | None = None,
    contrasts: Literal["pairwise"] | Sequence[tuple[str, str]] = "pairwise",
) -> list[tuple[str, str]]:
    """``(group_a, group_b)`` comparison list.

    ``contrasts="pairwise"`` gives every unordered pair of labels, or
    ``(reference, other)`` for every other label when ``reference`` is
    given; an explicit pair list is validated against the labels.
    """
    labels_sorted = sorted({str(x) for x in labels if x is not None})
    if not labels_sorted:
        msg = "no group labels."
        raise ValueError(msg)
    if contrasts == "pairwise":
        if reference is None:
            return list(combinations(labels_sorted, 2))
        if reference not in labels_sorted:
            msg = f"reference={reference!r} not in labels {labels_sorted}."
            raise ValueError(msg)
        return [(reference, g) for g in labels_sorted if g != reference]
    if isinstance(contrasts, str):
        msg = f"contrasts={contrasts!r}; expected 'pairwise' or a list of (a, b) pairs."
        raise ValueError(msg)
    if reference is not None:
        msg = "reference= applies to contrasts='pairwise' only; put it into the explicit pairs."
        raise ValueError(msg)
    pairs = [(str(a), str(b)) for a, b in contrasts]
    unknown = [p for p in pairs if p[0] not in labels_sorted or p[1] not in labels_sorted]
    if unknown:
        msg = f"pair(s) {unknown[:3]} reference unknown labels (known: {labels_sorted})."
        raise ValueError(msg)
    return pairs


def resolve_rbp_list(spec: str | Sequence[str]) -> list[str]:
    """Built-in RBP list name → gene symbols; any other sequence is returned as a list."""
    if isinstance(spec, str):
        from sclr.resources import load_rbp_list

        return load_rbp_list(spec)
    return [str(g) for g in spec]


def write_uns_payload(
    target: AnnData | LongData,
    key_added: str,
    *,
    params: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    summary: dict[str, Any] | None = None,
) -> None:
    """Store a result at ``target.uns[key_added]`` as ``{"params", "tables", "summary"}``.

    ``target`` is the modality the result belongs to, or the LongData
    itself for a container-level result.
    """
    target.uns[key_added] = {
        "params": dict(params), "tables": dict(tables), "summary": dict(summary or {}),
    }


def read_uns_payload(
    ldata: LongData,
    key: str,
    *,
    modality: str | None = "gene",
    table: str = "results",
    require: bool = True,
    producer: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame] | None:
    """``(payload, payload["tables"][table])`` from ``mod[modality].uns[key]``.

    ``modality=None`` reads the container-level ``ldata.uns``;
    ``require=False`` returns ``None`` when ``key`` is absent; ``producer``
    names the function to run in the missing-key error message.
    """
    uns = ldata.uns if modality is None else ldata.require(modality).uns
    where = "uns" if modality is None else f"mod[{modality!r}].uns"
    if key not in uns:
        if not require:
            return None
        action = f"run {producer} first." if producer else "run the sclr function that writes it first."
        msg = f"{where}[{key!r}] not found (have: {sorted(map(str, uns))}); {action}"
        raise ValueError(msg)
    payload = uns[key]
    if table not in payload["tables"]:
        msg = f"{where}[{key!r}] has no table {table!r} (have: {sorted(map(str, payload['tables']))})."
        raise ValueError(msg)
    return payload, payload["tables"][table]


def edge_table_to_varp(
    adata: AnnData,
    *,
    edges: pd.DataFrame,
    key: str,
    feature_id_cols: tuple[str, str] = ("feature1", "feature2"),
    weight_col: str = "weight",
    symmetric: bool = True,
) -> None:
    """Sparse ``(n_vars, n_vars)`` ``adata.varp[key]`` from a long-form edge table.

    Every endpoint must be in ``adata.var_names``; ``symmetric`` mirrors
    each edge into the lower triangle.
    """
    n = adata.n_vars
    if len(edges) == 0:
        adata.varp[key] = sp.csr_matrix((n, n), dtype=np.float32)
        return
    c1, c2 = feature_id_cols
    i = adata.var_names.get_indexer(edges[c1].astype(str))
    j = adata.var_names.get_indexer(edges[c2].astype(str))
    unknown = (i < 0) | (j < 0)
    if unknown.any():
        msg = (
            f"{int(unknown.sum())} edge(s) reference features not in adata.var_names "
            f"(e.g. {edges.loc[unknown, [c1, c2]].head(3).to_numpy().tolist()})."
        )
        raise ValueError(msg)
    w = (
        edges[weight_col].to_numpy(dtype=np.float32)
        if weight_col in edges.columns else np.ones(len(edges), dtype=np.float32)
    )
    if symmetric:
        off = i != j
        i, j, w = np.r_[i, j[off]], np.r_[j, i[off]], np.r_[w, w[off]]
    adata.varp[key] = sp.coo_matrix((w, (i, j)), shape=(n, n), dtype=np.float32).tocsr()
