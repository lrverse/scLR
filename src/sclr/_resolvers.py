"""Translate container-level inputs into typed objects.

Modality aliases, count layers, ``groupby`` columns and ``gene_id``
mappings resolve here to AnnData, ndarray, Series and dict objects, and
every ``tl`` result is written and read through :func:`write_uns_payload`
/ :func:`read_uns_payload`. Private: public entry points import from
here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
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
    "label_order",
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
    ``producer`` function) when ``layer`` is absent or ``adata.X`` is ``None``.
    """
    if layer is None:
        if adata.X is None:
            where = f"mod[{modality!r}]" if modality else "adata"
            hint = f"; run {producer} first." if producer else "."
            msg = f"{where}.X is None{hint}"
            raise ValueError(msg)
        return adata.X
    if layer not in adata.layers:
        where = f"mod[{modality!r}].layers" if modality else "adata.layers"
        have = sorted(str(k) for k in adata.layers if k is not None)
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

    Values must always be finite and non-negative. When
    ``require_nonnegative_int`` is True and ``allow_fractional`` is False,
    entries must also be integer-like (``atol=1e-9``, ``rtol=0``);
    ``allow_fractional=True`` accepts fractional EM output.
    """
    X = require_layer(adata, counts_layer)
    if hasattr(X, "to_memory"):
        X = X.to_memory()
    if sparse:
        out = sp.csr_matrix(X, dtype=np.float64)
        arr = out.data
    elif sp.issparse(X):
        out = arr = X.astype(np.float64, copy=False).toarray()
    else:
        out = arr = np.array(X, dtype=np.float64, copy=True)

    if not np.isfinite(arr).all():
        msg = f"counts_layer={counts_layer!r} contains NaN or infinite values."
        raise ValueError(msg)
    if np.any(arr < 0):
        msg = f"counts must be non-negative; got min={float(arr.min())}."
        raise ValueError(msg)
    if require_nonnegative_int and not allow_fractional and not np.allclose(arr, np.round(arr), rtol=0, atol=1e-9):
        bad = arr[~np.isclose(arr, np.round(arr), rtol=0, atol=1e-9)]
        msg = (
            f"counts_layer={counts_layer!r} contains {bad.size} non-integer "
            f"value(s) (e.g. {bad[0]!r}); a proportion / log1p / clr layer is "
            "not a valid input. Pass allow_fractional_counts=True for "
            "fractional EM output (oarfish, lr_kallisto)."
        )
        raise ValueError(msg)
    return out


def _validate_gene_ids(raw: pd.Series, *, where: str) -> pd.Series:
    """Ensure every transcript has a non-null, non-empty string ``gene_id``."""
    missing = raw.isna()
    if not missing.all():
        stripped = raw.astype(str).str.strip()
        missing = missing | (stripped == "")
    if missing.any():
        bad = list(raw.index[missing][:3])
        msg = f"{int(missing.sum())} transcript(s) lack a valid gene_id in {where} (e.g. {bad})."
        raise ValueError(msg)
    return raw.astype(str)


def _clean_optional_gene_ids(raw: pd.Series) -> pd.Series:
    """Normalize valid ``gene_id`` entries to stripped strings; blank/missing become ``pd.NA``."""
    out = pd.Series(pd.NA, index=raw.index, dtype=object)
    valid = ~raw.isna().to_numpy()
    if valid.any():
        vpos = np.flatnonzero(valid)
        stripped = raw.iloc[vpos].astype(str).str.strip()
        non_empty = (stripped != "").to_numpy()
        if non_empty.any():
            out.iloc[vpos[non_empty]] = stripped.to_numpy()[non_empty]
    return out


def resolve_tx_gene_mapping(ldata: LongData, *, allow_missing: bool = False) -> pd.Series:
    """``Series(index=tx var_name, value=gene_id)`` from ``var['gene_id']`` or the catalog.

    When ``allow_missing=True``, transcripts with blank/NaN ``gene_id`` or
    absent from ``catalog.transcripts`` receive ``pd.NA`` instead of raising.
    """
    tx = ldata.require("transcript")
    if "gene_id" in tx.var.columns:
        if allow_missing:
            return _clean_optional_gene_ids(tx.var["gene_id"])
        return _validate_gene_ids(tx.var["gene_id"], where="mod['transcript'].var['gene_id']")
    if ldata.catalog is None:
        msg = "cannot map transcripts to genes: set mod['transcript'].var['gene_id'] or attach a catalog."
        raise ValueError(msg)
    mapping = ldata.catalog.transcripts["gene_id"].reindex(tx.var_names)
    if allow_missing:
        return _clean_optional_gene_ids(mapping)
    if mapping.isna().any():
        msg = (
            f"{int(mapping.isna().sum())} transcript(s) not in catalog.transcripts "
            f"(e.g. {list(mapping.index[mapping.isna()][:3])})."
        )
        raise ValueError(msg)
    return _validate_gene_ids(mapping, where="catalog.transcripts['gene_id']")


def resolve_gene_groups(tx_ad: AnnData) -> dict[str, np.ndarray]:
    """``gene_id`` → column positions on a transcript/feature AnnData, in first-occurrence order.

    Features with missing (NaN/None) or blank ``gene_id`` (e.g. unannotated
    intergenic transcripts or intergenic APA/TSS sites) are skipped rather
    than grouped into a synthetic ``"nan"`` or ``""`` gene.
    """
    if "gene_id" not in tx_ad.var.columns:
        msg = "modality lacks var['gene_id']."
        raise ValueError(msg)
    if tx_ad.n_vars == 0:
        return {}
    raw = tx_ad.var["gene_id"]
    valid = ~raw.isna().to_numpy()
    if not valid.any():
        return {}
    valid_pos = np.flatnonzero(valid)
    vals_str = raw.iloc[valid_pos].astype(str).str.strip()
    non_empty = (vals_str != "").to_numpy()
    valid_pos = valid_pos[non_empty]
    if valid_pos.size == 0:
        return {}
    codes, genes = pd.factorize(vals_str.to_numpy()[non_empty])
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes, minlength=len(genes)))
    grouped = valid_pos[order].astype(np.int64)
    return dict(zip(map(str, genes), np.split(grouped, bounds[:-1]), strict=True))


def label_order(labels) -> list[str]:
    """Distinct non-null labels as strings; ASCII all-digit labels sort numerically."""
    uniq = list(dict.fromkeys(str(x) for x in pd.Series(labels).dropna()))
    return sorted(uniq, key=lambda x: (0, int(x)) if (x.isascii() and x.isdigit()) else (1, x))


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
    elif "gene" in ldata.mod and groupby in ldata.mod["gene"].obs.columns:
        series = ldata.mod["gene"].obs[groupby]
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
        [
            ("" if pd.isna(g) else str(g), frozenset(i), frozenset(e))
            for g, i, e in zip(
                events["gene_id"], events["inclusion_junctions"], events["exclusion_junctions"], strict=True,
            )
        ],
        index=events.index,
    )
    return events[~key.duplicated()]


def dense_matrix(matrix, *, copy: bool = True) -> np.ndarray:
    """Dense ``float64`` array of ``matrix`` (``.X`` or a layer, sparse, dense, or backed)."""
    if hasattr(matrix, "to_memory"):
        matrix = matrix.to_memory()
    if sp.issparse(matrix):
        return matrix.astype(np.float64, copy=False).toarray()
    return np.array(matrix, dtype=np.float64, copy=copy)


def dense_subframe(ad: AnnData, matrix, candidates: Sequence[str]) -> pd.DataFrame:
    """Dense ``float64`` DataFrame of the unique ``candidates`` columns of ``matrix``.

    ``matrix`` is any cells × ``ad.var_names`` array (``.X`` or a layer,
    including backed datasets); ids absent from ``ad.var_names`` are dropped
    and duplicate candidate ids are deduplicated in first-occurrence order.
    Columns are selected on the source matrix, so a wide modality is never
    densified whole.
    """
    cand_index = pd.Index(dict.fromkeys(candidates))
    pos = ad.var_names.get_indexer(cand_index)
    present = pos >= 0
    keep_pos = pos[present]
    keep_cols = cand_index[present]
    if keep_pos.size == 0:
        return pd.DataFrame(
            np.empty((ad.n_obs, 0), dtype=np.float64), index=ad.obs_names, columns=keep_cols,
        )
    uniq_pos, inv = np.unique(keep_pos, return_inverse=True)
    sub = matrix[:, uniq_pos]
    if hasattr(sub, "to_memory"):
        sub = sub.to_memory()
    if sp.issparse(sub):
        sub = sub.astype(np.float64, copy=False).toarray()
    else:
        sub = np.asarray(sub, dtype=np.float64)
    if not np.array_equal(uniq_pos, keep_pos):
        sub = sub[:, inv]
    return pd.DataFrame(sub, index=ad.obs_names, columns=keep_cols)


def mirror_obsm(ldata: LongData, key: str = "spatial") -> None:
    """Copy ``mod['gene'].obsm[key]`` onto every other modality, in place.

    A no-op when ``gene`` is absent or carries no such key, so a pipeline
    can call it before coordinates are attached. Raises :class:`ValueError`
    without modifying any modality if another modality's ``obs_names`` are
    not aligned with ``mod['gene'].obs_names``.
    """
    if "gene" not in ldata.mod or key not in ldata.mod["gene"].obsm:
        return
    gene = ldata.mod["gene"]
    misaligned = [
        name for name, adata in ldata.mod.items()
        if name != "gene" and not adata.obs_names.equals(gene.obs_names)
    ]
    if misaligned:
        msg = (
            f"cannot mirror obsm[{key!r}]: modality obs_names do not match mod['gene'].obs_names "
            f"for {misaligned}; align modalities first (e.g. ldata.align_to('gene'))."
        )
        raise ValueError(msg)
    coords = gene.obsm[key]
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
    labels_sorted = sorted({str(x) for x in labels if not pd.isna(x)})
    if not labels_sorted:
        msg = "no group labels."
        raise ValueError(msg)
    if contrasts == "pairwise":
        if reference is None:
            if len(labels_sorted) < 2:
                msg = f"need ≥2 groups for pairwise contrasts (got {labels_sorted})."
                raise ValueError(msg)
            return list(combinations(labels_sorted, 2))
        ref = str(reference)
        if ref not in labels_sorted:
            msg = f"reference={reference!r} not in labels {labels_sorted}."
            raise ValueError(msg)
        if len(labels_sorted) < 2:
            msg = f"need ≥2 groups for pairwise contrasts (got {labels_sorted})."
            raise ValueError(msg)
        return [(ref, g) for g in labels_sorted if g != ref]
    if isinstance(contrasts, str):
        msg = f"contrasts={contrasts!r}; expected 'pairwise' or a list of (a, b) pairs."
        raise ValueError(msg)
    if reference is not None:
        msg = "reference= applies to contrasts='pairwise' only; put it into the explicit pairs."
        raise ValueError(msg)
    pairs = [(str(a), str(b)) for a, b in contrasts]
    if not pairs:
        msg = "contrasts must be non-empty."
        raise ValueError(msg)
    unknown = [p for p in pairs if p[0] not in labels_sorted or p[1] not in labels_sorted]
    if unknown:
        msg = f"pair(s) {unknown[:3]} reference unknown labels (known: {labels_sorted})."
        raise ValueError(msg)
    self_pairs = [p for p in pairs if p[0] == p[1]]
    if self_pairs:
        msg = f"self-comparison pair(s) not allowed: {self_pairs[:3]}."
        raise ValueError(msg)
    if len(set(pairs)) != len(pairs):
        msg = "duplicate pairs in contrasts are not allowed."
        raise ValueError(msg)
    return pairs


def resolve_rbp_list(spec: str | Sequence[str]) -> list[str]:
    """Built-in RBP list name → gene symbols; any other sequence is stripped, deduplicated, and returned."""
    if isinstance(spec, str):
        from sclr.resources import load_rbp_list

        return load_rbp_list(spec)
    cleaned = list(dict.fromkeys(s for x in spec if (s := str(x).strip())))
    if not cleaned:
        msg = "RBP list must contain at least one non-empty gene symbol."
        raise ValueError(msg)
    return cleaned


def _normalize_uns_value(value: Any) -> Any:
    """Convert common Python containers (``tuple``, ``Path``) to HDF5-safe equivalents."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_normalize_uns_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalize_uns_value(v) for k, v in value.items()}
    return value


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
        "params": _normalize_uns_value(dict(params)),
        "tables": dict(tables),
        "summary": _normalize_uns_value(dict(summary or {})),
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
    if not isinstance(payload, Mapping) or "tables" not in payload or not isinstance(payload["tables"], Mapping):
        msg = f"{where}[{key!r}] is not an scLR payload (missing 'tables' mapping)."
        raise ValueError(msg)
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
    weight_col: str | None = "weight",
    symmetric: bool = True,
) -> None:
    """Sparse ``(n_vars, n_vars)`` ``adata.varp[key]`` from a long-form edge table.

    Every endpoint must be in ``adata.var_names``; ``symmetric`` mirrors
    each edge into the lower triangle. Duplicate edges and non-finite or
    missing explicit weight columns raise :class:`ValueError`.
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
    if symmetric:
        pair_keys = np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j).astype(np.int64)
    else:
        pair_keys = i.astype(np.int64) * n + j.astype(np.int64)
    if np.unique(pair_keys).size != pair_keys.size:
        msg = "edges contains duplicate feature pairs."
        raise ValueError(msg)
    if weight_col is None:
        w = np.ones(len(edges), dtype=np.float32)
    else:
        if weight_col not in edges.columns:
            msg = f"weight_col={weight_col!r} not in edges columns {list(edges.columns)}."
            raise ValueError(msg)
        w = edges[weight_col].to_numpy(dtype=np.float32)
        if not np.isfinite(w).all():
            msg = f"edges[{weight_col!r}] contains NaN or infinite weights."
            raise ValueError(msg)
    if symmetric:
        off = i != j
        i, j, w = np.r_[i, j[off]], np.r_[j, i[off]], np.r_[w, w[off]]
    mat = sp.coo_matrix((w, (i, j)), shape=(n, n), dtype=np.float32).tocsr()
    mat.eliminate_zeros()
    adata.varp[key] = mat
