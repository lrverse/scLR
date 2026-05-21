"""Shared LongData / AnnData resolvers for ``pp`` and ``tl``.

This module is the **only** place that knows how to translate
container-level inputs (modality alias, layer name, ``groupby`` column,
``gene_id`` mapping) into concrete typed objects (AnnData, ndarray,
pandas.Series, dict[str, ndarray]). Every public ``pp.*`` or ``tl.*``
function that needs such a translation calls into here, so the
validation messages, dispatch rules, and payload shapes stay
consistent.

The module is private — users never import it. Public entry points
import from here as ``from sclr._resolvers import ...``.

Resolvers
---------
:func:`resolve_modality`
    Modality alias → :class:`anndata.AnnData`. Wraps
    :meth:`LongData.require` so failures carry the same hint string
    everywhere.
:func:`resolve_counts_matrix`
    Layer (or ``.X``) → dense ``float64`` ndarray, with non-negative
    integer-like validation gating count-based tests.
:func:`resolve_tx_gene_mapping`
    transcript modality (or catalog) → ``Series(index=tx_id, value=gene_id)``.
:func:`resolve_gene_groups`
    Same source as the previous → ``dict[gene_id, np.ndarray[col_idx]]``,
    for fast per-gene iteration. Used by every gene-axis test.
:func:`resolve_event_groups`
    Same idea but on the event modality's ``var['gene_id']`` (or
    ``var_names`` themselves when no gene_id grouping is desired).
:func:`resolve_obs_groups`
    Group label column on ``ldata.obs`` / ``mod.obs`` → ``Series``
    indexed by the target modality's ``obs_names``.
:func:`resolve_group_pairs`
    Build the comparison pair list with three contrast modes.
:func:`resolve_rbp_list`
    Built-in RBP list name (or list) → list of gene symbols.
:func:`write_uns_payload`
    Write the canonical addon §2.7 payload at ``adata.uns[key_added]``.
:func:`mirror_feature_summary`
    Mirror selected summary columns to a target modality's ``var``.
:func:`edge_table_to_varp`
    Sparse symmetric ``adata.varp[key]`` from a long-form edge table.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._constants import (
    EVENT, GENE, GENE_SR, JUNCTION, RESULT_SCHEMA_VERSION, TRANSCRIPT,
)
from sclr._exceptions import ModalityMissingError, ValidationError
from sclr.core.longdata import LongData


__all__ = [
    "resolve_modality",
    "resolve_counts_matrix",
    "resolve_tx_gene_mapping",
    "resolve_gene_groups",
    "resolve_event_groups",
    "resolve_obs_groups",
    "resolve_group_pairs",
    "resolve_rbp_list",
    "write_uns_payload",
    "mirror_feature_summary",
    "edge_table_to_varp",
]


# ---------------------------------------------------------------------------
# Modality + counts
# ---------------------------------------------------------------------------


def resolve_modality(ldata: LongData, on: str) -> AnnData:
    """Return the modality AnnData by alias.

    Accepts any of the canonical modality keys (``gene``, ``transcript``,
    ``junction``, ``event``, ``gene_sr``, ``editing``, ``apa``).
    Raises :class:`ModalityMissingError` if absent.
    """
    if on not in ldata.mod:
        raise ModalityMissingError(
            f"modality {on!r} not present in this LongData (have: "
            f"{sorted(ldata.mod.keys())})."
        )
    return ldata.mod[on]


def resolve_counts_matrix(
    adata: AnnData,
    counts_layer: Optional[str],
    *,
    caller: str,
    require_nonnegative_int: bool = True,
) -> np.ndarray:
    """Resolve a count matrix for a count-based statistical test.

    ``counts_layer=None`` reads ``adata.X``; a string reads
    ``adata.layers[counts_layer]``. The result is densified to a 2D
    ``float64`` ndarray (sparse → dense) — the helper documents the
    one place where sparse-to-dense densification happens, so callers
    can assume a writable dense matrix.

    With ``require_nonnegative_int=True`` (default for statistical
    tests), the helper validates that values are non-negative and
    integer-like (``abs(x - round(x)) < 1e-9``). Float layers like
    ``"proportion"`` or ``"log1p"`` are rejected with a precise error,
    never silently coerced.
    """
    if counts_layer is None:
        X = adata.X
    else:
        if counts_layer not in adata.layers:
            raise ValidationError(
                f"{caller}: counts_layer={counts_layer!r} not in "
                f"layers (have: {sorted(adata.layers.keys())})."
            )
        X = adata.layers[counts_layer]
    arr = X.toarray() if sp.issparse(X) else np.asarray(X)
    arr = arr.astype(np.float64, copy=False)
    if require_nonnegative_int:
        if np.any(arr < 0):
            raise ValidationError(
                f"{caller}: counts must be non-negative; got min={float(arr.min())}."
            )
        # integer-like check on a 1% subsample for speed on big matrices
        size = arr.size
        if size > 0:
            sample_n = min(size, max(1024, size // 100))
            flat = arr.ravel()
            sample = flat if size <= sample_n else flat[
                np.random.default_rng(0).integers(0, size, sample_n)
            ]
            if not np.allclose(sample, np.round(sample), atol=1e-9):
                raise ValidationError(
                    f"{caller}: counts_layer={counts_layer!r} contains "
                    "non-integer values. Pass a count layer (.X or e.g. "
                    "layers['counts'] / layers['em_counts']) — proportion / "
                    "log1p / clr layers are not valid count inputs."
                )
    return arr


# ---------------------------------------------------------------------------
# Gene-id mapping
# ---------------------------------------------------------------------------


def resolve_tx_gene_mapping(ldata: LongData) -> pd.Series:
    """Series indexed by transcript var_name with gene_id values.

    Source priority:
      1. ``mod['transcript'].var['gene_id']`` (canonical, populated by
         every reader);
      2. ``ldata.catalog.transcripts['gene_id']`` (fallback if a user
         instantiated a LongData without populating the var column).
    """
    tx = ldata.tx
    if "gene_id" in tx.var.columns:
        return tx.var["gene_id"].astype(str)
    if ldata.has_catalog:
        cat = ldata.catalog
        if "gene_id" not in cat.transcripts.columns:
            raise ValidationError(
                "resolve_tx_gene_mapping: catalog.transcripts lacks 'gene_id'."
            )
        mapping = cat.transcripts["gene_id"].reindex(tx.var_names)
        if mapping.isna().any():
            n_missing = int(mapping.isna().sum())
            raise ValidationError(
                "resolve_tx_gene_mapping: "
                f"{n_missing} transcript(s) not in catalog.transcripts "
                f"(e.g. {list(mapping.index[mapping.isna()][:3])})."
            )
        return mapping.astype(str)
    raise ValidationError(
        "resolve_tx_gene_mapping: provide mod['transcript'].var['gene_id'] "
        "or attach a TranscriptCatalog."
    )


def resolve_gene_groups(tx_ad: AnnData) -> dict[str, np.ndarray]:
    """``gene_id`` → column-index array on a transcript AnnData.

    Insertion order is preserved (first occurrence of each gene_id),
    so downstream iteration order is deterministic.
    """
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "resolve_gene_groups: transcript modality lacks var['gene_id']."
        )
    out: dict[str, list[int]] = {}
    for i, g in enumerate(tx_ad.var["gene_id"].astype(str).to_numpy()):
        out.setdefault(g, []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def resolve_event_groups(event_ad: AnnData) -> dict[str, np.ndarray]:
    """``gene_id`` → event column-index array.

    Falls back to grouping each event into its own singleton group when
    ``event_ad.var['gene_id']`` is missing — this keeps event-axis
    coordination tools working even on event modalities that pre-date
    the var schema.
    """
    if "gene_id" in event_ad.var.columns:
        out: dict[str, list[int]] = {}
        for i, g in enumerate(event_ad.var["gene_id"].astype(str).to_numpy()):
            out.setdefault(g, []).append(i)
        return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}
    return {
        str(name): np.asarray([i], dtype=np.int64)
        for i, name in enumerate(event_ad.var_names)
    }


# ---------------------------------------------------------------------------
# obs groups
# ---------------------------------------------------------------------------


def resolve_obs_groups(
    ldata: LongData,
    groupby: str,
    *,
    modality: Optional[str] = None,
    require: bool = True,
) -> Optional[pd.Series]:
    """Resolve ``groupby`` to a per-cell label Series on a target modality.

    Resolution order (addon §2.6):
      1. ``ldata.obs[groupby]`` — MuData top-level obs (if column exists).
      2. ``ldata.mod[modality].obs[groupby]`` — modality-level obs.
      3. ``ldata.gene.obs[groupby]`` — gene-canonical fallback.

    The returned Series is reindexed to the target modality's
    ``obs_names``. NaN propagated as ``pd.NA``.
    """
    target = modality if modality is not None else GENE
    if target not in ldata.mod:
        raise ModalityMissingError(
            f"resolve_obs_groups: modality {target!r} not present."
        )
    target_ad = ldata.mod[target]
    target_index = target_ad.obs_names

    # Try MuData-level obs
    if groupby in ldata.obs.columns:
        series = ldata.obs[groupby]
        return series.reindex(target_index).rename(groupby)
    # Try the modality itself
    if groupby in target_ad.obs.columns:
        return target_ad.obs[groupby].copy().rename(groupby)
    # Fallback: gene modality
    gene_ad = ldata.mod[GENE]
    if groupby in gene_ad.obs.columns:
        series = gene_ad.obs[groupby]
        return series.reindex(target_index).rename(groupby)
    if not require:
        return None
    searched = [
        "ldata.obs",
        f"ldata.mod[{target!r}].obs",
        "ldata.gene.obs",
    ]
    raise ValidationError(
        f"resolve_obs_groups: column {groupby!r} not found in any of "
        f"{searched}."
    )


# ---------------------------------------------------------------------------
# Group pairs
# ---------------------------------------------------------------------------


def resolve_group_pairs(
    labels: Iterable,
    *,
    reference: Optional[str] = None,
    contrasts: Union[
        Literal["pairwise", "one_vs_rest"], Sequence[tuple[str, str]]
    ] = "pairwise",
) -> list[tuple[str, str]]:
    """Build the (group_a, group_b) comparison list.

    Contrast modes
    --------------
    - ``"pairwise"`` (default): every unordered pair of distinct labels
      ``[(a, b) for a, b in combinations(sorted(set), 2)]``.
    - ``"one_vs_rest"``: requires ``reference``; emits
      ``[(reference, other) for other in sorted(set) if other != reference]``.
    - explicit list ``[(a, b), ...]``: user-specified pairs are validated
      to refer to known labels.

    The legacy single-arg signature (``reference=None`` ⇒ all pairs)
    is preserved as a special case of ``contrasts="pairwise"``; when
    ``reference`` is provided AND ``contrasts="pairwise"``, the call is
    interpreted as one-vs-rest for backward compatibility.
    """
    labels_sorted = sorted({str(x) for x in labels if x is not None})
    if not labels_sorted:
        raise ValidationError("resolve_group_pairs: no labels provided.")
    if isinstance(contrasts, str):
        if contrasts == "pairwise" and reference is None:
            return [(a, b) for a, b in combinations(labels_sorted, 2)]
        if contrasts == "pairwise" and reference is not None:
            # backward-compat: legacy `reference` ⇒ one-vs-rest
            if reference not in labels_sorted:
                raise ValidationError(
                    f"resolve_group_pairs: reference={reference!r} not in "
                    f"labels={labels_sorted}."
                )
            return [(reference, g) for g in labels_sorted if g != reference]
        if contrasts == "one_vs_rest":
            if reference is None:
                raise ValidationError(
                    "resolve_group_pairs: contrasts='one_vs_rest' requires reference=..."
                )
            if reference not in labels_sorted:
                raise ValidationError(
                    f"resolve_group_pairs: reference={reference!r} not in "
                    f"labels={labels_sorted}."
                )
            return [(reference, g) for g in labels_sorted if g != reference]
        raise ValidationError(
            f"resolve_group_pairs: unknown contrasts={contrasts!r}."
        )
    # Explicit pair list — validate
    pairs = list(contrasts)
    label_set = set(labels_sorted)
    for a, b in pairs:
        if str(a) not in label_set or str(b) not in label_set:
            raise ValidationError(
                f"resolve_group_pairs: pair ({a!r}, {b!r}) references "
                f"unknown labels (known: {labels_sorted})."
            )
    return [(str(a), str(b)) for a, b in pairs]


# ---------------------------------------------------------------------------
# RBP list
# ---------------------------------------------------------------------------


def resolve_rbp_list(spec: Union[str, Sequence[str]]) -> list[str]:
    """Resolve ``rbp_list`` to a concrete list of gene symbols.

    String: looked up via :func:`sclr.resources.load_rbp_list` (raises
    ``ValueError`` on unknown built-in name).
    Sequence: validated to be string-like and returned as a list.
    """
    if isinstance(spec, str):
        # Local import — avoids circular at module load time when the
        # resources subpackage transitively imports anything from sclr.
        from sclr.resources import load_rbp_list
        return load_rbp_list(spec)
    if isinstance(spec, (list, tuple)):
        out: list[str] = []
        for g in spec:
            if not isinstance(g, str):
                raise TypeError(
                    f"resolve_rbp_list: list elements must be str; got "
                    f"{type(g).__name__}."
                )
            out.append(g)
        return out
    raise TypeError(
        f"resolve_rbp_list: spec must be str or list[str]; got "
        f"{type(spec).__name__}."
    )


# ---------------------------------------------------------------------------
# Result payload writer
# ---------------------------------------------------------------------------


_PAYLOAD_ID_COLS_OR_INDEX = {
    "feature_id", "gene_id", "tx_id", "event_id", "site_id",
    "junction_id", "rbp", "target_id", "group", "group_a", "group_b",
    "feature1", "feature2", "module",
    # Cell-axis ids — for any tool whose result table is per-cell-pair
    # rather than per-feature.
    "cell_id", "lr_cell_id", "sr_cell_id", "pair_id",
}


def write_uns_payload(
    adata: AnnData,
    key_added: str,
    *,
    params: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    source_modality: str,
    feature_axis: str,
    summary: Optional[dict[str, Any]] = None,
    schema_version: str = RESULT_SCHEMA_VERSION,
) -> None:
    """Write the canonical addon §2.7 payload.

    Resulting ``adata.uns[key_added]`` shape::

        {
          "params":          {**params},
          "schema_version":  schema_version,
          "source_modality": source_modality,
          "feature_axis":    feature_axis,
          "tables":          {**tables},   # the canonical access path
          **tables,                        # also exposed at the top-level
                                           # for convenient downstream access
          "summary":         summary or {},
        }

    Every table is validated: must be a :class:`pandas.DataFrame` and
    must carry a stable ID either as its index name or as one of the
    reserved ID columns (``feature_id``, ``gene_id``, ``tx_id``,
    ``event_id``, ``site_id``, ``junction_id``, ``rbp``, ``target_id``,
    ``group``, ``group_a``, ``group_b``, ``feature1``, ``feature2``,
    ``module``). This is the addon §2.4 contract: tables in ``uns`` do
    not slice with ``obs`` / ``var``, so they must be self-identifying.
    """
    if not isinstance(tables, dict):
        raise TypeError(
            f"write_uns_payload: tables must be dict; got {type(tables).__name__}."
        )
    for tname, df in tables.items():
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"write_uns_payload: table {tname!r} must be a DataFrame; "
                f"got {type(df).__name__}."
            )
        idx_names = (
            list(df.index.names)
            if isinstance(df.index, pd.MultiIndex)
            else [df.index.name]
        )
        idx_named = any(n in _PAYLOAD_ID_COLS_OR_INDEX for n in idx_names if n is not None)
        has_id_col = any(c in _PAYLOAD_ID_COLS_OR_INDEX for c in df.columns)
        if not (idx_named or has_id_col):
            raise ValidationError(
                f"write_uns_payload: table {tname!r} lacks a stable ID. "
                f"Set the index name(s) to (any of) "
                f"{sorted(_PAYLOAD_ID_COLS_OR_INDEX)} or include such a column."
            )
    payload: dict[str, Any] = {
        "params": dict(params),
        "schema_version": str(schema_version),
        "source_modality": str(source_modality),
        "feature_axis": str(feature_axis),
        "tables": dict(tables),
        "summary": dict(summary or {}),
    }
    # Top-level convenience exposure (does not duplicate memory — same refs)
    for tname, df in tables.items():
        if tname not in payload:
            payload[tname] = df
    adata.uns[key_added] = payload


# ---------------------------------------------------------------------------
# Feature-summary mirror
# ---------------------------------------------------------------------------


def mirror_feature_summary(
    ldata: LongData,
    *,
    target_modality: str,
    summary: pd.DataFrame,
    columns: Iterable[str],
    prefix: Optional[str] = None,
) -> None:
    """Mirror selected columns of a result summary to a target modality's
    ``var``.

    The summary must be indexed by ``mod[target_modality].var_names`` (or
    reindex-able to it). Missing rows receive NaN. Existing columns of
    the same name are overwritten (re-running a tool overwrites the
    mirror, never accumulates duplicates).
    """
    target_ad = ldata.mod[target_modality]
    cols = list(columns)
    missing = [c for c in cols if c not in summary.columns]
    if missing:
        raise ValidationError(
            f"mirror_feature_summary: columns {missing!r} not in summary."
        )
    aligned = summary.reindex(target_ad.var_names)
    for col in cols:
        out_col = f"{prefix}_{col}" if prefix else col
        target_ad.var[out_col] = aligned[col].values


# ---------------------------------------------------------------------------
# Edge-table → varp
# ---------------------------------------------------------------------------


def edge_table_to_varp(
    adata: AnnData,
    *,
    edges: pd.DataFrame,
    key: str,
    feature_id_cols: tuple[str, str] = ("feature1", "feature2"),
    weight_col: str = "weight",
    symmetric: bool = True,
) -> None:
    """Convert a long-form edge list into a sparse ``adata.varp[key]``.

    Validates that every edge endpoint is in ``adata.var_names``;
    raises :class:`ValidationError` on any unknown endpoint (no silent
    drop, no creative reindexing). The output sparse matrix has shape
    ``(n_vars, n_vars)``; if ``symmetric=True`` (default) the lower
    triangle mirrors the upper.
    """
    c1, c2 = feature_id_cols
    if edges.empty:
        adata.varp[key] = sp.csr_matrix(
            (adata.n_vars, adata.n_vars), dtype=np.float32
        )
        return
    var_to_idx = {str(v): i for i, v in enumerate(adata.var_names)}
    rows = []
    cols = []
    data = []
    unknown = []
    for _, e in edges.iterrows():
        a = str(e[c1])
        b = str(e[c2])
        if a not in var_to_idx or b not in var_to_idx:
            unknown.append((a, b))
            continue
        w = float(e[weight_col]) if weight_col in e else 1.0
        rows.append(var_to_idx[a])
        cols.append(var_to_idx[b])
        data.append(w)
        if symmetric and a != b:
            rows.append(var_to_idx[b])
            cols.append(var_to_idx[a])
            data.append(w)
    if unknown:
        raise ValidationError(
            f"edge_table_to_varp: {len(unknown)} edge(s) reference features "
            f"not in adata.var_names (e.g. {unknown[:3]}). Use the uns "
            "edge-table path instead when the network is subset-specific."
        )
    M = sp.coo_matrix(
        (data, (rows, cols)),
        shape=(adata.n_vars, adata.n_vars),
        dtype=np.float32,
    ).tocsr()
    adata.varp[key] = M
