"""Shared LongData / AnnData resolvers for ``pp`` and ``tl``.

This module is the **only** place that knows how to translate
container-level inputs (modality alias, layer name, ``groupby`` column,
``gene_id`` mapping) into concrete typed objects (AnnData, ndarray,
pandas.Series, dict[str, ndarray]). Most public ``pp.*`` and ``tl.*``
functions that need such a translation call into here, so the
validation messages, dispatch rules, and payload shapes stay
consistent. (A handful of callers do their own pre-flight checks
before reaching a resolver; new code should go through this module.)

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
:func:`resolve_group_labels`
    The same, as a stringified ndarray with unlabelled cells rejected —
    what every pairwise group test wants.
:func:`resolve_group_pairs`
    Build the comparison pair list with three contrast modes.
:func:`dense_subframe`
    Modality + column subset → dense ``float64`` DataFrame, selected on
    the source matrix so a wide modality is never densified whole.
:func:`mirror_obsm`
    Copy one ``obsm`` entry from the gene modality onto every other,
    so per-modality consumers can read it.
:func:`resolve_rbp_list`
    Built-in RBP list name (or list) → list of gene symbols.
:func:`write_uns_payload`
    Write the canonical addon §2.7 payload at ``adata.uns[key_added]``.
:func:`read_uns_payload`
    Read one back — the only supported access path, so a renamed
    table fails naming what is available instead of KeyError-ing
    inside a plot.
:func:`mirror_feature_summary`
    Mirror selected summary columns to a target modality's ``var``.
:func:`edge_table_to_varp`
    Sparse symmetric ``adata.varp[key]`` from a long-form edge table.
"""

from __future__ import annotations

from itertools import combinations
from collections.abc import Mapping
from typing import Any, Iterable, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData


__all__ = [
    "resolve_modality",
    "resolve_counts_matrix",
    "resolve_tx_gene_mapping",
    "resolve_gene_groups",
    "resolve_event_groups",
    "resolve_obs_groups",
    "resolve_group_labels",
    "resolve_group_pairs",
    "dense_subframe",
    "resolve_rbp_list",
    "write_uns_payload",
    "read_uns_payload",
    "mirror_feature_summary",
    "edge_table_to_varp",
    "mirror_obsm",
]


# ---------------------------------------------------------------------------
# Modality + counts
# ---------------------------------------------------------------------------


def resolve_modality(ldata: LongData, on: str) -> AnnData:
    """Return the modality AnnData by alias.

    Accepts any of the canonical modality keys (``gene``, ``transcript``,
    ``junction``, ``event``, ``apa``, ``tss``, ``tes``, ``editing``,
    ``gene_sr``). Raises :class:`ValueError` if absent.
    """
    if on not in ldata.mod:
        raise ValueError(
            f"modality {on!r} not present in this LongData (have: "
            f"{sorted(ldata.mod.keys())})."
        )
    return ldata.mod[on]


def gene_modality(ldata: LongData) -> AnnData:
    """The ``gene`` modality, or a :class:`ValueError` naming what is present.

    scLR assumes a ``gene`` modality nearly everywhere — QC metrics,
    ``obs`` group labels, and most result payloads live on it — but
    :class:`~lrdata.LongData` does not require one, so a container built
    by hand or subset down to ``transcript`` only would otherwise fail
    with a bare ``KeyError`` from whichever line happened to touch it
    first. This is the single place that assumption is stated and
    checked.
    """
    return resolve_modality(ldata, "gene")


def resolve_counts_matrix(
    adata: AnnData,
    counts_layer: Optional[str],
    *,
    caller: str,
    require_nonnegative_int: bool = True,
    allow_fractional: bool = False,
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

    ``allow_fractional=True`` keeps the non-negativity check but drops
    the integer one, for EM output (oarfish, lr_kallisto) that is counts
    by construction and fractional only because a multi-mapping read was
    split. **It must never be set from inside the library on a caller's
    behalf**: integrality is the one signal that catches a matrix
    normalised in place — the accident this gate exists for — so
    relaxing it has to be the user's stated intent, not an inference.
    """
    if counts_layer is None:
        X = adata.X
    else:
        if counts_layer not in adata.layers:
            raise ValueError(
                f"{caller}: counts_layer={counts_layer!r} not in "
                f"layers (have: {sorted(adata.layers.keys())})."
            )
        X = adata.layers[counts_layer]
    arr = X.toarray() if sp.issparse(X) else np.asarray(X)
    arr = arr.astype(np.float64, copy=True)
    if require_nonnegative_int:
        if np.any(arr < 0):
            raise ValueError(
                f"{caller}: counts must be non-negative; got min={float(arr.min())}."
            )
        # rtol=0 on purpose: numpy's default rtol=1e-5 makes the tolerance
        # proportional to the value, so a 0.5 deviation passes as
        # "integer-like" above ~1e5 while 3.7 is rejected. The gate has to
        # mean the same thing at every expression level.
        if (
            not allow_fractional
            and arr.size > 0
            and not np.allclose(arr, np.round(arr), rtol=0, atol=1e-9)
        ):
            bad = arr[~np.isclose(arr, np.round(arr), rtol=0, atol=1e-9)]
            raise ValueError(
                f"{caller}: counts_layer={counts_layer!r} contains "
                f"{bad.size} non-integer value(s) (e.g. {bad[0]!r}). "
                "Count-likelihood tests need whole counts — a proportion / "
                "log1p / clr layer is not a valid input. If this really is "
                "fractional EM output (oarfish, lr_kallisto), pass "
                "allow_fractional_counts=True to say so."
            )
    return arr


# ---------------------------------------------------------------------------
# Gene-id mapping
# ---------------------------------------------------------------------------


def resolve_tx_gene_mapping(
    ldata: LongData, *, caller: str = "resolve_tx_gene_mapping",
) -> pd.Series:
    """Series indexed by transcript var_name with gene_id values.

    Source priority:
      1. ``mod['transcript'].var['gene_id']`` (canonical, populated by
         every reader);
      2. ``ldata.catalog.transcripts['gene_id']`` (fallback if a user
         instantiated a LongData without populating the var column).

    ``caller`` prefixes the errors, so a mapping failure names the tool
    the user actually invoked rather than this helper.
    """
    tx = resolve_modality(ldata, "transcript")
    if "gene_id" in tx.var.columns:
        return tx.var["gene_id"].astype(str)
    if ldata.catalog is not None:
        cat = ldata.catalog
        if "gene_id" not in cat.transcripts.columns:
            raise ValueError(
                f"{caller}: catalog.transcripts lacks a 'gene_id' column."
            )
        mapping = cat.transcripts["gene_id"].reindex(tx.var_names)
        if mapping.isna().any():
            n_missing = int(mapping.isna().sum())
            raise ValueError(
                f"{caller}: {n_missing} transcript(s) not in "
                f"catalog.transcripts (e.g. "
                f"{list(mapping.index[mapping.isna()][:3])})."
            )
        return mapping.astype(str)
    raise ValueError(
        f"{caller}: cannot map transcripts to genes. Provide either "
        "mod['transcript'].var['gene_id'] or attach a TranscriptCatalog "
        "via ldata.catalog = ..."
    )


def resolve_gene_groups(tx_ad: AnnData) -> dict[str, np.ndarray]:
    """``gene_id`` → column-index array on a transcript AnnData.

    Insertion order is preserved (first occurrence of each gene_id),
    so downstream iteration order is deterministic.
    """
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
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
      3. ``ldata.mod['gene'].obs[groupby]`` — gene-canonical fallback.

    The returned Series is reindexed to the target modality's
    ``obs_names``. NaN propagated as ``pd.NA``.
    """
    target = modality if modality is not None else "gene"
    if target not in ldata.mod:
        raise ValueError(
            f"resolve_obs_groups: modality {target!r} not present."
        )
    target_ad = ldata.mod[target]
    target_index = target_ad.obs_names

    if groupby in ldata.obs.columns:
        series = ldata.obs[groupby]
        return series.reindex(target_index).rename(groupby)
    if groupby in target_ad.obs.columns:
        return target_ad.obs[groupby].copy().rename(groupby)
    gene_ad = ldata.mod["gene"]
    if groupby in gene_ad.obs.columns:
        series = gene_ad.obs[groupby]
        return series.reindex(target_index).rename(groupby)
    if not require:
        return None
    searched = [
        "ldata.obs",
        f"ldata.mod[{target!r}].obs",
        "ldata.mod['gene'].obs",
    ]
    raise ValueError(
        f"resolve_obs_groups: column {groupby!r} not found in any of "
        f"{searched}."
    )


def resolve_group_labels(
    ldata: LongData,
    groupby: str,
    *,
    caller: str,
    modality: Optional[str] = None,
) -> np.ndarray:
    """Resolve ``groupby`` to a per-cell array of **string** labels.

    The pairwise-test entry point. :func:`resolve_obs_groups` returns the
    column's own dtype; this adds the two invariants every group test
    depends on, so each test does not have to remember them:

    - **Stringified**, because :func:`resolve_group_pairs` emits ``str``
      pairs. An ``int`` or categorical column (a Leiden cluster id, say)
      would otherwise match no cell and the test would return an empty
      result table with no error at all.
    - **Unlabelled cells raise.** A ``NaN`` label would otherwise become
      a phantom ``"nan"`` group that enters the comparison list and the
      FDR denominator.

    ``caller`` names the calling tool in both error messages.
    """
    labels = resolve_obs_groups(
        ldata, groupby, modality=modality, require=False
    )
    target = modality if modality is not None else "gene"
    if labels is None:
        raise ValueError(
            f"{caller}: groupby={groupby!r} not found in ldata.obs, "
            f"mod[{target!r}].obs, or mod['gene'].obs."
        )
    n_missing = int(labels.isna().sum())
    if n_missing:
        raise ValueError(
            f"{caller}: obs[{groupby!r}] has {n_missing} cell(s) without a "
            f"group label on mod[{target!r}]. Drop or label them before "
            "testing."
        )
    return labels.astype(str).to_numpy()


def dense_subframe(
    ad, matrix, candidates: Sequence[str]
) -> pd.DataFrame:
    """Densify only the ``candidates`` columns of ``matrix``.

    ``matrix`` is any cells × ``ad.var_names`` array (``.X`` or a layer);
    ids absent from ``ad.var_names`` are dropped.
    Columns are selected on the *source* matrix, so a 20k-feature
    modality never has to be materialised as a dense cells × features
    float64 block just to read a few hundred candidate columns.
    """
    cand_index = pd.Index(candidates)
    pos = ad.var_names.get_indexer(cand_index)
    present = pos >= 0
    wanted, cols = cand_index[present], pos[present]
    sub = matrix[:, cols]
    if sp.issparse(sub):
        sub = sub.toarray()
    return pd.DataFrame(
        np.asarray(sub, dtype=np.float64),
        index=ad.obs_names, columns=wanted,
    )

def mirror_obsm(ldata: LongData, key: str = "spatial") -> None:
    """Replicate ``ldata.mod["gene"].obsm[key]`` onto every other modality, in place.

    Spatial coordinates are attached to a single modality (``gene``) by the
    reader, but per-modality spatial plots read each modality's own
    ``obsm``. This propagates the coords so plots / analyses on the
    ``transcript`` / ``junction`` / … modalities can position cells too.

    Silently no-ops when ``gene`` is absent or ``key`` is not on
    ``gene.obsm`` — chained pipelines call this after a coordinate-attach
    step but should not fail when coords are not present yet.

    Parameters
    ----------
    ldata
        Container to mutate. Every modality other than ``gene`` gets a
        **copy** of the array, so later edits to one modality's coords
        do not leak into the others.
    key
        ``obsm`` key to copy across. ``"spatial"`` is the scverse
        convention the spatial readers and plots use.
    """
    if "gene" not in ldata.mod:
        return
    gene = ldata.mod["gene"]
    if key not in gene.obsm:
        return
    coords = gene.obsm[key]
    for name, adata in ldata.mod.items():
        if name == "gene":
            continue
        adata.obsm[key] = coords.copy() if hasattr(coords, "copy") else coords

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

    When ``reference`` is provided with ``contrasts="pairwise"``, the
    call is interpreted as one-vs-rest.
    """
    labels_sorted = sorted({str(x) for x in labels if x is not None})
    if not labels_sorted:
        raise ValueError("resolve_group_pairs: no labels provided.")
    if isinstance(contrasts, str):
        if contrasts == "pairwise" and reference is None:
            return [(a, b) for a, b in combinations(labels_sorted, 2)]
        if contrasts == "pairwise" and reference is not None:
            if reference not in labels_sorted:
                raise ValueError(
                    f"resolve_group_pairs: reference={reference!r} not in "
                    f"labels={labels_sorted}."
                )
            return [(reference, g) for g in labels_sorted if g != reference]
        if contrasts == "one_vs_rest":
            if reference is None:
                raise ValueError(
                    "resolve_group_pairs: contrasts='one_vs_rest' requires reference=..."
                )
            if reference not in labels_sorted:
                raise ValueError(
                    f"resolve_group_pairs: reference={reference!r} not in "
                    f"labels={labels_sorted}."
                )
            return [(reference, g) for g in labels_sorted if g != reference]
        raise ValueError(
            f"resolve_group_pairs: unknown contrasts={contrasts!r}."
        )
    pairs = list(contrasts)
    label_set = set(labels_sorted)
    for a, b in pairs:
        if str(a) not in label_set or str(b) not in label_set:
            raise ValueError(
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
    target: Union[AnnData, LongData],
    key_added: str,
    *,
    params: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    source_modality: str,
    feature_axis: str,
    summary: Optional[dict[str, Any]] = None,
) -> None:
    """Write the canonical addon §2.7 payload.

    ``target`` is normally the modality the result belongs to. Pass the
    :class:`~lrdata.LongData` itself for a container-level result — what
    the ``bam`` derivations produce, since they depend on the catalog
    plus the raw BAM rather than on any one modality. Both are read back
    by :func:`read_uns_payload` (``modality=None`` for the latter).

    Resulting ``target.uns[key_added]`` shape::

        {
          "params":          {**params},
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
            raise ValueError(
                f"write_uns_payload: table {tname!r} lacks a stable ID. "
                f"Set the index name(s) to (any of) "
                f"{sorted(_PAYLOAD_ID_COLS_OR_INDEX)} or include such a column."
            )
    payload: dict[str, Any] = {
        "params": dict(params),
        "source_modality": str(source_modality),
        "feature_axis": str(feature_axis),
        "tables": dict(tables),
        "summary": dict(summary or {}),
    }
    # Top-level convenience exposure (does not duplicate memory — same refs)
    for tname, df in tables.items():
        if tname not in payload:
            payload[tname] = df
    target.uns[key_added] = payload


def read_uns_payload(
    ldata: LongData,
    key: str,
    *,
    caller: str,
    modality: Optional[str] = "gene",
    table: str = "results",
    require: bool = True,
    hint: str = "Run the sclr function that writes it first.",
) -> Optional[tuple[Mapping[str, Any], pd.DataFrame]]:
    """Read back a payload written by :func:`write_uns_payload`.

    The counterpart to the writer, and the only supported way to reach a
    ``tl`` result. Without it each consumer re-derives the access path,
    and a table or column rename on the writing side surfaces as a
    ``KeyError`` in a plot instead of an error naming what is available.

    Parameters
    ----------
    ldata, key, modality
        Locate ``ldata.mod[modality].uns[key]``, or the container-level
        ``ldata.uns[key]`` when ``modality`` is ``None`` — where the
        ``bam`` derivations and ``tl.rbp_association`` write.
    caller
        Public function name to prefix errors with.
    table
        Which entry of ``payload["tables"]`` to return. The top-level
        mirror the writer also sets is accepted, and a payload that is
        itself a bare DataFrame is treated as that table (hand-built
        results predate the contract).
    require
        ``False`` returns ``None`` when ``key`` is absent instead of
        raising — for plots that degrade to a partial figure. A payload
        that *is* present but malformed always raises.
    hint
        Appended to the missing-key error; name the producing function
        so the message stays actionable.

    Returns
    -------
    (payload, table) or None
    """
    uns = ldata.uns if modality is None else resolve_modality(ldata, modality).uns
    where = "uns" if modality is None else f"mod[{modality!r}].uns"
    if key not in uns:
        if not require:
            return None
        raise ValueError(
            f"{caller}: {where}[{key!r}] not found (have: "
            f"{sorted(map(str, uns))}). {hint}"
        )
    payload = uns[key]
    if isinstance(payload, pd.DataFrame):
        return {}, payload
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"{caller}: mod[{modality!r}].uns[{key!r}] is a "
            f"{type(payload).__name__}; expected the dict written by "
            "sclr.tl (or a bare DataFrame)."
        )
    tables = payload.get("tables")
    tables = tables if isinstance(tables, Mapping) else {}
    for source in (tables, payload):
        found = source.get(table)
        if isinstance(found, pd.DataFrame):
            return payload, found
    available = sorted(
        {str(t) for t in tables}
        | {str(k) for k, v in payload.items() if isinstance(v, pd.DataFrame)}
    )
    raise ValueError(
        f"{caller}: mod[{modality!r}].uns[{key!r}] has no table {table!r} "
        f"(have: {available})."
    )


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
        raise ValueError(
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
    raises :class:`ValueError` on any unknown endpoint (no silent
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
        raise ValueError(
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
