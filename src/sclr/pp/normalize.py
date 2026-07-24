"""Library-size, log, and compositional normalization.

Conventions
-----------
Verified against scanpy ``normalize_total`` / ``log1p`` and muon's
``prot.pp.clr`` / ``atac.pp.tfidf``.

- :func:`normalize_total`, :func:`log1p`, :func:`normalize_clr` follow
  the scanpy / muon convention: default writes to ``.X``, a single
  ``layer=`` kwarg switches both the source AND the destination to
  ``.layers[layer]``.
- :func:`normalize_proportion` is the one intentional deviation: it
  uses separate ``from_layer`` / ``to_layer`` and defaults to
  ``to_layer="proportion"`` (not ``.X``). Proportions and counts are
  different semantic objects — ``tl.dtu`` consumes counts and the
  atomic ``pl.isoform_*`` plots consume proportions, so they must
  coexist; we refuse to destroy ``.X``.
- All four accept ``Union[AnnData, LongData]``. Plain
  :class:`mudata.MuData` is rejected (no scLR modality contract to
  dispatch on).
"""

from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from mudata import MuData

from lrdata import LongData


# ---------------------------------------------------------------------------
# normalize_total — scanpy-compatible
# ---------------------------------------------------------------------------


def normalize_total(
    data: Union[AnnData, LongData],
    *,
    modality: str = "gene",
    target_sum: Optional[float] = 1e4,
    layer: Optional[str] = None,
    key_added: Optional[str] = None,
    inplace: bool = True,
    copy: bool = False,
) -> Union[AnnData, LongData, None]:
    """Library-size-normalize counts per cell.

    Each cell row is rescaled so its sum equals ``target_sum``. Empty
    cells (row sum 0) stay zero. Matches :func:`scanpy.pp.normalize_total`
    on the chosen AnnData.

    Parameters
    ----------
    data
        :class:`anndata.AnnData` — operate on it directly (scanpy-style).
        :class:`~sclr.LongData` — pick ``mod[modality]`` and operate on it.
    modality
        Which modality (LongData input only). Default ``"gene"``.
    target_sum
        Target per-cell sum. ``None`` → median of nonzero cell totals.
    layer
        Source AND destination. ``None`` (default) reads / writes ``.X``;
        a string reads / writes ``.layers[layer]`` (must exist).
    key_added
        If given, also write the per-cell size factor
        (``original_total / target_sum``) into ``ad.obs[key_added]``.
    inplace
        ``False`` is only supported for :class:`AnnData` input
        (matches scanpy: returns a dict of normalized matrices without
        modifying the AnnData).
    copy
        Return a fresh copy of ``data`` with the modification, leaving
        the input untouched. Not compatible with ``inplace=False``.

    Raises
    ------
    ValueError
        ``copy=True`` paired with ``inplace=False``;
        ``inplace=False`` with LongData input;
        ``target_sum=None`` and every cell has zero counts;
        ``layer`` specified but missing.
    TypeError
        ``data`` is a plain :class:`MuData` (not :class:`LongData`) or
        something else entirely.
    """
    if copy and not inplace:
        raise ValueError(
            "normalize_total: `copy=True` is not compatible with `inplace=False`."
        )

    if isinstance(data, AnnData):
        if copy:
            data = data.copy()
        result = _normalize_total_inplace(
            data, target_sum=target_sum, layer=layer,
            key_added=key_added, inplace=inplace,
        )
        if not inplace:
            return result
        return data if copy else None

    if isinstance(data, LongData):
        if not inplace:
            raise ValueError(
                "normalize_total: `inplace=False` is not supported for "
                "LongData input. Use `copy=True` to get a new LongData, or "
                "pass the AnnData directly (`ldata.mod['gene']`) for scanpy-style "
                "`inplace=False` semantics."
            )
        if copy:
            data = data.copy()
        if modality not in data.mod:

            raise ValueError("pp.normalize_total" + f" requires modality {modality!r}.")
        _normalize_total_inplace(
            data.mod[modality], target_sum=target_sum, layer=layer,
            key_added=key_added, inplace=True,
        )
        return data if copy else None

    if isinstance(data, MuData):
        raise TypeError(
            "normalize_total: got plain MuData; expected LongData or AnnData. "
            "Wrap with `LongData.from_mudata(mdata)` first."
        )
    raise TypeError(
        f"normalize_total: expected AnnData or LongData, got "
        f"{type(data).__name__}."
    )


# ---------------------------------------------------------------------------
# log1p — scanpy-compatible
# ---------------------------------------------------------------------------


def log1p(
    data: Union[AnnData, LongData],
    *,
    modality: str = "gene",
    layer: Optional[str] = None,
    base: Optional[float] = None,
    copy: bool = False,
) -> Union[AnnData, LongData, None]:
    """Element-wise :math:`\\log(1+x)`.

    Matches :func:`scanpy.pp.log1p`: default modifies ``.X``; ``layer=``
    switches to a layer (read AND write). Sets ``ad.uns["log1p"] = {"base": base}``
    after the transform to prevent accidental double-logging.

    Parameters
    ----------
    data, modality, layer, copy
        See :func:`normalize_total`.
    base
        Logarithm base. ``None`` (default) → natural log; pass e.g.
        ``base=2`` or ``base=10`` to rescale.
    """
    if isinstance(data, AnnData):
        if copy:
            data = data.copy()
        _log1p_inplace(data, layer=layer, base=base)
        return data if copy else None

    if isinstance(data, LongData):
        if copy:
            data = data.copy()
        if modality not in data.mod:

            raise ValueError("pp.log1p" + f" requires modality {modality!r}.")
        _log1p_inplace(data.mod[modality], layer=layer, base=base)
        return data if copy else None

    if isinstance(data, MuData):
        raise TypeError(
            "log1p: got plain MuData; expected LongData or AnnData."
        )
    raise TypeError(
        f"log1p: expected AnnData or LongData, got {type(data).__name__}."
    )


# ---------------------------------------------------------------------------
# normalize_clr — muon.prot.pp.clr style (X by default)
# ---------------------------------------------------------------------------


def normalize_clr(
    data: Union[AnnData, LongData],
    *,
    modality: Optional[str] = None,
    layer: Optional[str] = None,
    axis: int = 1,
    pseudocount: float = 0.5,
    inplace: bool = True,
    copy: bool = False,
) -> Union[AnnData, LongData, None]:
    """Aitchison centered log-ratio (CLR) transform.

    For each row (``axis=1``, default) or column (``axis=0``), compute
    :math:`\\log((x + p) / \\text{geom\\_mean}(x + p))`. Matches
    :func:`muon.prot.pp.clr` (``flavor="stoeckius"`` semantics):
    **default writes to ``.X``**, no separate output layer.

    Parameters
    ----------
    modality
        Required for :class:`LongData` input (there is no useful default —
        which modality you normalize is biology-specific). Ignored for
        :class:`AnnData` input.
    layer
        Source AND destination, single kwarg (scanpy-style).
    axis
        ``1`` (default) → per-cell CLR (rows treated as compositions).
        ``0`` → per-feature CLR (across cells); unusual for scLR but
        included for parity.
    pseudocount
        Additive smoothing before log. Must be ``> 0`` if any input value
        is non-positive (else ``log(0)`` would diverge). Default ``0.5``.

    Raises
    ------
    ValueError
        ``pseudocount`` leaves non-positive values in the input;
        ``modality`` missing for LongData input;
        ``copy=True`` with ``inplace=False``.
    """
    if copy and not inplace:
        raise ValueError(
            "normalize_clr: `copy=True` is not compatible with `inplace=False`."
        )

    if isinstance(data, AnnData):
        if copy:
            data = data.copy()
        result = _clr_inplace(
            data, layer=layer, axis=axis, pseudocount=pseudocount,
            inplace=inplace,
        )
        if not inplace:
            return result
        return data if copy else None

    if isinstance(data, LongData):
        if modality is None:
            raise ValueError(
                "normalize_clr: `modality` is required for LongData input."
            )
        if not inplace:
            raise ValueError(
                "normalize_clr: `inplace=False` is not supported for LongData."
            )
        if copy:
            data = data.copy()
        if modality not in data.mod:

            raise ValueError("pp.normalize_clr" + f" requires modality {modality!r}.")
        _clr_inplace(
            data.mod[modality], layer=layer, axis=axis,
            pseudocount=pseudocount, inplace=True,
        )
        return data if copy else None

    if isinstance(data, MuData):
        raise TypeError(
            "normalize_clr: got plain MuData; expected LongData or AnnData."
        )
    raise TypeError(
        f"normalize_clr: expected AnnData or LongData, got {type(data).__name__}."
    )


# ---------------------------------------------------------------------------
# normalize_proportion — INTENTIONAL deviation (writes to layer by default)
# ---------------------------------------------------------------------------


def normalize_proportion(
    data: Union[AnnData, LongData],
    *,
    modality: str = "transcript",
    from_layer: Optional[str] = None,
    to_layer: str = "proportion",
    pseudocount: float = 0.0,
    copy: bool = False,
) -> Union[AnnData, LongData, None]:
    """Per-gene compositional normalization (long-read transcript-specific).

    For each cell ``c`` and transcript ``t``::

        proportion[c, t] = (counts[c, t] + p)
                           / (Σ_{t' ∈ gene(t)} counts[c, t'] + p · n_tx(gene))

    where ``p = pseudocount`` and ``gene(t)`` is the gene that transcript
    ``t`` belongs to. Empty (cell, gene) pairs (gene total = 0) become 0.

    **Intentional deviation from scanpy/muon convention.** Unlike
    :func:`normalize_total` / :func:`log1p` / :func:`normalize_clr` which
    default to overwriting ``.X``, this writes to ``to_layer`` and leaves
    ``.X`` untouched. Reason: ``.X`` holds raw transcript counts, which
    :func:`tl.dtu` and other statistical tests must consume directly;
    proportions are a different semantic object and cannot replace counts.

    Output is dense ``float32`` — the per-gene aggregation breaks
    sparsity even on sparse input, so we don't pretend otherwise.

    Parameters
    ----------
    data
        :class:`AnnData` (must have ``var["gene_id"]``) or
        :class:`~sclr.LongData` (catalog fallback for the gene_id mapping).
    from_layer
        Source. ``None`` (default) reads ``.X``; a string reads ``.layers[from_layer]``.
    to_layer
        Destination. Default ``"proportion"``. Always a layer — never ``.X``.
    pseudocount
        Additive smoothing. Default 0 (raw fractions).

    Raises
    ------
    ValueError
        No gene_id mapping available; ``from_layer`` missing.
    ValueError
        ``modality`` not present (LongData input).
    """
    if isinstance(data, AnnData):
        if copy:
            data = data.copy()
        tx_gene_map = _gene_mapping_for_anndata(data, caller="normalize_proportion")
        _proportion_inplace(
            data, tx_gene_map=tx_gene_map, from_layer=from_layer,
            to_layer=to_layer, pseudocount=pseudocount,
        )
        return data if copy else None

    if isinstance(data, LongData):
        if copy:
            data = data.copy()
        if modality not in data.mod:

            raise ValueError("pp.normalize_proportion" + f" requires modality {modality!r}.")
        from sclr.pp.aggregate import _resolve_tx_gene_mapping
        tx_gene_map = _resolve_tx_gene_mapping(data)
        _proportion_inplace(
            data.mod[modality], tx_gene_map=tx_gene_map,
            from_layer=from_layer, to_layer=to_layer, pseudocount=pseudocount,
        )
        return data if copy else None

    if isinstance(data, MuData):
        raise TypeError(
            "normalize_proportion: got plain MuData; expected LongData or AnnData."
        )
    raise TypeError(
        f"normalize_proportion: expected AnnData or LongData, got "
        f"{type(data).__name__}."
    )


# ===========================================================================
# Private in-place workers
# ===========================================================================


def _normalize_total_inplace(
    adata: AnnData,
    *,
    target_sum: Optional[float],
    layer: Optional[str],
    key_added: Optional[str],
    inplace: bool,
):
    """Apply library-size normalization in place (or return matrix dict)."""
    x = _read_xy(adata, layer=layer, caller="normalize_total")
    cell_totals = _sum_axis1(x).astype(np.float64)

    if target_sum is None:
        nonzero = cell_totals[cell_totals > 0]
        if nonzero.size == 0:
            raise ValueError(
                "normalize_total: every cell has zero total counts; "
                "cannot infer target_sum from median."
            )
        target_sum = float(np.median(nonzero))

    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(cell_totals > 0, target_sum / cell_totals, 0.0)

    if sp.issparse(x):
        x_new = sp.csr_matrix(sp.diags(scale) @ x).astype(np.float32)
    else:
        x_new = (np.asarray(x) * scale[:, None]).astype(np.float32)

    if not inplace:
        return {"X": x_new, "norm_factor": (cell_totals / target_sum).astype(np.float32)}

    _write_xy(adata, x_new, layer=layer)
    if key_added is not None:
        adata.obs[key_added] = (cell_totals / target_sum).astype(np.float32)
    return None


def _log1p_inplace(adata: AnnData, *, layer: Optional[str], base: Optional[float]) -> None:
    if "log1p" in adata.uns:
        warnings.warn(
            f"log1p: AnnData has uns['log1p']={adata.uns['log1p']!r} — "
            f"appears already log-transformed.",
            UserWarning,
            stacklevel=3,
        )

    x = _read_xy(adata, layer=layer, caller="log1p")
    if sp.issparse(x):
        out = x.copy()
        out.data = np.log1p(out.data).astype(np.float32)
        if base is not None:
            out.data = (out.data / np.log(base)).astype(np.float32)
    else:
        out = np.log1p(np.asarray(x, dtype=np.float64)).astype(np.float32)
        if base is not None:
            out = (out / np.log(base)).astype(np.float32)

    _write_xy(adata, out, layer=layer)
    adata.uns["log1p"] = {"base": base}


def _clr_inplace(
    adata: AnnData,
    *,
    layer: Optional[str],
    axis: int,
    pseudocount: float,
    inplace: bool,
):
    if axis not in (0, 1):
        raise ValueError(f"normalize_clr: axis must be 0 or 1, got {axis!r}.")

    x = _read_xy(adata, layer=layer, caller="normalize_clr")
    arr = (x.toarray() if sp.issparse(x) else np.asarray(x)).astype(np.float64)
    arr = arr + pseudocount
    if (arr <= 0).any():
        raise ValueError(
            "normalize_clr: non-positive values after adding pseudocount; "
            "increase `pseudocount` or check for negative input."
        )
    log_arr = np.log(arr)
    log_geo_mean = log_arr.mean(axis=axis, keepdims=True)
    clr = (log_arr - log_geo_mean).astype(np.float32)

    if not inplace:
        return clr
    _write_xy(adata, clr, layer=layer)
    return None


def _proportion_inplace(
    adata: AnnData,
    *,
    tx_gene_map: pd.Series,
    from_layer: Optional[str],
    to_layer: str,
    pseudocount: float,
) -> None:
    # A log1p transform is non-negative, so the negative-value check below
    # cannot catch it — key off the uns['log1p'] flag that _log1p_inplace
    # writes. (Only meaningful when reading .X, which is what that flag
    # tracks.)
    if from_layer is None and "log1p" in adata.uns:
        raise ValueError(
            "normalize_proportion: .X appears log1p-transformed "
            f"(uns['log1p']={adata.uns['log1p']!r}). Proportions require "
            "raw counts; pass from_layer= pointing at a counts layer, or "
            "recompute proportions before log-transforming."
        )

    x = _read_xy(adata, layer=from_layer, caller="normalize_proportion")
    X_dense = (x.toarray() if sp.issparse(x) else np.asarray(x)).astype(np.float64)

    if (X_dense < 0).any():
        raise ValueError(
            "normalize_proportion: input contains negative values "
            f"(from_layer={from_layer!r}). Proportions require non-negative "
            "count data. Check that .X (or the specified layer) has not "
            "already been log- or CLR-transformed."
        )

    groups = pd.Index(tx_gene_map.values).unique()
    group_to_idx = {g: i for i, g in enumerate(groups)}
    feature_group_idx = np.fromiter(
        (group_to_idx[g] for g in tx_gene_map.values),
        dtype=np.int64,
        count=adata.n_vars,
    )
    n_groups = len(groups)
    group_sums = np.zeros((adata.n_obs, n_groups), dtype=np.float64)
    np.add.at(group_sums, (slice(None), feature_group_idx), X_dense)
    n_tx_per_group = np.bincount(feature_group_idx, minlength=n_groups).astype(np.float64)

    numer = X_dense + pseudocount
    denom = (
        group_sums[:, feature_group_idx]
        + pseudocount * n_tx_per_group[feature_group_idx][None, :]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        prop = np.where(denom > 0, numer / denom, 0.0)
    adata.layers[to_layer] = prop.astype(np.float32)


# ---------------------------------------------------------------------------
# tiny shared helpers
# ---------------------------------------------------------------------------


def _read_xy(adata: AnnData, *, layer: Optional[str], caller: str):
    if layer is None:
        return adata.X
    if layer not in adata.layers:
        raise ValueError(
            f"pp.{caller}: layer {layer!r} not found; available: "
            f"{sorted(adata.layers.keys())}."
        )
    return adata.layers[layer]


def _write_xy(adata: AnnData, x, *, layer: Optional[str]) -> None:
    if layer is None:
        adata.X = x
    else:
        adata.layers[layer] = x


def _sum_axis1(x) -> np.ndarray:
    if sp.issparse(x):
        return np.asarray(x.sum(axis=1)).ravel()
    return np.asarray(x).sum(axis=1)


def _gene_mapping_for_anndata(adata: AnnData, *, caller: str) -> pd.Series:
    if "gene_id" not in adata.var.columns:
        raise ValueError(
            f"pp.{caller}: AnnData input requires var['gene_id']. For LongData "
            f"input, the catalog can be used as a fallback."
        )
    return adata.var["gene_id"].astype(str)
