"""Library-size, log, and compositional normalization.

Conventions
-----------
Verified against scanpy ``normalize_total`` / ``log1p`` and muon's
``prot.pp.clr``.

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
- All four write ``float32``. :func:`normalize_total` and :func:`log1p`
  keep the input's sparse/dense kind; :func:`normalize_clr` and
  :func:`normalize_proportion` are documented dense-output transforms.
- All four take a :class:`~sclr.LongData` and transform ``mod[modality]``.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData
from sclr.pp.qc import invalidate_qc

from sclr._resolvers import resolve_modality


# ---------------------------------------------------------------------------
# normalize_total — scanpy-compatible
# ---------------------------------------------------------------------------


def normalize_total(
    ldata: LongData,
    *,
    modality: str = "gene",
    target_sum: Optional[float] = 1e4,
    layer: Optional[str] = None,
    key_added: Optional[str] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Library-size-normalize counts per cell.

    Each cell row is rescaled so its sum equals ``target_sum``. Empty
    cells (row sum 0) stay zero. Matches :func:`scanpy.pp.normalize_total`
    on ``mod[modality]``.

    Parameters
    ----------
    ldata
        Target container; the transform runs on ``mod[modality]``.
    modality
        Which modality. Default ``"gene"``.
    target_sum
        Target per-cell sum. ``None`` → median of nonzero cell totals.
    layer
        Source AND destination. ``None`` (default) reads / writes ``.X``;
        a string reads / writes ``.layers[layer]`` (must exist).
        Output is ``float32`` and keeps the input's sparse/dense kind.
    key_added
        If given, also write the per-cell size factor
        (``original_total / target_sum``) into ``obs[key_added]``.
    copy
        Return a fresh copy of ``ldata`` with the modification, leaving
        the input untouched. With ``copy=False`` (default) the container
        is modified in place and ``None`` is returned.

    Raises
    ------
    ValueError
        ``target_sum=None`` and every cell has zero counts;
        ``layer`` specified but missing;
        ``modality`` absent from the LongData.
    """
    if copy:
        ldata = ldata.copy()
    _normalize_total_inplace(
        resolve_modality(ldata, modality), target_sum=target_sum,
        layer=layer, key_added=key_added,
    )
    if layer is None:
        invalidate_qc(ldata, modality, caller="pp.normalize_total")
    return ldata if copy else None


# ---------------------------------------------------------------------------
# log1p — scanpy-compatible
# ---------------------------------------------------------------------------


def log1p(
    ldata: LongData,
    *,
    modality: str = "gene",
    layer: Optional[str] = None,
    base: Optional[float] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Element-wise :math:`\\log(1+x)`.

    Matches :func:`scanpy.pp.log1p`: default modifies ``.X``; ``layer=``
    switches to a layer (read AND write). Output is ``float32`` and keeps
    the input's sparse/dense kind.

    ``ad.uns["log1p"] = {"base": base}`` is the "``.X`` is on a log
    scale" marker, and is therefore written **only** when ``layer is
    None`` — it carries no layer name, and
    :func:`normalize_proportion` reads it to refuse log-scaled ``.X``.
    Logging a layer leaves ``.X`` raw and so leaves the marker alone.

    The marker is a **warning**, not a lock: calling ``log1p`` twice on
    ``.X`` emits a :class:`UserWarning` and then logs again, giving
    ``log(1 + log(1 + x))``. There is no way to undo it — treat the
    warning as an error in a pipeline.

    Parameters
    ----------
    ldata, modality, layer, copy
        See :func:`normalize_total`.
    base
        Logarithm base. ``None`` (default) → natural log; pass e.g.
        ``base=2`` or ``base=10`` to rescale.

    Raises
    ------
    ValueError
        ``layer`` specified but missing; ``modality`` absent from the
        LongData.
    """
    if copy:
        ldata = ldata.copy()
    _log1p_inplace(resolve_modality(ldata, modality), layer=layer, base=base)
    if layer is None:
        invalidate_qc(ldata, modality, caller="pp.log1p")
    return ldata if copy else None


# ---------------------------------------------------------------------------
# normalize_clr — muon.prot.pp.clr style (X by default)
# ---------------------------------------------------------------------------


def normalize_clr(
    ldata: LongData,
    *,
    modality: str,
    layer: Optional[str] = None,
    axis: int = 1,
    pseudocount: float = 0.5,
    copy: bool = False,
) -> Optional[LongData]:
    """Aitchison centered log-ratio (CLR) transform.

    For each row (``axis=1``, default) or column (``axis=0``), compute
    :math:`\\log((x + p) / \\text{geom\\_mean}(x + p))`. Matches
    :func:`muon.prot.pp.clr` (``flavor="stoeckius"`` semantics):
    **default writes to ``.X``**, no separate output layer.

    The output is **always dense** ``float32``: :math:`\\log(0 + p)` is a
    finite nonzero number, so CLR destroys sparsity by construction.
    Peak memory is therefore ~12 bytes per matrix element.

    Parameters
    ----------
    ldata
        Target container; the transform runs on ``mod[modality]``.
    modality
        Which modality to normalize. Required — there is no useful
        default; which modality you CLR is biology-specific.
    layer
        Source AND destination, single kwarg (scanpy-style).
    axis
        ``1`` (default) → per-cell CLR (rows treated as compositions).
        ``0`` → per-feature CLR (across cells); unusual for scLR but
        included for parity.
    pseudocount
        Additive smoothing before log. Must be ``> 0`` if any input value
        is zero (else ``log(0)`` would diverge). Default ``0.5``.
    copy
        Return a fresh copy of ``ldata``; ``None`` is returned otherwise.

    Raises
    ------
    ValueError
        ``axis`` not in ``(0, 1)``;
        non-positive or NaN values remain after adding ``pseudocount``;
        ``modality`` absent from the LongData;
        ``layer`` specified but missing.
    """
    if copy:
        ldata = ldata.copy()
    _clr_inplace(
        resolve_modality(ldata, modality), layer=layer, axis=axis,
        pseudocount=pseudocount,
    )
    if layer is None:
        invalidate_qc(ldata, modality, caller="pp.normalize_clr")
    return ldata if copy else None


# ---------------------------------------------------------------------------
# normalize_proportion — INTENTIONAL deviation (writes to layer by default)
# ---------------------------------------------------------------------------


def normalize_proportion(
    ldata: LongData,
    *,
    modality: str = "transcript",
    from_layer: Optional[str] = None,
    to_layer: str = "proportion",
    pseudocount: float = 0.0,
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene compositional normalization (long-read transcript-specific).

    For each cell ``c`` and transcript ``t``::

        proportion[c, t] = (counts[c, t] + p)
                           / (Σ_{t' ∈ gene(t)} counts[c, t'] + p · n_tx(gene))

    where ``p = pseudocount`` and ``gene(t)`` is the gene that transcript
    ``t`` belongs to, read from ``var["gene_id"]``.

    **Undetected (cell, gene) pairs are written as 0.0, not NaN** — a
    cell with zero counts for a whole gene has no composition, and this
    writes zeros rather than NaN so that ``pseudocount=0`` preserves the
    input's sparsity pattern exactly and the layer stays a plain
    non-negative float block.

    Per *entry* that is ambiguous — ``0.0`` reads the same for "this
    isoform is 0% of its gene" as for "this gene was not detected here".
    Per *(cell, gene) block* it is not: a detected gene's transcripts
    sum to exactly 1 and an undetected gene's sum to exactly 0, so the
    distinction is fully recoverable from the layer alone, with no need
    to go back to the counts.
    :func:`sclr._stats._usage.nan_undetected_composition` is that
    decoder, and every consumer that averages or scores proportions
    across cells (:func:`sclr.tl.switch`,
    :func:`sclr.pp.highly_variable_isoforms`) runs it first. Anything
    reading this layer directly must do the same, or undetected cells
    will be averaged in as genuine zeros.

    ``pseudocount > 0`` gives every gene a uniform prior, so no block
    sums to 0 and the distinction is deliberately gone: the smoothing is
    itself a claim that undetected cells should count as uninformative
    rather than be dropped.

    **Intentional deviation from scanpy/muon convention.** Unlike
    :func:`normalize_total` / :func:`log1p` / :func:`normalize_clr` which
    default to overwriting ``.X``, this writes to ``to_layer`` and leaves
    ``.X`` untouched. Reason: ``.X`` holds raw transcript counts, which
    :func:`tl.dtu` and other statistical tests must consume directly;
    proportions are a different semantic object and cannot replace counts.

    Output is dense ``float32``. With ``pseudocount=0`` the zeros of the
    input are preserved exactly (a structural zero has a zero numerator),
    but the layer is still materialized dense because every downstream
    consumer indexes it as a dense block. With ``pseudocount > 0`` every
    entry becomes nonzero, so density is unavoidable.

    Parameters
    ----------
    ldata
        Target container; the transform runs on ``mod[modality]``.
    modality
        Which modality to normalize. Default ``"transcript"``. The
        ``gene_id`` mapping comes from that modality's ``var["gene_id"]``;
        the ``ldata.catalog`` fallback is only available for
        ``modality="transcript"``.
    from_layer
        Source. ``None`` (default) reads ``.X``; a string reads
        ``.layers[from_layer]``.
    to_layer
        Destination. Default ``"proportion"``. Always a layer — never ``.X``.
    pseudocount
        Additive smoothing, applied to both numerator and denominator.
        Default 0 (raw fractions). Must be ``>= 0``.
    copy
        Return a fresh copy of ``ldata``; with ``copy=False`` (default)
        the object is modified in place and ``None`` is returned.

    Raises
    ------
    ValueError
        No ``gene_id`` mapping available; ``from_layer`` missing;
        ``modality`` absent; ``pseudocount < 0``;
        ``from_layer=None`` while ``uns["log1p"]`` marks ``.X`` as
        log-scaled; the source contains negative or NaN values.
    """
    if copy:
        ldata = ldata.copy()
    adata = resolve_modality(ldata, modality)
    _proportion_inplace(
        adata,
        tx_gene_map=_gene_id_mapping(ldata, adata, modality=modality),
        from_layer=from_layer, to_layer=to_layer, pseudocount=pseudocount,
    )
    return ldata if copy else None


# ===========================================================================
# Private in-place workers
# ===========================================================================


def _normalize_total_inplace(
    adata: AnnData,
    *,
    target_sum: Optional[float],
    layer: Optional[str],
    key_added: Optional[str],
) -> None:
    """Apply library-size normalization in place."""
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

    # `out=` keeps the product in float64 and rounds once on store, so the
    # result is bit-identical to scaling a float64 copy of the whole matrix.
    if sp.issparse(x):
        x_new = x.tocsr(copy=True)
        scaled = np.empty(x_new.data.shape, dtype=np.float32)
        np.multiply(
            x_new.data, np.repeat(scale, np.diff(x_new.indptr)),
            out=scaled, casting="unsafe",
        )
        x_new.data = scaled
    else:
        arr = np.asarray(x)
        x_new = np.empty(arr.shape, dtype=np.float32)
        np.multiply(arr, scale[:, None], out=x_new, casting="unsafe")

    _write_xy(adata, x_new, layer=layer)
    if key_added is not None:
        adata.obs[key_added] = (cell_totals / target_sum).astype(np.float32)


def _log1p_inplace(adata: AnnData, *, layer: Optional[str], base: Optional[float]) -> None:
    if layer is None and "log1p" in adata.uns:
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
        out = np.log1p(np.asarray(x, dtype=np.float32))
        if base is not None:
            out /= np.float32(np.log(base))

    _write_xy(adata, out, layer=layer)
    if layer is None:
        adata.uns["log1p"] = {"base": base}


def _clr_inplace(
    adata: AnnData,
    *,
    layer: Optional[str],
    axis: int,
    pseudocount: float,
) -> None:
    if axis not in (0, 1):
        raise ValueError(f"normalize_clr: axis must be 0 or 1, got {axis!r}.")

    x = _read_xy(adata, layer=layer, caller="normalize_clr")
    # .astype always copies, so the in-place ufuncs below cannot touch the input.
    arr = (x.toarray() if sp.issparse(x) else np.asarray(x)).astype(np.float64)
    arr += pseudocount
    if not (arr > 0).all():
        raise ValueError(
            "normalize_clr: non-positive or NaN values after adding "
            "pseudocount; increase `pseudocount` or check for negative / "
            "missing input."
        )
    np.log(arr, out=arr)
    arr -= arr.mean(axis=axis, keepdims=True)
    _write_xy(adata, arr.astype(np.float32), layer=layer)


def _proportion_inplace(
    adata: AnnData,
    *,
    tx_gene_map: pd.Series,
    from_layer: Optional[str],
    to_layer: str,
    pseudocount: float,
) -> None:
    if pseudocount < 0:
        raise ValueError(
            f"normalize_proportion: pseudocount must be >= 0, got {pseudocount!r}."
        )
    # A log1p transform is non-negative, so the value check below cannot
    # catch it — key off the uns['log1p'] flag, which _log1p_inplace writes
    # only for .X.
    if from_layer is None and "log1p" in adata.uns:
        raise ValueError(
            "normalize_proportion: .X appears log1p-transformed "
            f"(uns['log1p']={adata.uns['log1p']!r}). Proportions require "
            "raw counts; pass from_layer= pointing at a counts layer, or "
            "recompute proportions before log-transforming."
        )

    x = _read_xy(adata, layer=from_layer, caller="normalize_proportion")
    is_sparse = sp.issparse(x)
    counts = x.tocsr() if is_sparse else np.asarray(x, dtype=np.float64)
    values = counts.data if is_sparse else counts
    if values.size and not (values >= 0).all():
        raise ValueError(
            "normalize_proportion: input contains negative or NaN values "
            f"(from_layer={from_layer!r}). Proportions require non-negative "
            "count data. Check that .X (or the specified layer) has not "
            "already been log- or CLR-transformed."
        )

    codes, genes = pd.factorize(tx_gene_map.to_numpy(), sort=False)
    # One entry per column, so `counts @ incidence` is the per-gene sum.
    incidence = sp.csr_matrix(
        (np.ones(adata.n_vars), codes, np.arange(adata.n_vars + 1)),
        shape=(adata.n_vars, len(genes)),
    )
    if is_sparse:
        gene_totals = np.asarray((counts @ incidence).todense())
    else:
        gene_totals = np.ascontiguousarray((incidence.T @ counts.T).T)
    if pseudocount:
        gene_totals += pseudocount * np.bincount(codes, minlength=len(genes))

    # `where=denom > 0` leaves the skipped entries at their numerator, which
    # is exactly the documented 0.0: a zero denominator needs pseudocount == 0
    # and a whole gene of zeros, so the numerator there is 0 too.
    if is_sparse and pseudocount == 0:
        # p == 0 preserves the input's zeros, so only the stored entries can
        # come out nonzero — divide those instead of a whole dense block, and
        # keep the result sparse. Densifying here was costing the layer
        # n_cells x n_transcripts floats regardless of how few were nonzero:
        # on a 98k-cell, 388k-transcript matrix at 0.15 % density that is
        # ~152 GB for values identical to a ~30 MB sparse layer.
        rows = np.repeat(np.arange(adata.n_obs), np.diff(counts.indptr))
        denom = gene_totals[rows, codes[counts.indices]]
        stored = np.zeros(denom.shape, dtype=np.float64)
        np.divide(counts.data, denom, out=stored, where=denom > 0)
        prop = sp.csr_matrix(
            (stored.astype(np.float32), counts.indices.copy(),
             counts.indptr.copy()), shape=adata.shape)
    else:
        numer = (counts.toarray() if is_sparse else counts).astype(np.float64)
        numer += pseudocount
        denom = gene_totals[:, codes]
        np.divide(numer, denom, out=numer, where=denom > 0)
        prop = numer.astype(np.float32)

    adata.layers[to_layer] = prop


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


def _gene_id_mapping(ldata: LongData, adata: AnnData, *, modality: str) -> pd.Series:
    """``var_name -> gene_id`` for the modality being normalized.

    Prefers ``adata.var['gene_id']``; falls back to the catalog, which
    only knows the transcript axis.
    """
    if "gene_id" in adata.var.columns:
        return adata.var["gene_id"].astype(str)
    if modality != "transcript":
        raise ValueError(
            f"pp.normalize_proportion: mod[{modality!r}] has no var['gene_id'], "
            "and the catalog gene_id fallback only covers the 'transcript' "
            "modality."
        )
    from sclr._resolvers import resolve_tx_gene_mapping

    return resolve_tx_gene_mapping(ldata, caller="pp.normalize_proportion")
