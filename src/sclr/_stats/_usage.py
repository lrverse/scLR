"""Per-cell and per-gene isoform-usage summaries.

Dominant transcript and its per-cell fraction, isoform entropy, the
undetected-block decoder for composition layers, and the coverage gate
that decides which genes are testable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._resolvers import require_layer

__all__ = [
    "dominant_fraction",
    "dominant_tx_per_gene",
    "gene_passes_coordination_filter",
    "isoform_entropy_per_cell_gene",
    "nan_undetected_composition",
]

_DOMINANT_COLS = [
    "dominant_tx_id", "dominant_tx_pos", "pooled_count", "pooled_total",
    "pooled_margin", "n_isoforms",
]


def _incidence(gene_groups: Mapping[str, np.ndarray], n_cols: int):
    """Return ``(gene_codes, incidence)`` for the columns of a transcript matrix.

    ``gene_codes`` gives each column's position in ``gene_groups`` (``-1``
    for a column outside every group); ``incidence`` is the
    ``(n_cols, n_genes)`` 0/1 CSR, with an empty row for such a column.
    """
    codes = np.full(n_cols, -1, dtype=np.int64)
    for code, idx in enumerate(gene_groups.values()):
        codes[idx] = code
    cols = np.flatnonzero(codes >= 0)
    inc = sp.csr_matrix(
        (np.ones(cols.size), (cols, codes[cols])), shape=(n_cols, len(gene_groups)),
    )
    return codes, inc


def _dense(X) -> np.ndarray:
    return np.asarray(X.toarray() if sp.issparse(X) else X, dtype=np.float64)


def nan_undetected_composition(
    proportions: np.ndarray, gene_groups: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Copy of a composition matrix with every all-zero ``(cell, gene)`` block set to NaN.

    :func:`sclr.pp.normalize_proportion` writes ``0.0`` where a cell never
    detected a gene; a block summing to exactly 0 therefore means "not
    measured", which NaN-aware statistics must not average in as zero.
    Blocks that sum to anything positive — a partial composition after
    filtering, or a pseudocount layer — are left as they are. Negative
    values (a centred layer) raise.
    """
    arr = np.array(proportions, dtype=np.float64, copy=True)
    n_cols = arr.shape[1]
    if np.nanmin(arr, initial=0.0) < 0.0:
        msg = (
            "the matrix is not a per-gene composition — it holds negative values "
            f"(min {float(np.nanmin(arr))!r}); pass the pp.normalize_proportion layer."
        )
        raise ValueError(msg)
    if not gene_groups or n_cols == 0:
        return arr
    codes, inc = _incidence(gene_groups, n_cols)
    cols = np.flatnonzero(codes >= 0)
    block = arr[:, cols]
    block[~(arr @ inc > 0)[:, codes[cols]]] = np.nan
    arr[:, cols] = block
    return arr


def dominant_tx_per_gene(
    tx_ad: AnnData, *, counts_layer: str | None, gene_groups: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Compute the dominant transcript of every gene on counts pooled over all cells.

    Indexed by ``gene_id`` with ``dominant_tx_id``, ``dominant_tx_pos``
    (position in the gene's transcript list), ``pooled_count``,
    ``pooled_total``, ``pooled_margin`` (``(top1 − top2) / total``) and
    ``n_isoforms``.
    """
    X = require_layer(tx_ad, counts_layer, modality="transcript")
    var_names = tx_ad.var_names
    pooled = np.asarray(X.sum(axis=0), dtype=np.float64).ravel()
    rows = {}
    for g, idx in gene_groups.items():
        p = pooled[idx]
        if p.size == 0:
            continue
        top = np.sort(p)[::-1]
        total = float(p.sum())
        margin = float((top[0] - top[1]) / max(total, 1.0)) if p.size > 1 else float(total > 0)
        pos = int(np.argmax(p))
        rows[g] = (str(var_names[idx[pos]]), pos, float(p[pos]), total, margin, int(p.size))
    dom = pd.DataFrame.from_dict(rows, orient="index", columns=_DOMINANT_COLS)
    dom.index.name = "gene_id"
    return dom


def _fractions(
    X, obs_names: pd.Index, gene_groups: Mapping[str, np.ndarray], dom: pd.DataFrame,
    min_total_count: int, genes: Sequence[str],
) -> pd.DataFrame:
    _codes, inc = _incidence(gene_groups, X.shape[1])
    totals = X @ inc
    totals = _dense(totals)
    gene_pos = {g: i for i, g in enumerate(gene_groups)}
    gi = np.array([gene_pos[g] for g in genes], dtype=np.int64)
    dom_cols = np.array(
        [gene_groups[g][int(dom.at[g, "dominant_tx_pos"])] for g in genes], dtype=np.int64,
    )
    tot = totals[:, gi]
    num = _dense(X[:, dom_cols]) if len(dom_cols) else np.empty((X.shape[0], 0))
    frac = np.where(tot >= min_total_count, num / np.maximum(tot, 1.0), np.nan)
    return pd.DataFrame(frac, index=obs_names, columns=list(genes))


def dominant_fraction(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: dict[str, np.ndarray],
    min_total_count: int = 3,
    genes: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the dominant transcript of every gene and each cell's fraction of it.

    Returns ``(dominant_tx, fractions)``: the :func:`dominant_tx_per_gene`
    table and a cells × ``genes`` frame (default: every gene; ids without
    transcripts are dropped), NaN where the cell's gene total is below
    ``min_total_count``.
    """
    X = require_layer(tx_ad, counts_layer, modality="transcript")
    dom = dominant_tx_per_gene(tx_ad, counts_layer=counts_layer, gene_groups=gene_groups)
    genes = list(dom.index) if genes is None else [g for g in genes if g in dom.index]
    return dom, _fractions(X, tx_ad.obs_names, gene_groups, dom, min_total_count, genes)


def isoform_entropy_per_cell_gene(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: dict[str, np.ndarray],
    min_total_count: int = 3,
    genes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Shannon entropy (nats) of isoform usage per (cell, gene); NaN below ``min_total_count``.

    Rounded to 12 decimals, so that cells holding the same counts in a
    different isoform order tie exactly in a rank test instead of being
    ordered by float64 summation noise.
    """
    X = require_layer(tx_ad, counts_layer, modality="transcript")
    codes, inc = _incidence(gene_groups, X.shape[1])
    cols = np.flatnonzero(codes >= 0)
    X, codes, inc = _dense(X[:, cols]), codes[cols], inc[cols]
    totals = X @ inc
    with np.errstate(divide="ignore", invalid="ignore"):
        p = X / totals[:, codes]
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    H = np.round(-(plogp @ inc), 12)
    H[totals < min_total_count] = np.nan
    all_genes = list(gene_groups)
    out = pd.DataFrame(H, index=tx_ad.obs_names, columns=all_genes)
    return out if genes is None else out.reindex(columns=list(genes))


def gene_passes_coordination_filter(
    tx_ad: AnnData,
    *,
    counts_layer: str | None,
    gene_groups: dict[str, np.ndarray],
    min_isoforms: int = 2,
    min_cells_expressed: int = 50,
    min_cells_multi_isoform: int = 20,
    min_cells_per_isoform: int = 10,
    min_isoforms_with_enough_cells: int = 2,
) -> tuple[list[str], pd.DataFrame]:
    """Genes with enough isoforms, cells and multi-isoform cells to test.

    A gene passes when it has ``min_isoforms`` isoforms, of which
    ``min_isoforms_with_enough_cells`` are each detected in
    ``min_cells_per_isoform`` cells, a total ≥ 1 in ``min_cells_expressed``
    cells and ≥ 2 isoforms detected in ``min_cells_multi_isoform`` cells.
    Returns ``(gene_ids, stats)`` with ``stats`` indexed by ``gene_id``
    (``n_isoforms``, ``n_cells_expressed``, ``n_cells_multi_isoform``,
    ``n_qualifying_isoforms``).
    """
    X = require_layer(tx_ad, counts_layer, modality="transcript")
    X_bin = sp.csc_matrix(sp.csc_matrix(X) > 0, dtype=np.int32)
    cells_per_isoform = np.asarray(X_bin.sum(axis=0)).ravel()
    rows = {}
    for gene_id, idx in gene_groups.items():
        if len(idx) < min_isoforms:
            continue
        n_qual = int(np.sum(cells_per_isoform[idx] >= min_cells_per_isoform))
        isoforms_per_cell = np.asarray(X_bin[:, idx].sum(axis=1)).ravel()
        n_expr = int(np.sum(isoforms_per_cell >= 1))
        n_multi = int(np.sum(isoforms_per_cell >= 2))
        if (
            n_qual >= min_isoforms_with_enough_cells
            and n_expr >= min_cells_expressed
            and n_multi >= min_cells_multi_isoform
        ):
            rows[gene_id] = (len(idx), n_expr, n_multi, n_qual)
    stats = pd.DataFrame.from_dict(
        rows, orient="index",
        columns=["n_isoforms", "n_cells_expressed", "n_cells_multi_isoform", "n_qualifying_isoforms"],
    )
    stats.index.name = "gene_id"
    return list(rows), stats
