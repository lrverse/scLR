"""3' UTR length quantification for long-read single-cell data.

Long reads span full transcripts, giving direct access to each
isoform's 3' terminus (polyA site). Absent CDS / stop-codon coordinates
in the catalog, a *true* 3' UTR length (stop codon → polyA) cannot be
computed, so this module reports a **direction-correct proxy**: the
genomic distance from the gene's 5'-most bound to the isoform's 3'
terminus. This proxy grows as the isoform uses a more distal polyA (a
longer 3' UTR) and shrinks with proximal-polyA (3'-UTR-shortening)
usage. Because the 5' anchor is a per-gene constant, it cancels in the
between-group differences computed downstream, so the *delta* reported
by :func:`sclr.tl.differential_utr3_length` equals the shift in
weighted-average polyA position (positive = lengthening).

Per-transcript proxies are aggregated to a per-cell, per-gene
weighted-average matrix for downstream analysis.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from lrdata import LongData

from sclr._resolvers import gene_modality, resolve_counts_matrix


__all__ = ["utr3_lengths", "utr3_length_matrix"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def utr3_lengths(
    ldata: LongData,
    *,
    key_added: str = "utr3_length",
    copy: bool = False,
) -> Optional[LongData]:
    """Compute a per-transcript 3' UTR length proxy from the catalog.

    Requires ``ldata.catalog`` to be set. For each transcript the proxy
    is the genomic distance from the gene's 5'-most bound to the
    isoform's 3' terminus — ``tx_end − gene_start`` on the + strand,
    ``gene_end − tx_start`` on the − strand. This is a
    **direction-correct** proxy: it increases with distal-polyA (longer
    3' UTR) usage. It is *not* a true CDS-anchored 3' UTR length
    (the catalog carries no stop codon) and, being a genomic distance,
    includes introns; but for a fixed gene the 5' anchor is constant, so
    it differs from the true 3' UTR length only by a per-gene offset that
    cancels in the downstream between-group difference.

    The result is stored in ``ldata.mod["transcript"].var[key_added]``
    as a float column (NaN for transcripts whose annotation is missing).

    Parameters
    ----------
    ldata
        :class:`LongData` with a :class:`~lrdata.TranscriptCatalog`.
    key_added
        Column name in ``mod["transcript"].var``.
    copy
        When ``True``, return a copy. Otherwise mutate in-place.

    Returns
    -------
    LongData or None
    """
    if copy:
        ldata = ldata.copy()

    _check_catalog(ldata)
    cat = ldata.catalog

    tx_ad = ldata.mod["transcript"]
    tx_ids = tx_ad.var_names.astype(str)

    # Build per-transcript UTR length lookup from catalog.
    tx_coords = cat.transcripts[["gene_id", "chrom", "start", "end", "strand"]]
    gene_coords = cat.genes[["start", "end", "strand"]]
    utr3_map: dict[str, float] = {}

    for tx_id in tx_coords.index.intersection(tx_ids):
        row = tx_coords.loc[tx_id]
        gene_id = str(row["gene_id"])
        strand = str(row["strand"])
        if gene_id not in gene_coords.index:
            continue
        g_row = gene_coords.loc[gene_id]
        # Distance from the gene's 5'-most bound to the isoform's 3'
        # terminus — increases with distal-polyA (longer 3' UTR) usage.
        if strand == "+":
            utr3_len = float(row["end"]) - float(g_row["start"])
        elif strand == "-":
            utr3_len = float(g_row["end"]) - float(row["start"])
        else:
            continue
        utr3_len = max(0.0, utr3_len)
        utr3_map[tx_id] = utr3_len

    tx_ad.var[key_added] = np.array(
        [utr3_map.get(str(tid), np.nan) for tid in tx_ids],
        dtype=np.float64,
    )

    if "utr3_source" not in tx_ad.uns:
        tx_ad.uns["utr3_source"] = {}
    tx_ad.uns["utr3_source"][key_added] = (
        "catalog: gene-5'-anchored 3'-terminus distance "
        "(proxy; larger = more distal polyA / longer 3' UTR)"
    )

    return ldata if copy else None


def utr3_length_matrix(
    ldata: LongData,
    *,
    utr3_col: str = "utr3_length",
    layer: Optional[str] = None,
    min_total_count: float = 3.0,
    key_added: str = "utr3_length",
    copy: bool = False,
) -> Optional[LongData]:
    """Aggregate per-transcript UTR lengths to a per-cell, per-gene matrix.

    For each (cell, gene) pair, computes a counts-weighted average of
    the UTR lengths of the gene's detected isoforms:

    .. math::

        \\bar{L}_{cg} = \\frac{\\sum_{t \\in g} c_{ct} \\cdot L_t}
                                {\\sum_{t \\in g} c_{ct}}

    where :math:`c_{ct}` is the count of transcript *t* in cell *c* and
    :math:`L_t` is its 3' UTR length. Cells with total gene count below
    ``min_total_count`` receive NaN.

    The result is written to
    ``ldata.mod["gene"].layers[key_added]`` as a dense (n_cells × n_genes)
    float64 array.

    Requires :func:`utr3_lengths` to have been run first (or the
    ``utr3_col`` to exist in ``mod["transcript"].var``).

    Parameters
    ----------
    ldata
        :class:`LongData` after :func:`utr3_lengths`.
    utr3_col
        Column in ``mod["transcript"].var`` holding per-transcript UTR
        lengths.
    layer
        Transcript count layer. ``None`` reads ``.X``.
    min_total_count
        Per-cell, per-gene minimum total count. Cells below this
        threshold receive NaN for the gene.
    key_added
        Layer name in ``mod["gene"].layers``.
    copy
        When ``True``, return a copy.

    Returns
    -------
    LongData or None
    """
    if copy:
        ldata = ldata.copy()

    tx_ad = ldata.mod["transcript"]
    gene_ad = gene_modality(ldata)

    if utr3_col not in tx_ad.var.columns:
        raise ValueError(
            f"pp.utr3_length_matrix: {utr3_col!r} not in "
            f"transcript.var columns. Run pp.utr3_lengths() first."
        )
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "pp.utr3_length_matrix: transcript modality lacks "
            "var['gene_id']."
        )

    # Resolve counts (accept fractional — EM-estimated counts are common).
    X = resolve_counts_matrix(
        tx_ad, layer, caller="pp.utr3_length_matrix",
        require_nonnegative_int=False,
    )
    utr3 = tx_ad.var[utr3_col].to_numpy(dtype=np.float64)
    gene_ids = tx_ad.var["gene_id"].astype(str).to_numpy()
    gene_var_names = gene_ad.var_names.astype(str)

    # Build gene → column-index groups (aligned to transcript modality)
    tx_to_gene_idx: dict[str, int] = {}
    gene_col_map: dict[int, list[int]] = {}  # gene_var_idx → [tx_col_indices]
    for j, g in enumerate(gene_ids):
        if g in gene_var_names:
            gidx = gene_var_names.get_loc(g)
            tx_to_gene_idx[g] = gidx
            gene_col_map.setdefault(gidx, []).append(j)

    n_cells = tx_ad.n_obs
    n_genes = gene_ad.n_vars
    utr3_mat = np.full((n_cells, n_genes), np.nan, dtype=np.float64)

    for gidx, tx_cols in gene_col_map.items():
        sub_counts = X[:, tx_cols]  # (n_cells, n_isoforms)
        sub_utr3 = utr3[tx_cols]  # (n_isoforms,)
        valid = ~np.isnan(sub_utr3)
        if not valid.any():
            continue
        sub_counts = sub_counts[:, valid]
        sub_utr3 = sub_utr3[valid]
        total = sub_counts.sum(axis=1)
        mask = total >= min_total_count
        if not mask.any():
            continue
        numerator = (sub_counts[mask] * sub_utr3[None, :]).sum(axis=1)
        utr3_mat[mask, gidx] = numerator / total[mask]

    gene_ad.layers[key_added] = utr3_mat

    return ldata if copy else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_catalog(ldata: LongData) -> None:
    if ldata.catalog is None:
        raise ValueError(
            "pp.utr3_lengths: ldata.catalog is None. Attach a "
            "TranscriptCatalog via `ldata.catalog = "
            "TranscriptCatalog.from_gtf(...)` or pass "
            "build_catalog=True to the reader."
        )
