"""3' UTR length quantification for long-read single-cell data.

Long reads span full transcripts, giving direct access to each
isoform's 3' terminus (polyA site). Absent CDS / stop-codon coordinates
in the catalog, a *true* 3' UTR length (stop codon → polyA) cannot be
computed, so this module reports a **direction-correct proxy**: the
genomic distance from the gene's 5'-most bound to the isoform's 3'
terminus. This proxy grows as the isoform uses a more distal polyA (a
longer 3' UTR) and shrinks with proximal-polyA (3'-UTR-shortening)
usage.

The two steps are :func:`utr3_lengths` (per transcript, from the
catalog) then :func:`utr3_length_matrix` (per cell and gene, a
count-weighted mean over the gene's isoforms).

The proxy differs from a true 3' UTR length by a **per-gene constant**
(the arbitrary 5' anchor). That constant survives the weighted mean and
then cancels in any within-gene between-group contrast — so
``delta_utr3`` from :func:`sclr.tl.differential_utr3_length` (the
between-group difference of the per-cell medians) is a genuine shift in
polyA position, **positive = group A more distal = longer 3' UTR**,
even though the absolute values are not lengths. Never compare the
proxy across genes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from lrdata import LongData

from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
)


__all__ = ["utr3_lengths", "utr3_length_matrix"]


def utr3_lengths(
    ldata: LongData,
    *,
    key_added: str = "utr3_length",
    copy: bool = False,
) -> Optional[LongData]:
    """Compute a per-transcript 3' UTR length **proxy** from the catalog.

    Requires ``ldata.catalog`` to be set. For each transcript the proxy
    is the genomic distance from the gene's 5'-most bound to the
    isoform's 3' terminus — ``tx_end − gene_start`` on the + strand,
    ``gene_end − tx_start`` on the − strand — clipped at 0.

    **Direction convention (load-bearing): larger = more distal polyA =
    longer 3' UTR.** Every downstream consumer depends on it; in
    particular :func:`sclr.tl.differential_utr3_length` reports
    ``+delta`` as "group A has the longer 3' UTR".

    This is deliberately *not* a true CDS-anchored 3' UTR length: the
    catalog carries no stop codon, and being a genomic distance the
    value includes introns. For a fixed gene the 5' anchor is a
    constant, so the proxy differs from the true 3' UTR length by a
    per-gene offset only — that offset cancels in the between-group
    difference computed downstream, which is why the *delta* is
    interpretable even though the absolute value is not a length in the
    biological sense. Do not compare values across genes.

    Writes
    ------
    - ``mod["transcript"].var[key_added]`` — float64 column; **NaN** for
      transcripts absent from ``catalog.transcripts``, whose ``gene_id``
      is absent from ``catalog.genes``, or whose strand is neither
      ``"+"`` nor ``"-"``.
    - ``mod["transcript"].uns["utr3_source"][key_added]`` — a provenance
      string recording how the column was derived (this is a plain
      breadcrumb, not a ``write_uns_payload`` result payload).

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

    if ldata.catalog is None:
        raise ValueError(
            "pp.utr3_lengths: ldata.catalog is None. Attach a "
            "TranscriptCatalog via `ldata.catalog = "
            "TranscriptCatalog.from_gtf(...)` or pass "
            "build_catalog=True to the reader."
        )
    cat = ldata.catalog

    tx_ad = resolve_modality(ldata, "transcript")
    tx_ids = tx_ad.var_names.astype(str)

    tx_coords = cat.transcripts.loc[cat.transcripts.index.intersection(tx_ids)]
    anchors = cat.genes[["start", "end"]].reindex(
        tx_coords["gene_id"].astype(str).to_numpy()
    )
    strand = tx_coords["strand"].astype(str).to_numpy()
    lengths = np.where(
        strand == "+",
        tx_coords["end"].to_numpy(np.float64) - anchors["start"].to_numpy(np.float64),
        np.where(
            strand == "-",
            anchors["end"].to_numpy(np.float64)
            - tx_coords["start"].to_numpy(np.float64),
            np.nan,
        ),
    )
    np.clip(lengths, 0.0, None, out=lengths)

    tx_ad.var[key_added] = (
        pd.Series(lengths, index=tx_coords.index)
        .reindex(tx_ids)
        .to_numpy(dtype=np.float64)
    )

    tx_ad.uns.setdefault("utr3_source", {})[key_added] = (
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
    """Aggregate per-transcript UTR length proxies to a (cell × gene) matrix.

    For each (cell, gene) pair, computes the **count-weighted mean** of
    the proxies of that gene's isoforms — the weights are the raw
    transcript counts, so an isoform contributes in proportion to how
    often it was observed in that cell:

    .. math::

        \\bar{L}_{cg} = \\frac{\\sum_{t \\in g} c_{ct} \\cdot L_t}
                                {\\sum_{t \\in g} c_{ct}}

    where :math:`c_{ct}` is the count of transcript *t* in cell *c* and
    :math:`L_t` its proxy from :func:`utr3_lengths` (larger = more
    distal polyA / longer 3' UTR — the same direction carries through
    the average). Isoforms with a NaN proxy are excluded from **both**
    sums, so they neither shift the mean nor count toward the coverage
    threshold.

    Writes ``mod["gene"].layers[key_added]``, a dense
    (n_cells × n_genes) float64 array. An entry is **NaN — never 0 —**
    whenever the mean is undefined: total count over the gene's
    usable isoforms ``< min_total_count`` (this is what makes a
    low-coverage cell drop out of :func:`sclr.tl.differential_utr3_length`
    rather than bias it toward zero), the gene has no isoform with a
    known proxy, or the gene has no transcript at all in the transcript
    modality. Transcripts whose ``gene_id`` is absent from
    ``mod["gene"].var_names`` are silently skipped — the layer is
    defined on the gene modality's axis.

    Requires :func:`utr3_lengths` to have been run first (or the
    ``utr3_col`` to exist in ``mod["transcript"].var``).

    Parameters
    ----------
    ldata
        :class:`LongData` after :func:`utr3_lengths`.
    utr3_col
        Column in ``mod["transcript"].var`` holding the per-transcript
        proxies.
    layer
        Transcript count layer. ``None`` reads ``.X``. Fractional
        EM-estimated counts (oarfish, lr-kallisto) are accepted.
    min_total_count
        Per-(cell, gene) minimum total count over the usable isoforms.
        Below it the entry is NaN.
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

    tx_ad = resolve_modality(ldata, "transcript")
    gene_ad = gene_modality(ldata)

    if utr3_col not in tx_ad.var.columns:
        raise ValueError(
            f"pp.utr3_length_matrix: {utr3_col!r} not in "
            f"transcript.var columns. Run pp.utr3_lengths() first."
        )

    gene_groups = resolve_gene_groups(tx_ad)
    gene_pos = gene_ad.var_names.astype(str).get_indexer(list(gene_groups))
    utr3 = tx_ad.var[utr3_col].to_numpy(dtype=np.float64)

    # Fractional counts are legitimate here — EM quantifiers emit them.
    X = resolve_counts_matrix(
        tx_ad, layer, caller="pp.utr3_length_matrix",
        require_nonnegative_int=False,
    )

    utr3_mat = np.full((tx_ad.n_obs, gene_ad.n_vars), np.nan, dtype=np.float64)
    for gidx, tx_cols in zip(gene_pos, gene_groups.values()):
        if gidx < 0:
            continue
        cols = tx_cols[~np.isnan(utr3[tx_cols])]
        if cols.size == 0:
            continue
        counts = X[:, cols]
        total = counts.sum(axis=1)
        covered = total >= min_total_count
        if not covered.any():
            continue
        numerator = (counts[covered] * utr3[cols]).sum(axis=1)
        utr3_mat[covered, gidx] = numerator / total[covered]

    gene_ad.layers[key_added] = utr3_mat

    return ldata if copy else None
