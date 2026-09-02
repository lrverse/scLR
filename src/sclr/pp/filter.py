"""Cell- and feature-level filtering for :class:`~sclr.LongData`.

:func:`filter_cells` thresholds on the ``gene`` modality and drops the
failing cells from **every** modality, preserving lrdata's shared-cell
invariant. :func:`filter_genes`, :func:`filter_transcripts` and
:func:`filter_junctions` rewrite one modality's feature axis and never
touch the cell axis.

None of them touches :attr:`~lrdata.LongData.catalog`: the catalog is the
annotated universe, not the currently-observed slice.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from anndata import AnnData

from lrdata import LongData
from sclr._resolvers import gene_modality, resolve_modality
from sclr.pp.qc import invalidate_qc
from sclr.pp._utils import (
    n_nonzero_per_col,
    n_nonzero_per_row,
    sum_per_col,
    sum_per_row,
)


# ---------------------------------------------------------------------------
# filter_cells
# ---------------------------------------------------------------------------


def filter_cells(
    ldata: LongData,
    *,
    min_genes: Optional[int] = None,
    min_counts: Optional[int] = None,
    min_full_length_ratio: Optional[float] = None,
    max_pct_mito: Optional[float] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Drop cells failing **any** active threshold, across all modalities.

    Each threshold defaults to ``None`` (inactive) and every bound is
    **inclusive**: a cell survives iff it satisfies ``value >= min_*`` /
    ``value <= max_*`` for every active threshold. A cell whose
    ``full_length_ratio`` or ``pct_mito`` is ``NaN`` fails that threshold.

    All thresholds are evaluated on ``ldata.mod["gene"]``. The resulting
    boolean mask is **positional**, and is applied unchanged to every
    modality — valid precisely because lrdata guarantees identical
    ``obs_names`` in identical order across modalities. That invariant is
    re-checked before anything is dropped (in-place subsetting bypasses
    ``AlignedModDict``, so a container desynced by an earlier manual edit
    would otherwise be silently mis-paired). ``ldata.update()`` afterwards
    refreshes the container-level ``obs`` / ``obsm`` / ``obsp`` / ``obsmap``.

    Per-cell QC columns written by :func:`compute_qc` stay correct — they
    are subset along with their cells. ``var``-level state everywhere
    (including :attr:`LongData.catalog`) is left untouched and therefore
    describes a superset of the surviving cells' features; re-run
    :func:`compute_qc` if you need cell counts per feature.

    .. note::

        :func:`scanpy.pp.filter_cells` advises *one* threshold per call.
        scLR deliberately combines all active thresholds with logical
        AND: a single call expressing the full filter is more readable
        and faster than four chained ``filter_cells`` calls. The
        relaxation is intentional, not an accidental deviation.

    Parameters
    ----------
    ldata
        Target :class:`LongData`.
    min_genes
        Minimum number of detected (count > 0) genes per cell. Computed on
        the fly from ``gene.X``; does not require :func:`compute_qc`.
    min_counts
        Minimum total gene counts per cell. Same: computed on the fly.
    min_full_length_ratio
        Minimum value of ``gene.obs['full_length_ratio']``. **Requires**
        :func:`compute_qc` (or upstream input) to have populated that
        column; raises :class:`ValueError` if absent.
    max_pct_mito
        Maximum allowed value of ``gene.obs['pct_mito']``. **Requires**
        :func:`compute_qc` to have populated ``pct_mito``.
    copy
        ``False`` (default) mutates ``ldata`` in place and returns
        ``None``; ``True`` returns a new :class:`LongData` and leaves the
        input untouched.

    Returns
    -------
    None or LongData
        ``None`` when ``copy=False``; new :class:`LongData` when
        ``copy=True``.

    Raises
    ------
    ValueError
        A computed-QC threshold is requested but the corresponding column
        is missing on ``gene.obs``; all cells are removed by the combined
        thresholds; or the modalities are no longer cell-aligned.
    """
    if copy:
        ldata = ldata.copy()

    gene = gene_modality(ldata)
    keep = np.ones(gene.n_obs, dtype=bool)

    if min_genes is not None:
        keep &= n_nonzero_per_row(gene.X) >= min_genes

    if min_counts is not None:
        keep &= sum_per_row(gene.X) >= min_counts

    if min_full_length_ratio is not None:
        _require_obs_col(gene, "full_length_ratio", "min_full_length_ratio")
        keep &= gene.obs["full_length_ratio"].to_numpy() >= min_full_length_ratio

    if max_pct_mito is not None:
        _require_obs_col(gene, "pct_mito", "max_pct_mito")
        keep &= gene.obs["pct_mito"].to_numpy() <= max_pct_mito

    n_keep = int(keep.sum())
    if n_keep == gene.n_obs:
        return ldata if copy else None
    if n_keep == 0:
        raise ValueError(
            f"filter_cells removed all {gene.n_obs} cells; loosen the "
            f"thresholds. Active: "
            f"min_genes={min_genes!r}, min_counts={min_counts!r}, "
            f"min_full_length_ratio={min_full_length_ratio!r}, "
            f"max_pct_mito={max_pct_mito!r}."
        )

    _apply_obs_mask(ldata, keep, reference=gene.obs_names)
    return ldata if copy else None


# ---------------------------------------------------------------------------
# feature filters
# ---------------------------------------------------------------------------


def filter_genes(
    ldata: LongData,
    *,
    min_cells: int = 3,
    min_counts: int = 5,
    min_prevalence: Optional[float] = None,
    whitelist_ir: bool = False,
    ir_biotype_keywords: tuple[str, ...] = (
        "retained_intron", "intron_retention",
    ),
    copy: bool = False,
) -> Optional[LongData]:
    """Drop genes failing the count thresholds (``gene`` modality only).

    Rewrites ``mod['gene'].var`` / ``.X`` only: the cell axis, every other
    modality and :attr:`LongData.catalog` are untouched. Per-cell QC columns
    written by :func:`compute_qc` (``n_genes``, ``total_counts_gene``,
    ``pct_mito``) summarise the gene matrix as it was, so dropping a gene
    invalidates them: they are **removed** with a :class:`UserWarning`
    rather than left to be read as if still true. Re-run
    :func:`compute_qc` if you need them.

    Parameters
    ----------
    ldata
        Target :class:`LongData`.
    min_cells
        Minimum number of cells with count > 0 (inclusive; ``>=``).
    min_counts
        Minimum total count across all cells (inclusive; ``>=``).
    min_prevalence
        Optional minimum fraction of cells (in ``[0, 1]``) with count > 0
        (inclusive; ``>=``). Off by default; redundant with ``min_cells``
        but expressed relative to ``n_obs``.
    whitelist_ir
        VASA-seq / total-RNA workflows want to PRESERVE intron-retained
        transcripts even when the host gene's count falls below
        threshold. When True, any gene that has at least one transcript
        with an IR-suggestive biotype (in ``ir_biotype_keywords``) is
        whitelisted — kept regardless of the count thresholds. Requires
        ``ldata.mod["transcript"].var["biotype"]`` and
        ``...var["gene_id"]``.
    ir_biotype_keywords
        Substrings (case-insensitive) that identify IR biotypes in
        ``tx.var["biotype"]``. Default covers GENCODE's
        ``retained_intron`` and informal ``intron_retention``.
    copy
        See :func:`filter_cells`.

    Returns
    -------
    None or LongData
        ``None`` when ``copy=False``; new :class:`LongData` when
        ``copy=True``.

    Raises
    ------
    ValueError
        No ``gene`` modality; ``min_prevalence`` outside ``[0, 1]``;
        ``whitelist_ir=True`` without the transcript modality or its
        ``biotype`` / ``gene_id`` columns; or every gene was removed.
    """
    if copy:
        ldata = ldata.copy()
    ad = gene_modality(ldata)
    keep_var = _count_keep_mask(
        ad,
        min_cells=min_cells,
        min_counts=min_counts,
        min_prevalence=min_prevalence,
        caller="filter_genes",
    )
    if whitelist_ir:
        keep_var |= _ir_whitelist(ldata, ad, ir_biotype_keywords)
    _apply_var_mask(ldata, ad, keep_var, caller="filter_genes")
    invalidate_qc(ldata, "gene", caller="pp.filter_genes")
    return ldata if copy else None


def filter_transcripts(
    ldata: LongData,
    *,
    min_cells: int = 3,
    min_counts: int = 5,
    min_prevalence: Optional[float] = None,
    drop_novel: bool = False,
    drop_sqanti: Optional[tuple[str, ...]] = None,
    sqanti_col: str = "sqanti_category",
    copy: bool = False,
) -> Optional[LongData]:
    """Drop transcripts failing **any** active threshold (``transcript`` only).

    Rewrites ``mod['transcript'].var`` / ``.X`` only. ``mod['gene']`` is
    **not** re-derived — call :func:`aggregate_tx_to_gene` if you want the
    gene matrix to reflect the post-filter transcript counts — and
    :attr:`LongData.catalog` is left alone, so ``catalog.transcripts`` /
    ``tx2junctions`` still describe the pre-filter universe. Per-cell QC
    columns from :func:`compute_qc` (``n_transcripts``,
    ``total_counts_transcript``, ``full_length_ratio``) are invalidated
    once a transcript is dropped, so they are **removed** with a
    :class:`UserWarning`; re-run :func:`compute_qc` if you need them.

    Parameters
    ----------
    ldata
        Target :class:`LongData`.
    min_cells
        Minimum number of cells in which the transcript is detected
        (count > 0; inclusive ``>=``). Default 3.
    min_counts
        Minimum total count across all cells (inclusive ``>=``). Default 5.
    min_prevalence
        Optional minimum fraction of cells (in ``[0, 1]``) where the
        transcript has count > 0 (inclusive ``>=``). Off by default.
    drop_novel
        If ``True``, additionally drop transcripts whose
        ``var['novel']`` is truthy (e.g. ``BambuTx*`` IDs from FLAMES).
    drop_sqanti
        Optional tuple of SQANTI3 categories to drop, e.g.
        ``("Antisense", "Intergenic")``. An empty tuple (like ``None``)
        drops nothing. Requires ``sqanti_col`` on the **transcript
        modality's var** — note :func:`sclr.tl.classify_sqanti` writes it
        to ``catalog.transcripts``, so it has to be mirrored across first
        (see Raises for the one-liner).
    sqanti_col
        Column name carrying the SQANTI category. Default
        ``"sqanti_category"``.
    copy
        See :func:`filter_cells`.

    Returns
    -------
    None or LongData
        ``None`` when ``copy=False``; new :class:`LongData` when
        ``copy=True``.

    Raises
    ------
    ValueError
        No ``transcript`` modality; ``min_prevalence`` outside ``[0, 1]``;
        ``drop_novel`` / ``drop_sqanti`` requested but the backing ``var``
        column is absent; or every transcript was removed.
    """
    if copy:
        ldata = ldata.copy()
    ad = resolve_modality(ldata, "transcript")
    keep_var = _count_keep_mask(
        ad,
        min_cells=min_cells,
        min_counts=min_counts,
        min_prevalence=min_prevalence,
        caller="filter_transcripts",
    )
    if drop_novel:
        keep_var &= ~_bool_var_col(
            ad, "novel", modality="transcript",
            caller="filter_transcripts", kwarg="drop_novel=True",
        )
    if drop_sqanti:
        if sqanti_col not in ad.var.columns:
            raise ValueError(
                f"filter_transcripts(drop_sqanti=...) requires "
                f"mod['transcript'].var[{sqanti_col!r}]. "
                f"tl.classify_sqanti(catalog, reference) writes the column to "
                f"catalog.transcripts, not to var; mirror it across with "
                f"ldata.mirror_catalog_columns('transcript', [{sqanti_col!r}])"
            )
        keep_var &= ~ad.var[sqanti_col].astype(str).isin(drop_sqanti).to_numpy()
    _apply_var_mask(ldata, ad, keep_var, caller="filter_transcripts")
    invalidate_qc(ldata, "transcript", caller="pp.filter_transcripts")
    return ldata if copy else None


def filter_junctions(
    ldata: LongData,
    *,
    min_cells: int = 3,
    min_counts: int = 5,
    canonical_only: bool = False,
    drop_novel: bool = False,
    copy: bool = False,
) -> Optional[LongData]:
    """Drop junctions failing **any** active threshold (``junction`` only).

    Rewrites ``mod['junction'].var`` / ``.X`` only; :attr:`LongData.catalog`
    is untouched, which is exactly what makes this filter **visible to
    :func:`compute_psi`**: ``catalog.events`` keeps referencing the dropped
    junction ids, so ``compute_psi`` warns about them and averages each
    event's inclusion / exclusion signal over the junctions that *remain*
    (an event that loses a whole side yields NaN). Re-running
    ``catalog.detect_events()`` does not help — the catalog is derived from
    the annotation, not from what survived here — so filter junctions
    conservatively when PSI is downstream. The per-cell ``n_junctions`` /
    ``total_counts_junction`` columns written by :func:`compute_qc` are
    invalidated as soon as a junction is dropped, so they are **removed**
    with a :class:`UserWarning`; re-run it if you need them.

    Parameters
    ----------
    ldata
        Target :class:`LongData`.
    min_cells
        Minimum number of cells with count > 0 (inclusive ``>=``).
    min_counts
        Minimum total count across all cells (inclusive ``>=``).
    canonical_only
        Keep only junctions whose ``var['canonical']`` is truthy.
    drop_novel
        Drop junctions whose ``var['novel']`` is truthy.
    copy
        See :func:`filter_cells`.

    Returns
    -------
    None or LongData
        ``None`` when ``copy=False``; new :class:`LongData` when
        ``copy=True``.

    Raises
    ------
    ValueError
        No ``junction`` modality; ``canonical_only`` / ``drop_novel``
        requested but the backing ``var`` column is absent; or every
        junction was removed.
    """
    if copy:
        ldata = ldata.copy()
    jc = resolve_modality(ldata, "junction")
    keep_var = _count_keep_mask(
        jc,
        min_cells=min_cells,
        min_counts=min_counts,
        min_prevalence=None,
        caller="filter_junctions",
    )
    if canonical_only:
        keep_var &= _bool_var_col(
            jc, "canonical", modality="junction",
            caller="filter_junctions", kwarg="canonical_only=True",
        )
    if drop_novel:
        keep_var &= ~_bool_var_col(
            jc, "novel", modality="junction",
            caller="filter_junctions", kwarg="drop_novel=True",
        )
    _apply_var_mask(ldata, jc, keep_var, caller="filter_junctions")
    invalidate_qc(ldata, "junction", caller="pp.filter_junctions")
    return ldata if copy else None


# ---------------------------------------------------------------------------
# shared internals
# ---------------------------------------------------------------------------


def _count_keep_mask(
    ad: AnnData,
    *,
    min_cells: int,
    min_counts: int,
    min_prevalence: Optional[float],
    caller: str,
) -> np.ndarray:
    """Detection / abundance keep-mask over ``ad.var`` (all bounds ``>=``)."""
    if min_prevalence is not None and not 0.0 <= min_prevalence <= 1.0:
        raise ValueError(
            f"{caller}: min_prevalence must be in [0, 1], got {min_prevalence!r}."
        )
    n_cells = n_nonzero_per_col(ad.X)
    keep = (n_cells >= min_cells) & (sum_per_col(ad.X) >= min_counts)
    if min_prevalence is not None:
        keep &= n_cells / max(ad.n_obs, 1) >= min_prevalence
    return keep


def _bool_var_col(
    ad: AnnData, col: str, *, modality: str, caller: str, kwarg: str
) -> np.ndarray:
    """Read a boolean flag column off ``ad.var``, or say which one is missing."""
    if col not in ad.var.columns:
        raise ValueError(
            f"{caller}({kwarg}) requires the {col!r} column on "
            f"mod[{modality!r}].var."
        )
    return ad.var[col].astype(bool).to_numpy()


def _ir_whitelist(
    ldata: LongData, gene_ad: AnnData, keywords: tuple[str, ...]
) -> np.ndarray:
    """Gene-axis mask: True where the gene owns an IR-biotype transcript."""
    if "transcript" not in ldata.mod:
        raise ValueError(
            "filter_genes(whitelist_ir=True) needs the transcript "
            "modality (to look up biotypes of host gene's transcripts)."
        )
    tx_var = ldata.mod["transcript"].var
    if "biotype" not in tx_var.columns or "gene_id" not in tx_var.columns:
        raise ValueError(
            "filter_genes(whitelist_ir=True) needs both "
            "tx.var['biotype'] and tx.var['gene_id']."
        )
    biotype = tx_var["biotype"].astype(str).str.lower()
    is_ir = np.zeros(len(tx_var), dtype=bool)
    for kw in keywords:
        is_ir |= biotype.str.contains(kw, na=False, regex=False).to_numpy()
    ir_gene_ids = pd.unique(tx_var.loc[is_ir, "gene_id"].astype(str))
    return np.asarray(pd.Index(gene_ad.var_names).astype(str).isin(ir_gene_ids))


def _apply_obs_mask(
    ldata: LongData, mask: np.ndarray, *, reference: pd.Index
) -> None:
    """Drop the cells corresponding to ``mask == False`` from every modality.

    ``mask`` is positional and was computed on a single modality, so every
    modality must still carry ``reference`` verbatim — verified here because
    ``_inplace_subset_obs`` bypasses ``AlignedModDict``'s own check and would
    otherwise mis-pair cells without a word. :meth:`LongData.update` then
    refreshes the container-level obs/obsm/obsp/obsmap.
    """
    for name, ad in ldata.mod.items():
        if ad.obs_names.equals(reference):
            continue
        if ad.n_obs != len(reference):
            detail = f"{ad.n_obs} cells against {len(reference)} on 'gene'"
        else:
            n_bad = int((ad.obs_names.to_numpy() != reference.to_numpy()).sum())
            detail = (
                f"same length, but {n_bad} of {len(reference)} positions "
                f"hold a different cell"
            )
        raise ValueError(
            f"filter_cells: modality {name!r} is not cell-aligned with "
            f"'gene' ({detail}). LongData's shared-cell invariant was broken "
            f"by an earlier in-place edit, and filtering positionally would "
            f"silently mis-pair cells. Reassign the modality "
            f"(ldata.mod[{name!r}] = ldata.mod[{name!r}]) to let "
            f"AlignedModDict realign it, then retry."
        )
    for ad in ldata.mod.values():
        ad._inplace_subset_obs(mask)
    ldata.update()


def _apply_var_mask(
    ldata: LongData, ad: AnnData, mask: np.ndarray, *, caller: str,
) -> None:
    """Drop the features corresponding to ``mask == False`` from one AnnData.

    A mask that keeps everything short-circuits — ``_inplace_subset_var``
    would otherwise rebuild ``X`` and every layer to produce the same object.
    A mask that keeps nothing raises instead of leaving a zero-feature
    modality for a downstream tool to trip over. ``ldata.update()`` then
    refreshes the container's global ``var``: left stale, the next modality
    assignment makes MuData see a filter and a rename at once and refuse.
    """
    n_keep = int(mask.sum())
    if n_keep == mask.size:
        return
    if n_keep == 0:
        raise ValueError(
            f"{caller} removed all {mask.size} features; loosen its thresholds."
        )
    ad._inplace_subset_var(mask)
    ldata.update()


def _require_obs_col(ad: AnnData, col: str, threshold_kw: str) -> None:
    if col not in ad.obs.columns:
        raise ValueError(
            f"filter_cells({threshold_kw}=...) requires gene.obs[{col!r}] — "
            f"run pp.compute_qc first."
        )
