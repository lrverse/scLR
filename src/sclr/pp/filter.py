"""Cell- and feature-level filtering for :class:`~sclr.LongData`.

All filters operate on the *gene* modality for thresholding (cells) or the
specified modality (transcripts / junctions), then propagate the kept
indices across modalities so cell alignment is preserved. The structural
:class:`TranscriptCatalog` is never touched — it represents the
annotated universe, not the currently-observed slice.
"""

from __future__ import annotations

from typing import Optional, Union

import mudata
import numpy as np
import pandas as pd
from anndata import AnnData

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.pp._utils import n_nonzero_per_col, n_nonzero_per_row, sum_per_col, sum_per_row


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
    """Drop cells failing **any** active threshold.

    Each threshold defaults to ``None`` (inactive). A cell survives iff it
    passes every active threshold. All thresholds are evaluated against
    ``ldata.mod["gene"]``; surviving cells are propagated to all other modalities
    by positional cell-order masking (consistent across modalities under
    lrdata's ``AlignedModDict`` invariant).

    .. note::

        :func:`scanpy.pp.filter_cells` advises *one* threshold per call
        ("Only provide one of the optional parameters ... per call").
        scLR deliberately combines all active thresholds with logical
        AND: in practice a single call expressing the full filter is
        more readable and faster than four chained ``filter_cells``
        calls. The relaxation is intentional, not an accidental
        deviation.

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
        ``False`` (default) mutates ``ldata`` in place; ``True`` returns a
        new :class:`LongData` and leaves the input untouched.

    Returns
    -------
    None or LongData
        ``None`` when ``copy=False``; new :class:`LongData` when
        ``copy=True``.

    Raises
    ------
    ValueError
        A computed-QC threshold is requested but the corresponding column
        is missing on ``gene.obs``, or all cells are removed by the
        combined thresholds.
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
        _require_obs_col(gene, "full_length_ratio", "filter_cells", "min_full_length_ratio")
        vals = gene.obs["full_length_ratio"].to_numpy()
        # NaN cells fail the threshold (np.nan >= x is False)
        keep &= np.nan_to_num(vals, nan=-np.inf) >= min_full_length_ratio

    if max_pct_mito is not None:
        _require_obs_col(gene, "pct_mito", "filter_cells", "max_pct_mito")
        vals = gene.obs["pct_mito"].to_numpy()
        # NaN cells fail the threshold (np.nan <= x is False)
        keep &= np.nan_to_num(vals, nan=np.inf) <= max_pct_mito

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

    _apply_obs_mask(ldata, keep)
    return ldata if copy else None


# ---------------------------------------------------------------------------
# filter_transcripts / filter_junctions
# ---------------------------------------------------------------------------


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
    """Drop transcripts failing **any** active threshold (transcript modality only).

    Parameters
    ----------
    min_cells
        Minimum number of cells in which the transcript is detected
        (count > 0). Default 3.
    min_counts
        Minimum total count across all cells. Default 5.
    min_prevalence
        Optional: minimum fraction of cells (in [0, 1]) where the
        transcript has count > 0. Off by default.
    drop_novel
        If ``True``, additionally drop transcripts whose
        ``var['novel']`` is truthy (e.g. ``BambuTx*`` IDs from FLAMES).
    drop_sqanti
        Optional tuple of SQANTI3 categories to drop, e.g.
        ``("Antisense", "Intergenic")``. Requires the
        ``sqanti_category`` column on transcript ``var`` (populated
        by :meth:`TranscriptCatalog.classify_sqanti`). Off by default.
    sqanti_col
        Column name carrying the SQANTI category. Default
        ``"sqanti_category"``.
    copy
        See :func:`filter_cells`.

    Notes
    -----
    Does NOT touch the catalog — the catalog represents the annotated
    universe, not the observed slice. Does NOT touch ``mod['gene']`` —
    re-aggregate via :func:`aggregate_tx_to_gene` if you want the gene
    matrix to reflect the post-filter transcript counts.

    Raises
    ------
    ValueError
        ``transcript`` modality not present.
    ValueError
        ``drop_sqanti`` requested but ``sqanti_col`` absent.
    """
    if "transcript" not in ldata.mod:

        raise ValueError("pp.filter_transcripts" + f" requires modality {'transcript'!r}.")
    return _filter_features(
        ldata,
        modality="transcript",
        min_cells=min_cells,
        min_counts=min_counts,
        min_prevalence=min_prevalence,
        drop_novel=drop_novel,
        novel_col="novel",
        drop_sqanti=drop_sqanti,
        sqanti_col=sqanti_col,
        copy=copy,
        caller="filter_transcripts",
    )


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
    """Drop genes failing the count thresholds (gene modality only).

    Parameters
    ----------
    min_cells, min_counts, min_prevalence
        Same semantics as :func:`filter_transcripts`.
    whitelist_ir
        VASA-seq / total-RNA workflows want to PRESERVE intron-retained
        transcripts even when the host gene's count falls below
        threshold. When True, any gene that has at least one transcript
        with an IR-suggestive biotype (in ``ir_biotype_keywords``) is
        whitelisted — kept regardless of the min_cells / min_counts
        thresholds. Requires ``ldata.mod["transcript"].var["biotype"]`` and
        ``ldata.mod["transcript"].var["gene_id"]``.
    ir_biotype_keywords
        Substrings (case-insensitive) that identify IR biotypes in
        ``tx.var["biotype"]``. Default covers GENCODE's
        ``retained_intron`` and informal ``intron_retention``.
    copy
        See :func:`filter_cells`.

    Raises
    ------
    ValueError
        ``gene`` modality not present (impossible under the LongData
        contract — but kept for symmetry).
    """
    if copy:
        ldata = ldata.copy()
    ad = gene_modality(ldata)
    keep_var = np.ones(ad.n_vars, dtype=bool)
    keep_var &= n_nonzero_per_col(ad.X) >= min_cells
    keep_var &= sum_per_col(ad.X) >= min_counts
    if min_prevalence is not None:
        if not 0.0 <= min_prevalence <= 1.0:
            raise ValueError(
                f"filter_genes: min_prevalence must be in [0, 1], got "
                f"{min_prevalence!r}."
            )
        prevalence = n_nonzero_per_col(ad.X).astype(float) / max(ad.n_obs, 1)
        keep_var &= prevalence >= min_prevalence
    if whitelist_ir:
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
        biotype_lower = tx_var["biotype"].astype(str).str.lower()
        ir_mask = pd.Series(False, index=tx_var.index)
        for kw in ir_biotype_keywords:
            ir_mask = ir_mask | biotype_lower.str.contains(kw, na=False, regex=False)
        ir_gene_ids = set(
            tx_var.loc[ir_mask.to_numpy(), "gene_id"].astype(str).tolist()
        )
        if ir_gene_ids:
            whitelist = np.asarray(
                pd.Index(ad.var_names).astype(str).isin(ir_gene_ids)
            )
            keep_var = keep_var | whitelist
    _apply_var_mask(ad, keep_var)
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
    """Drop junctions failing **any** active threshold (junction modality only).

    Parameters
    ----------
    min_cells, min_counts
        As in :func:`filter_transcripts`.
    canonical_only
        Keep only junctions whose ``var['canonical']`` is truthy.
    drop_novel
        Drop junctions whose ``var['novel']`` is truthy.
    copy
        See :func:`filter_cells`.

    Raises
    ------
    ValueError
        ``junction`` modality not present.
    """
    if "junction" not in ldata.mod:

        raise ValueError("pp.filter_junctions" + f" requires modality {'junction'!r}.")
    if copy:
        ldata = ldata.copy()
    jc = ldata.mod["junction"]
    keep_var = np.ones(jc.n_vars, dtype=bool)
    keep_var &= n_nonzero_per_col(jc.X) >= min_cells
    keep_var &= sum_per_col(jc.X) >= min_counts
    if canonical_only:
        if "canonical" not in jc.var.columns:
            raise ValueError(
                "filter_junctions(canonical_only=True) requires the "
                "'canonical' column on the junction modality's var."
            )
        keep_var &= jc.var["canonical"].astype(bool).to_numpy()
    if drop_novel:
        if "novel" not in jc.var.columns:
            raise ValueError(
                "filter_junctions(drop_novel=True) requires the 'novel' "
                "column on the junction modality's var."
            )
        keep_var &= ~jc.var["novel"].astype(bool).to_numpy()
    _apply_var_mask(jc, keep_var)
    return ldata if copy else None


# ---------------------------------------------------------------------------
# shared internals
# ---------------------------------------------------------------------------


def _filter_features(
    ldata: LongData,
    *,
    modality: str,
    min_cells: int,
    min_counts: int,
    min_prevalence: Optional[float],
    drop_novel: bool,
    novel_col: str,
    copy: bool,
    caller: str,
    drop_sqanti: Optional[tuple[str, ...]] = None,
    sqanti_col: str = "sqanti_category",
) -> Optional[LongData]:
    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[modality]
    keep_var = np.ones(ad.n_vars, dtype=bool)
    keep_var &= n_nonzero_per_col(ad.X) >= min_cells
    keep_var &= sum_per_col(ad.X) >= min_counts
    if min_prevalence is not None:
        if not 0.0 <= min_prevalence <= 1.0:
            raise ValueError(
                f"{caller}: min_prevalence must be in [0, 1], got {min_prevalence!r}."
            )
        prevalence = n_nonzero_per_col(ad.X).astype(float) / max(ad.n_obs, 1)
        keep_var &= prevalence >= min_prevalence
    if drop_novel:
        if novel_col not in ad.var.columns:
            raise ValueError(
                f"{caller}(drop_novel=True) requires the {novel_col!r} "
                f"column on {modality!r}.var."
            )
        keep_var &= ~ad.var[novel_col].astype(bool).to_numpy()
    if drop_sqanti:
        if sqanti_col not in ad.var.columns:
            raise ValueError(
                f"{caller}(drop_sqanti=...) requires the {sqanti_col!r} "
                f"column on {modality!r}.var. Run "
                f"catalog.classify_sqanti(reference_catalog) first."
            )
        drop_set = set(drop_sqanti)
        keep_var &= ~ad.var[sqanti_col].astype(str).isin(drop_set).to_numpy()
    _apply_var_mask(ad, keep_var)
    return ldata if copy else None


def _apply_obs_mask(ldata: LongData, mask: np.ndarray) -> None:
    """Drop the cells corresponding to ``mask == False`` from every modality.

    Uses AnnData's in-place subsetting (``_inplace_subset_obs``), then
    refreshes MuData's top-level obs/var indices via :meth:`update` so the
    container's view is consistent with the modalities.
    """
    with mudata.set_options(pull_on_update=False):
        for ad in ldata.mod.values():
            ad._inplace_subset_obs(mask)
        ldata.update()


def _apply_var_mask(ad: AnnData, mask: np.ndarray) -> None:
    """Drop the features corresponding to ``mask == False`` from one AnnData."""
    ad._inplace_subset_var(mask)


def _require_obs_col(ad: AnnData, col: str, fn_name: str, threshold_kw: str) -> None:
    if col not in ad.obs.columns:
        raise ValueError(
            f"{fn_name}({threshold_kw}=...) requires gene.obs[{col!r}] — "
            f"run pp.compute_qc first."
        )
