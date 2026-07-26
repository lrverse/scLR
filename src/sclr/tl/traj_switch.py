"""Per-gene isoform dominance switch along a continuous trajectory.

This is the **continuous-axis dual** of :func:`sclr.tl.switch` (which
handles only categorical ``along``). Where :func:`sclr.tl.switch` tests
"is the dominant transcript different between cell sub-groups A and B?",
``traj_switch`` tests "**along this pseudotime trajectory, does the
dominant transcript identity flip somewhere?**".

Algorithm — separation of concerns
----------------------------------
- **Detection** (rigorous, discrete): take the bottom
  ``early_quantile`` and top ``late_quantile`` of cells by pseudotime;
  pick the dominant transcript in each (``incumbent`` and
  ``challenger``); test their cell-level counts under a Beta-Binomial
  likelihood-ratio (pooled vs split). The χ² df-2 LRT gives the
  ``p_value`` field.

- **Localization** (data-adaptive, smoothed): only for genes whose
  dominance actually flipped, bin all in-lineage cells by pseudotime,
  compute per-bin mean ``π_challenger = challenger / (incumbent +
  challenger)``, apply Savitzky-Golay smoothing, and report the first
  pseudotime ``t*`` at which the smoothed curve crosses 0.5 upward.
  ``t*`` is the ``switch_point_pseudotime`` field. Significance plays no
  part in it.

The two concerns are **deliberately decoupled**: the p-value uses no
smoothing (so its degrees of freedom are honest), and the switch-point
estimate uses smoothing only as a visualisation/summary aid (it does
not influence significance).

Semantics — strict dominance flip only
--------------------------------------
"Switch" here means the **most-expressed transcript identity flips**.
If the early-half and late-half tops are the same transcript,
``is_switched`` is False — even if a sub-dominant pair (T_b vs T_c)
swapped silently underneath. This intentional rigidity keeps the
function distinct from :func:`sclr.tl.dtu` (which catches any
compositional shift) and the future :func:`sclr.tl.traj_dtu` (which
would catch any along-trajectory compositional shift).

Trajectory input — single column on ``obs``
-------------------------------------------
``pseudotime_key`` must be a numeric column on ``ldata.mod['gene'].obs``
(scanpy DPT, scVelo latent_time, etc.). Optional ``lineage_key`` is a
categorical column carrying a hard lineage assignment (one cell, one
lineage). Slingshot users with the per-lineage pseudotime matrix on
``obsm`` should pre-process — three lines of pandas
(``wts.idxmax(axis=1)`` for the lineage label, the corresponding
column of the pseudotime matrix for the per-cell pseudotime). The
function does not accept ``obsm`` matrices in v0.2.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.signal import savgol_filter
from scipy.stats import chi2

from sclr._resolvers import (
    gene_modality,
    resolve_gene_groups,
    resolve_modality,
    write_uns_payload,
)
from sclr._stats._models import bb_lrt_pooled_vs_split
from sclr._stats._testing import bh_fdr
from lrdata import LongData

__all__ = ["traj_switch"]


SmoothingMethod = Literal["savgol", "none"]

# Split-half needs enough cells on each half of each side that a
# two-parameter Beta-Binomial is fit to signal rather than to noise.
# Everything about the min_cells_per_gene_per_lineage floor follows from
# this one number — see the parameter docstring for the derivation.
_MIN_CELLS_PER_SPLIT_HALF = 5


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def traj_switch(
    ldata: LongData,
    pseudotime_key: str,
    *,
    lineage_key: Optional[str] = None,
    modality: str = "transcript",
    layer: Optional[str] = None,
    early_quantile: float = 0.3,
    late_quantile: float = 0.3,
    min_cells_per_gene_per_lineage: int = 40,
    min_gene_total_per_cell: int = 1,
    n_pseudotime_bins: int = 20,
    smoothing: SmoothingMethod = "savgol",
    smoothing_window: int = 7,
    smoothing_polyorder: int = 2,
    fdr_threshold: float = 0.05,
    random_state: int = 0,
    key_added: str = "traj_switch",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-(gene, lineage) dominance-flip test along a continuous trajectory.

    Parameters
    ----------
    ldata
        Container with a transcript modality and the trajectory metadata
        on ``ldata.mod['gene'].obs``.
    pseudotime_key
        Name of a **numeric** column on ``ldata.mod['gene'].obs`` carrying the
        pseudotime. Categorical / string columns are rejected (use
        :func:`sclr.tl.switch` for those).
    lineage_key
        Optional name of a **categorical / string** column on
        ``ldata.mod['gene'].obs`` carrying a hard lineage assignment. When
        given, the test runs independently per lineage and the result
        index gets a ``lineage`` level. When ``None``, all cells are
        treated as one synthetic lineage labelled ``"all"`` (the index
        still gets a 2-level shape — schema-stable downstream code).
        Numeric ``lineage_key`` is rejected.
    modality
        Source of the per-cell isoform counts. v0.2 only supports
        ``"transcript"`` (raises ``ValueError`` otherwise — the
        ``"event"`` modality has different incumbent/challenger
        semantics and is planned for a follow-up).
    layer
        Layer on ``ldata.mod['transcript']`` to read counts from. ``None`` (default)
        reads ``.X``.
    early_quantile, late_quantile
        The fraction of cells (per lineage) used as the "early" and
        "late" subsets for the BB-LRT. Cells are sorted by pseudotime
        within the lineage; ``early_quantile`` is taken from the
        bottom and ``late_quantile`` from the top. Their sum must be
        ``≤ 1`` (no overlap allowed). Defaults are ``0.3`` each (30 %
        early + 30 % late = 60 % of cells used in the test, the
        middle 40 % is excluded so the contrast is sharp).
    min_cells_per_gene_per_lineage
        Per-(gene, lineage) cell-count floor, default ``40``. After
        filtering to cells with ``gene_total ≥ min_gene_total_per_cell``
        (see next), the gene is skipped on that lineage when fewer than
        this many cells survive; the tally lands in
        ``summary['n_genes_skipped_per_lineage']``.

        The floor itself is validated at config time against
        ``ceil(10 / min(early_quantile, late_quantile))``. Derivation:
        the early subset holds ``early_quantile · n_cells`` cells,
        split-half halves it, and each half must hold at least
        ``5`` cells — below that a two-parameter Beta-Binomial is fit to
        noise. So ``early_quantile · n_cells / 2 ≥ 5``, i.e.
        ``n_cells ≥ 10 / early_quantile``; symmetrically for the late
        side, hence the ``min(...)``. At the default quantiles that
        minimum is ``ceil(10 / 0.3) = 34``, and the default floor of
        ``40`` sits above it with headroom.

        This floor is the most common reason ``traj_switch`` returns
        few or no rows: lower it (while keeping it ≥ the derived
        minimum, which means widening the quantiles too) or accept that
        those genes are too sparsely detected on that lineage.
    min_gene_total_per_cell
        A per-cell-per-gene filter applied *before* dominance pair
        selection. Cells with fewer than this many summed transcript
        counts for the gene are dropped from that gene's test (their
        compositional proportions would be noise-dominated). Default
        ``1`` keeps any cell with at least one read.
    n_pseudotime_bins
        Number of quantile bins used during switch-point localisation
        (the BB-LRT itself is unbinned). Default ``20``. Localisation
        is skipped on a gene if it has fewer than ``3 *
        n_pseudotime_bins`` cells after filtering — the switch_point
        column reports NaN in that case, ``is_switched`` is unaffected.
    smoothing
        ``"savgol"`` (default) applies :func:`scipy.signal.savgol_filter`
        to the per-bin ``π_challenger`` series before crossing detection;
        ``"none"`` uses the raw bin means.
    smoothing_window, smoothing_polyorder
        Forwarded to :func:`~scipy.signal.savgol_filter`. ``window``
        must be odd and ``> polyorder``. Auto-clamped down to the number
        of non-empty bins on genes that have fewer; the clamp is not
        warned per (gene, lineage) to avoid log spam.
    fdr_threshold
        BH-FDR threshold for the ``significant`` flag. BH is applied
        **per lineage stratum** (so each lineage gets honest local FDR
        rather than mixing strata).
    random_state
        Seed for the split-half partition that separates pair selection
        from the BB-LRT. Each (gene, lineage) derives its own stream by
        XOR-ing this seed with a BLAKE2b digest of ``"gene\\0lineage"``,
        so the split — and therefore every p-value — is bit-reproducible
        across runs, processes and machines, while remaining independent
        between genes. It is the only source of randomness in the
        function. Default ``0``.
    key_added
        Key written into ``ldata.mod['gene'].uns[key_added]``.
    copy
        Standard scLR semantics.

    Returns
    -------
    ``ldata`` (or a copy when ``copy=True``); ``None`` otherwise. The
    canonical result lives at
    ``ldata.mod['gene'].uns[key_added]['tables']['results']`` as a DataFrame
    with a 2-level MultiIndex ``(gene_id, lineage)`` and the following
    columns (every row carries every column; method-irrelevant fields
    are NaN, never absent):

    ``is_switched`` (bool)
        Dominance flipped between early and late subsets
        (``incumbent_isoform_id != challenger_isoform_id``), decided on
        the split-half *selection* half.
    ``switch_point_pseudotime`` (float)
        Pseudotime ``t*`` where the smoothed challenger π crosses 0.5
        upward. ``NaN`` if ``is_switched`` is False, or if localisation
        had too few bins / never crossed.
    ``incumbent_isoform_id`` (str)
        Dominant transcript in the early subset's selection half.
    ``challenger_isoform_id`` (str)
        Dominant transcript in the late subset's selection half
        (== incumbent when no flip).
    ``delta_pi`` (float)
        ``late_pi_challenger − early_pi_challenger`` on the
        (incumbent, challenger) sub-pool, measured on the split-half
        *test* half — the same cells the LRT statistic saw. ``NaN`` for
        non-switched rows and when that sub-pool has no reads.
    ``statistic`` (float)
        Beta-binomial pooled-vs-split LRT statistic (twice the NLL gap).
        ``NaN`` for non-switched rows, and for switched rows whose
        Beta-Binomial could not be fit (see ``summary``).
    ``p_value`` (float)
        χ² df=2 right-tail probability of ``statistic``. ``NaN``
        wherever ``statistic`` is NaN.
    ``p_adj`` (float)
        BH-FDR adjusted ``p_value``, applied **per lineage stratum**
        over the rows that have a finite ``p_value``. ``NaN`` elsewhere.
    ``significant`` (bool)
        ``p_adj < fdr_threshold``. False wherever ``p_adj`` is NaN.
    ``n_cells_early`` / ``n_cells_late`` (int)
        Per-(gene, lineage) early / late subset sizes (after the
        ``min_gene_total_per_cell`` filter).
    ``n_cells_lineage`` (int)
        Total cells with ``gene_total ≥ min_gene_total_per_cell`` in
        the lineage for this gene.
    ``incumbent_pi_at_early`` (float)
        Pooled fraction of the incumbent across all transcripts of the
        gene, over the whole early subset.
    ``challenger_pi_at_late`` (float)
        Pooled fraction of the challenger across all transcripts of the
        gene, over the whole late subset.
    ``test_used`` (str)
        Always ``"beta_binomial_lrt"`` in v0.2 (kept for forward
        compatibility with alternative test backends).

    A switched gene whose Beta-Binomial refuses to fit (the
    incumbent/challenger pair has fewer than two cells with a positive
    denominator on a side, or the optimizer diverges) still gets a row —
    with ``is_switched=True`` and NaN ``statistic`` / ``p_value`` /
    ``p_adj``. "Flip detected, not testable" is therefore always
    distinguishable from "tested, no flip"; neither is silently dropped.

    Beyond ``tables['results']`` the payload also exposes:

    - ``params`` — the resolved knob set actually used (every parameter
        cast to a JSON-safe type).
    - ``summary`` — counts dict with keys ``n_lineages_tested``,
        ``lineages``, ``n_cells_per_lineage``,
        ``n_cells_per_lineage_skipped``,
        ``n_genes_with_results_per_lineage``,
        ``n_genes_single_transcript``,
        ``n_genes_skipped_per_lineage`` (dropped by the per-gene cell
        floor), ``n_genes_bb_not_fit_per_lineage`` (row present, LRT not
        evaluable), ``n_switched_per_lineage``,
        ``n_significant_per_lineage``, ``n_total_rows``.
    - addon §2.7 envelope keys (``schema_version``, ``source_modality``,
        ``feature_axis``).

    Raises
    ------
    ValueError
        ``pseudotime_key`` not on ``gene.obs`` or non-numeric;
        ``lineage_key`` not on ``gene.obs`` or numeric;
        ``modality`` not ``"transcript"``;
        ``layer`` requested but absent;
        ``early_quantile + late_quantile > 1``;
        any quantile not in ``(0, 1]``;
        ``min_cells_per_gene_per_lineage`` below
        ``ceil(10 / min(early_quantile, late_quantile))``;
        ``min_gene_total_per_cell < 1``;
        ``smoothing_window`` ≤ ``smoothing_polyorder`` or not odd;
        ``n_pseudotime_bins < 3``;
        ``fdr_threshold`` not in ``(0, 1]``;
        ``lineage_key`` resolves to an entirely-NaN column.

    Warns
    -----
    UserWarning
        Per lineage, when its cell count is below
        ``min_cells_per_gene_per_lineage`` so that every gene in that
        lineage is skipped. The hint includes the actual cell count and
        which threshold to lower.
    UserWarning
        Once, when at least one lineage was iterated but the results
        table came out empty. The message names how many genes fell to
        each cause and which knob controls it.
    """
    if copy:
        ldata = ldata.copy()

    _validate_inputs(
        ldata=ldata,
        pseudotime_key=pseudotime_key,
        lineage_key=lineage_key,
        modality=modality,
        layer=layer,
        early_quantile=early_quantile,
        late_quantile=late_quantile,
        min_cells_per_gene_per_lineage=min_cells_per_gene_per_lineage,
        min_gene_total_per_cell=min_gene_total_per_cell,
        n_pseudotime_bins=n_pseudotime_bins,
        smoothing=smoothing,
        smoothing_window=smoothing_window,
        smoothing_polyorder=smoothing_polyorder,
        fdr_threshold=fdr_threshold,
    )

    tx_ad = ldata.mod['transcript']
    pt = gene_modality(ldata).obs[pseudotime_key].to_numpy(dtype=np.float64)
    pt_finite_mask = np.isfinite(pt)

    counts_dense = _materialise_counts(tx_ad, layer)
    tx_names = list(tx_ad.var_names.astype(str))
    gene_to_idx = resolve_gene_groups(tx_ad)
    # A single-transcript gene cannot flip; filter once rather than per
    # lineage so the count is reported once too.
    testable_genes = [
        (gene_id, idx) for gene_id, idx in gene_to_idx.items() if idx.size >= 2
    ]
    n_genes_single_transcript = len(gene_to_idx) - len(testable_genes)

    lineages, lineage_cell_masks, n_cells_per_lineage_skipped = _resolve_lineages(
        ldata=ldata,
        lineage_key=lineage_key,
        pt_finite_mask=pt_finite_mask,
        min_cells_per_gene_per_lineage=min_cells_per_gene_per_lineage,
    )

    rows: list[dict] = []
    n_genes_with_results = {L: 0 for L in lineages}
    n_genes_skipped = {L: 0 for L in lineages}
    n_genes_bb_not_fit = {L: 0 for L in lineages}
    for lineage in lineages:
        cell_indices = np.flatnonzero(lineage_cell_masks[lineage])
        # Sort all in-lineage cells by pseudotime once — every gene
        # re-uses this ordering after applying its own
        # min_gene_total_per_cell filter (a boolean mask preserves order).
        cell_indices = cell_indices[np.argsort(pt[cell_indices], kind="stable")]
        pt_sorted = pt[cell_indices]
        counts_sorted = counts_dense[cell_indices]

        for gene_id, tx_idx_array in testable_genes:
            row = _test_one_gene(
                gene_id=gene_id,
                lineage=lineage,
                tx_idx_array=tx_idx_array,
                tx_names=tx_names,
                pt_sorted=pt_sorted,
                counts_sorted=counts_sorted,
                early_quantile=early_quantile,
                late_quantile=late_quantile,
                min_cells_per_gene_per_lineage=min_cells_per_gene_per_lineage,
                min_gene_total_per_cell=min_gene_total_per_cell,
                n_pseudotime_bins=n_pseudotime_bins,
                smoothing=smoothing,
                smoothing_window=smoothing_window,
                smoothing_polyorder=smoothing_polyorder,
                random_state=random_state,
            )
            if row is None:
                n_genes_skipped[lineage] += 1
                continue
            rows.append(row)
            n_genes_with_results[lineage] += 1
            if row["is_switched"] and np.isnan(row["statistic"]):
                n_genes_bb_not_fit[lineage] += 1

    results_df = _assemble_results(rows, fdr_threshold=fdr_threshold)
    summary = _build_summary(
        lineages=lineages,
        lineage_cell_masks=lineage_cell_masks,
        n_cells_per_lineage_skipped=n_cells_per_lineage_skipped,
        n_genes_with_results=n_genes_with_results,
        n_genes_single_transcript=n_genes_single_transcript,
        n_genes_skipped=n_genes_skipped,
        n_genes_bb_not_fit=n_genes_bb_not_fit,
        results_df=results_df,
    )
    if lineages and results_df.empty:
        warnings.warn(
            _empty_result_hint(
                n_genes_single_transcript=n_genes_single_transcript,
                n_genes_skipped=n_genes_skipped,
                min_cells_per_gene_per_lineage=min_cells_per_gene_per_lineage,
            ),
            UserWarning,
            stacklevel=2,
        )

    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "pseudotime_key": pseudotime_key,
            "lineage_key": lineage_key,
            "modality": modality,
            "layer": layer,
            "early_quantile": float(early_quantile),
            "late_quantile": float(late_quantile),
            "min_cells_per_gene_per_lineage": int(min_cells_per_gene_per_lineage),
            "min_gene_total_per_cell": int(min_gene_total_per_cell),
            "n_pseudotime_bins": int(n_pseudotime_bins),
            "smoothing": smoothing,
            "smoothing_window": int(smoothing_window),
            "smoothing_polyorder": int(smoothing_polyorder),
            "fdr_threshold": float(fdr_threshold),
            "random_state": int(random_state),
        },
        tables={"results": results_df},
        source_modality=modality,
        feature_axis="gene",
        summary=summary,
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_inputs(
    *,
    ldata: LongData,
    pseudotime_key: str,
    lineage_key: Optional[str],
    modality: str,
    layer: Optional[str],
    early_quantile: float,
    late_quantile: float,
    min_cells_per_gene_per_lineage: int,
    min_gene_total_per_cell: int,
    n_pseudotime_bins: int,
    smoothing: str,
    smoothing_window: int,
    smoothing_polyorder: int,
    fdr_threshold: float,
) -> None:
    """Fail-fast validation. Every check raises ValueError; nothing silent."""
    if modality != "transcript":
        raise ValueError(
            f"tl.traj_switch: modality={modality!r}. v0.2 only supports "
            "modality='transcript'. The 'event' modality has different "
            "incumbent/challenger semantics (inclusion vs exclusion are the "
            "only two states, no top-K selection) and is planned for a "
            "follow-up release."
        )
    tx_ad = resolve_modality(ldata, "transcript")
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.traj_switch: transcript modality lacks var['gene_id']. "
            "Attach a catalog (or set the column manually) so transcripts "
            "can be grouped per gene."
        )
    if pseudotime_key not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"tl.traj_switch: pseudotime_key={pseudotime_key!r} not in "
            f"gene.obs.columns. Available (first 8): "
            f"{list(gene_modality(ldata).obs.columns)[:8]}..."
        )
    pt_col = gene_modality(ldata).obs[pseudotime_key]
    if not pd.api.types.is_numeric_dtype(pt_col):
        raise ValueError(
            f"tl.traj_switch: pseudotime_key={pseudotime_key!r} is dtype "
            f"{pt_col.dtype!r}; traj_switch requires a NUMERIC pseudotime "
            "column. For categorical sub-group switches use tl.switch."
        )
    if lineage_key is not None:
        if lineage_key not in gene_modality(ldata).obs.columns:
            raise ValueError(
                f"tl.traj_switch: lineage_key={lineage_key!r} not in "
                "gene.obs.columns. Available (first 8): "
                f"{list(gene_modality(ldata).obs.columns)[:8]}..."
            )
        lin_col = gene_modality(ldata).obs[lineage_key]
        if pd.api.types.is_numeric_dtype(lin_col):
            raise ValueError(
                f"tl.traj_switch: lineage_key={lineage_key!r} is numeric "
                f"(dtype {lin_col.dtype!r}). The lineage assignment must be "
                "categorical / string. Cast it first with "
                f"ldata.mod['gene'].obs['{lineage_key}'] = "
                f"ldata.mod['gene'].obs['{lineage_key}'].astype('category')."
            )
    if layer is not None and layer not in tx_ad.layers:
        raise ValueError(
            f"tl.traj_switch: layer={layer!r} not on transcript modality. "
            f"Available: {sorted(tx_ad.layers)}."
        )
    if not (0.0 < early_quantile <= 1.0):
        raise ValueError(
            f"tl.traj_switch: early_quantile={early_quantile!r} must be in (0, 1]."
        )
    if not (0.0 < late_quantile <= 1.0):
        raise ValueError(
            f"tl.traj_switch: late_quantile={late_quantile!r} must be in (0, 1]."
        )
    if early_quantile + late_quantile > 1.0:
        raise ValueError(
            f"tl.traj_switch: early_quantile + late_quantile = "
            f"{early_quantile + late_quantile:.3f} > 1.0 — the early and "
            "late subsets would overlap. Lower one of them so their sum is "
            "≤ 1 (default 0.3 + 0.3 = 0.6 with a 40 % middle exclusion "
            "zone gives the sharpest contrast)."
        )
    # Split-half halves each side, and each half must keep
    # _MIN_CELLS_PER_SPLIT_HALF cells. Derive the floor here so the user
    # discovers the constraint at config time, not silently per gene.
    smaller_q = min(early_quantile, late_quantile)
    required_min = int(np.ceil(2 * _MIN_CELLS_PER_SPLIT_HALF / smaller_q))
    if min_cells_per_gene_per_lineage < required_min:
        raise ValueError(
            f"tl.traj_switch: min_cells_per_gene_per_lineage="
            f"{min_cells_per_gene_per_lineage} is too small for "
            f"early_quantile={early_quantile} / late_quantile="
            f"{late_quantile}. Split-half needs ≥ {_MIN_CELLS_PER_SPLIT_HALF} "
            f"cells in each half of each side (≥ {2 * _MIN_CELLS_PER_SPLIT_HALF} "
            f"cells per side), so min_cells_per_gene_per_lineage must be ≥ "
            f"{required_min} (= ceil({2 * _MIN_CELLS_PER_SPLIT_HALF} / "
            "min(early, late))). Either raise the cell-count floor or widen "
            "the quantile fractions."
        )
    if min_gene_total_per_cell < 1:
        raise ValueError(
            f"tl.traj_switch: min_gene_total_per_cell="
            f"{min_gene_total_per_cell} < 1; a cell with zero gene reads "
            "has undefined isoform proportions."
        )
    if n_pseudotime_bins < 3:
        raise ValueError(
            f"tl.traj_switch: n_pseudotime_bins={n_pseudotime_bins} < 3; "
            "switch-point localisation needs at least three bins."
        )
    if smoothing not in ("savgol", "none"):
        raise ValueError(
            f"tl.traj_switch: smoothing={smoothing!r}; expected "
            "'savgol' or 'none'."
        )
    if smoothing == "savgol":
        if smoothing_window % 2 == 0:
            raise ValueError(
                f"tl.traj_switch: smoothing_window={smoothing_window} must be "
                "odd (Savitzky-Golay requirement)."
            )
        if smoothing_window <= smoothing_polyorder:
            raise ValueError(
                f"tl.traj_switch: smoothing_window={smoothing_window} must be "
                f"> smoothing_polyorder={smoothing_polyorder} (Savitzky-Golay "
                "requirement)."
            )
        if smoothing_polyorder < 0:
            raise ValueError(
                f"tl.traj_switch: smoothing_polyorder={smoothing_polyorder} "
                "must be ≥ 0."
            )
    if not (0.0 < fdr_threshold <= 1.0):
        raise ValueError(
            f"tl.traj_switch: fdr_threshold={fdr_threshold!r} must be in (0, 1]."
        )


def _materialise_counts(tx_ad, layer: Optional[str]) -> np.ndarray:
    """Dense ``cells × transcripts`` float64 array — read once, reused for all genes."""
    X = tx_ad.X if layer is None else tx_ad.layers[layer]
    if sp.issparse(X):
        X = X.toarray()
    # BB-LRT and π averaging both need float64; cast once.
    return np.asarray(X).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# Lineage routing
# ---------------------------------------------------------------------------


def _resolve_lineages(
    *,
    ldata: LongData,
    lineage_key: Optional[str],
    pt_finite_mask: np.ndarray,
    min_cells_per_gene_per_lineage: int,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, int]]:
    """Resolve the lineage iteration set.

    Returns
    -------
    lineages
        Ordered list of lineage labels actually iterated over (skipped
        ones are excluded). Single-lineage mode collapses to ``["all"]``.
    lineage_cell_masks
        ``lineage -> boolean mask`` over all cells. The mask already
        excludes cells with NaN pseudotime.
    n_cells_per_lineage_skipped
        ``lineage -> n_cells`` for any lineage that was *dropped*
        because its cell count fell below
        ``min_cells_per_gene_per_lineage``. Surfaces in summary.
    """
    if lineage_key is None:
        n_cells_in_lineage = int(pt_finite_mask.sum())
        if n_cells_in_lineage < min_cells_per_gene_per_lineage:
            warnings.warn(
                f"tl.traj_switch: only {n_cells_in_lineage} cells have a finite "
                f"pseudotime, below min_cells_per_gene_per_lineage="
                f"{min_cells_per_gene_per_lineage}. The result table will be "
                "empty. Check for NaN values in the pseudotime column or "
                "lower the threshold.",
                UserWarning,
                stacklevel=3,
            )
            return [], {}, {"all": n_cells_in_lineage}
        return ["all"], {"all": pt_finite_mask.copy()}, {}

    lin_col = gene_modality(ldata).obs[lineage_key]
    lin_present = lin_col.notna().to_numpy()
    lin_str = lin_col.astype(str).to_numpy()
    if isinstance(lin_col.dtype, pd.CategoricalDtype):
        # Declared category order keeps lineage ordering stable across runs.
        all_lineages_ordered = [str(c) for c in lin_col.dtype.categories]
    else:
        all_lineages_ordered = [str(v) for v in pd.unique(lin_str[lin_present])]

    if not all_lineages_ordered:
        raise ValueError(
            f"tl.traj_switch: lineage_key={lineage_key!r} has no non-NaN "
            "values; nothing to test."
        )

    kept_lineages: list[str] = []
    kept_masks: dict[str, np.ndarray] = {}
    skipped: dict[str, int] = {}
    for L in all_lineages_ordered:
        mask = lin_present & (lin_str == L) & pt_finite_mask
        n_cells_in_lineage = int(mask.sum())
        if n_cells_in_lineage < min_cells_per_gene_per_lineage:
            skipped[L] = n_cells_in_lineage
            warnings.warn(
                f"tl.traj_switch: lineage {L!r} has {n_cells_in_lineage} "
                "cells with finite pseudotime, below "
                f"min_cells_per_gene_per_lineage={min_cells_per_gene_per_lineage}; "
                "every gene in this lineage will be skipped. Lower the "
                "threshold or merge this lineage into a sibling.",
                UserWarning,
                stacklevel=3,
            )
            continue
        kept_lineages.append(L)
        kept_masks[L] = mask
    return kept_lineages, kept_masks, skipped


# ---------------------------------------------------------------------------
# Per-(gene, lineage) test
# ---------------------------------------------------------------------------


def _split_half_rng(*, gene_id: str, lineage: str, random_state: int):
    """Deterministic per-(gene, lineage) generator derived from ``random_state``.

    Python's builtin ``hash()`` is salted per process, so a stable digest
    is used instead — otherwise the split, and hence the p-value, would
    change between runs of the same code on the same data.
    """
    digest = hashlib.blake2b(
        f"{gene_id}\x00{lineage}".encode(), digest_size=8
    ).digest()
    seed = (int(random_state) ^ int.from_bytes(digest, "little")) & 0xFFFF_FFFF
    return np.random.default_rng(seed)


def _pooled_fraction(counts_block: np.ndarray, tx_local: int) -> float:
    """Share of ``tx_local`` in the total counts of ``counts_block``.

    NaN when the block holds no reads at all — an undefined proportion is
    reported as undefined, never as 0.
    """
    total = float(counts_block.sum())
    if total <= 0.0:
        return float("nan")
    return float(counts_block[:, tx_local].sum() / total)


def _test_one_gene(
    *,
    gene_id: str,
    lineage: str,
    tx_idx_array: np.ndarray,
    tx_names: list[str],
    pt_sorted: np.ndarray,
    counts_sorted: np.ndarray,
    early_quantile: float,
    late_quantile: float,
    min_cells_per_gene_per_lineage: int,
    min_gene_total_per_cell: int,
    n_pseudotime_bins: int,
    smoothing: str,
    smoothing_window: int,
    smoothing_polyorder: int,
    random_state: int,
) -> Optional[dict]:
    """Run the BB-LRT + switch-point localisation for one (gene, lineage).

    Returns a single result dict, or ``None`` when the gene has fewer
    than ``min_cells_per_gene_per_lineage`` cells left after the
    per-cell gene-total filter — the one and only skip path, tallied by
    the caller. A returned row may carry ``is_switched=False`` (a
    recorded *negative*) or ``is_switched=True`` with a NaN statistic
    (flip detected, Beta-Binomial not fittable); neither is a skip.
    """
    counts_gene = counts_sorted[:, tx_idx_array]
    valid_cells_mask = counts_gene.sum(axis=1) >= min_gene_total_per_cell
    n_valid = int(valid_cells_mask.sum())
    if n_valid < min_cells_per_gene_per_lineage:
        return None

    # pt_sorted is ascending over the whole lineage and a boolean mask
    # preserves order, so counts_v / pt_v stay pseudotime-ordered.
    counts_v = counts_gene[valid_cells_mask]
    pt_v = pt_sorted[valid_cells_mask]

    n_early = max(1, int(round(n_valid * early_quantile)))
    n_late = max(1, int(round(n_valid * late_quantile)))
    # When early_quantile + late_quantile == 1 and both sides round up,
    # the two slices would overlap by one cell; clamp the early side.
    # _validate_inputs guarantees the clamped n_early and n_late are both
    # ≥ 2 * _MIN_CELLS_PER_SPLIT_HALF, so each split half stays large
    # enough for the Beta-Binomial.
    n_early = min(n_early, n_valid - n_late)

    early_counts = counts_v[:n_early]
    late_counts = counts_v[n_valid - n_late:]

    # Split-half avoids post-selection bias: one random half picks the
    # (incumbent, challenger) pair, the other tests it.
    rng_split = _split_half_rng(
        gene_id=gene_id, lineage=lineage, random_state=random_state,
    )
    early_idx = rng_split.permutation(n_early)
    late_idx = rng_split.permutation(n_late)
    half_early = n_early // 2
    half_late = n_late // 2

    early_sum = early_counts[early_idx[:half_early]].sum(axis=0)
    late_sum = late_counts[late_idx[:half_late]].sum(axis=0)
    incumbent_local = int(np.argmax(early_sum))
    challenger_local = int(np.argmax(late_sum))

    row = {
        "gene_id": gene_id,
        "lineage": lineage,
        "incumbent_isoform_id": tx_names[int(tx_idx_array[incumbent_local])],
        "challenger_isoform_id": tx_names[int(tx_idx_array[challenger_local])],
        "n_cells_early": int(n_early),
        "n_cells_late": int(n_late),
        "n_cells_lineage": int(n_valid),
        "test_used": "beta_binomial_lrt",
        "is_switched": incumbent_local != challenger_local,
        "switch_point_pseudotime": np.nan,
        "delta_pi": np.nan,
        "statistic": np.nan,
        "p_value": np.nan,
        "incumbent_pi_at_early": _pooled_fraction(early_counts, incumbent_local),
        "challenger_pi_at_late": _pooled_fraction(late_counts, challenger_local),
    }
    if not row["is_switched"]:
        return row

    # Test half — independent of the selection half.
    test_early = early_counts[early_idx[half_early:]]
    test_late = late_counts[late_idx[half_late:]]
    k_early = test_early[:, challenger_local]
    n_early_arr = test_early[:, incumbent_local] + k_early
    k_late = test_late[:, challenger_local]
    n_late_arr = test_late[:, incumbent_local] + k_late

    row["delta_pi"] = _safe_ratio(k_late.sum(), n_late_arr.sum()) - _safe_ratio(
        k_early.sum(), n_early_arr.sum()
    )
    row["switch_point_pseudotime"] = _locate_switch_point(
        pt_sorted=pt_v,
        incumbent_counts=counts_v[:, incumbent_local],
        challenger_counts=counts_v[:, challenger_local],
        n_bins=n_pseudotime_bins,
        smoothing=smoothing,
        smoothing_window=smoothing_window,
        smoothing_polyorder=smoothing_polyorder,
    )

    stat = bb_lrt_pooled_vs_split(k_early, n_early_arr, k_late, n_late_arr)
    if stat is not None:
        row["statistic"] = float(stat)
        row["p_value"] = float(chi2.sf(stat, df=2))
    return row


def _safe_ratio(numerator: float, denominator: float) -> float:
    """``numerator / denominator``, or NaN when the denominator is empty."""
    if denominator <= 0.0:
        return float("nan")
    return float(numerator) / float(denominator)


# ---------------------------------------------------------------------------
# Switch-point localisation
# ---------------------------------------------------------------------------


def _locate_switch_point(
    *,
    pt_sorted: np.ndarray,
    incumbent_counts: np.ndarray,
    challenger_counts: np.ndarray,
    n_bins: int,
    smoothing: str,
    smoothing_window: int,
    smoothing_polyorder: int,
) -> float:
    """Find pseudotime t* at which smoothed challenger π crosses 0.5 upward.

    Returns NaN if any of:

    - fewer than ``3 * n_bins`` cells (binning too sparse)
    - fewer than 3 unique quantile edges (pseudotime degenerate)
    - fewer than 3 non-empty bins after binning
    - smoothed curve never crosses 0.5 (even though the BB-LRT was
      significant — can happen if the change is in dispersion rather
      than in mean direction; reported as NaN, not silently rounded).

    Linear interpolation between adjacent bins refines ``t*`` below bin
    width.

    When ``smoothing="savgol"`` and the clamped window collapses to
    ``<= smoothing_polyorder`` (or below 3 samples), the raw bin means
    are used instead of returning NaN: the switch point is a *summary*
    aid — the BB-LRT carries significance — and a coarse-but-real
    crossing beats a missing one. That only happens just above the
    ``3 * n_bins`` cell floor, where smoothed and raw curves agree to
    within sampling noise.
    """
    n_valid = len(pt_sorted)
    if n_valid < 3 * n_bins:
        return float("nan")

    # Quantile binning so each bin holds roughly equal cell count even
    # when pseudotime is non-uniformly distributed.
    edges = np.unique(np.quantile(pt_sorted, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return float("nan")

    # bin_idx ∈ [0, len(edges)-2]; excluding the outer edges from the
    # search keeps the largest pseudotime inside the last bin.
    bin_idx = np.searchsorted(edges[1:-1], pt_sorted, side="right")
    n_actual_bins = len(edges) - 1

    pi_chal_per_bin = np.full(n_actual_bins, np.nan, dtype=np.float64)
    pt_per_bin = np.full(n_actual_bins, np.nan, dtype=np.float64)
    for b in range(n_actual_bins):
        mask = (bin_idx == b)
        if not mask.any():
            continue
        inc_sum = float(incumbent_counts[mask].sum())
        chal_sum = float(challenger_counts[mask].sum())
        total = inc_sum + chal_sum
        if total > 0:
            pi_chal_per_bin[b] = chal_sum / total
            pt_per_bin[b] = float(pt_sorted[mask].mean())

    valid_bin = np.isfinite(pi_chal_per_bin)
    if int(valid_bin.sum()) < 3:
        return float("nan")
    pi_raw = pi_chal_per_bin[valid_bin]
    pt_bin = pt_per_bin[valid_bin]

    pi_smoothed = pi_raw
    if smoothing == "savgol":
        effective_window = min(smoothing_window, len(pi_raw))
        if effective_window % 2 == 0:
            effective_window -= 1
        if effective_window > smoothing_polyorder and effective_window >= 3:
            pi_smoothed = savgol_filter(
                pi_raw,
                window_length=effective_window,
                polyorder=smoothing_polyorder,
            )

    diff = pi_smoothed - 0.5
    upward = (diff[:-1] < 0.0) & (diff[1:] >= 0.0)
    if not upward.any():
        return float("nan")
    cross_idx = int(np.argmax(upward))
    t0 = pt_bin[cross_idx]
    t1 = pt_bin[cross_idx + 1]
    v0 = float(pi_smoothed[cross_idx])
    v1 = float(pi_smoothed[cross_idx + 1])
    if v1 == v0:
        return 0.5 * (t0 + t1)
    return float(t0 + (0.5 - v0) / (v1 - v0) * (t1 - t0))


# ---------------------------------------------------------------------------
# Assembly + BH-FDR + summary
# ---------------------------------------------------------------------------


_RESULT_COLS: tuple[str, ...] = (
    "is_switched",
    "switch_point_pseudotime",
    "incumbent_isoform_id",
    "challenger_isoform_id",
    "delta_pi",
    "statistic",
    "p_value",
    "p_adj",
    "significant",
    "n_cells_early",
    "n_cells_late",
    "n_cells_lineage",
    "incumbent_pi_at_early",
    "challenger_pi_at_late",
    "test_used",
)


def _assemble_results(
    rows: list[dict], *, fdr_threshold: float,
) -> pd.DataFrame:
    """Concat per-(gene, lineage) rows, apply BH per-lineage, finalise schema.

    The returned frame always carries the canonical column set (see
    :data:`_RESULT_COLS`) and a 2-level MultiIndex
    ``(gene_id, lineage)`` — even when ``rows`` is empty, so downstream
    code can introspect ``.columns`` without a special case.
    """
    ordered_cols = ["gene_id", "lineage", *_RESULT_COLS]
    if not rows:
        return pd.DataFrame(columns=ordered_cols).set_index(["gene_id", "lineage"])

    df = pd.DataFrame(rows)
    df["p_adj"] = np.nan
    df["significant"] = False

    # BH per lineage (independent stratum). Only rows that actually got
    # a statistic have a p_value to adjust; negatives and non-fittable
    # flips keep NaN and never inflate the FDR denominator.
    for _lineage, sub in df.groupby("lineage", sort=False):
        idx = sub.index[sub["p_value"].notna().to_numpy()]
        if idx.empty:
            continue
        adj = bh_fdr(df.loc[idx, "p_value"].to_numpy())
        df.loc[idx, "p_adj"] = adj
        df.loc[idx, "significant"] = adj < fdr_threshold

    # Explicit selection, not reindex: a missing field is a bug in
    # _test_one_gene and should raise here, not become a silent NaN column.
    return df[ordered_cols].set_index(["gene_id", "lineage"])


def _build_summary(
    *,
    lineages: list[str],
    lineage_cell_masks: dict[str, np.ndarray],
    n_cells_per_lineage_skipped: dict[str, int],
    n_genes_with_results: dict[str, int],
    n_genes_single_transcript: int,
    n_genes_skipped: dict[str, int],
    n_genes_bb_not_fit: dict[str, int],
    results_df: pd.DataFrame,
) -> dict:
    """Build the per-payload summary block (lineage cell counts + tallies)."""
    n_switched = {L: 0 for L in lineages}
    n_significant = {L: 0 for L in lineages}
    if not results_df.empty:
        by_lineage = results_df.groupby(level="lineage", sort=False)
        # Lineages absent from the frame were iterated but had every gene
        # skipped — they keep their explicit zero, not a missing key.
        n_switched.update(
            by_lineage["is_switched"].sum().astype(int).to_dict()
        )
        n_significant.update(
            by_lineage["significant"].sum().astype(int).to_dict()
        )
    return {
        "n_lineages_tested": len(lineages),
        "lineages": list(lineages),
        "n_cells_per_lineage": {
            L: int(lineage_cell_masks[L].sum()) for L in lineages
        },
        "n_cells_per_lineage_skipped": dict(n_cells_per_lineage_skipped),
        "n_genes_with_results_per_lineage": dict(n_genes_with_results),
        "n_genes_single_transcript": int(n_genes_single_transcript),
        "n_genes_skipped_per_lineage": dict(n_genes_skipped),
        "n_genes_bb_not_fit_per_lineage": dict(n_genes_bb_not_fit),
        "n_switched_per_lineage": n_switched,
        "n_significant_per_lineage": n_significant,
        "n_total_rows": int(len(results_df)),
    }


def _empty_result_hint(
    *,
    n_genes_single_transcript: int,
    n_genes_skipped: dict[str, int],
    min_cells_per_gene_per_lineage: int,
) -> str:
    """Actionable message for a run that iterated lineages but produced no rows."""
    n_floor = sum(n_genes_skipped.values())
    if n_floor:
        return (
            "tl.traj_switch: no (gene, lineage) produced a result row. "
            f"{n_floor} (gene, lineage) pairs fell below "
            f"min_cells_per_gene_per_lineage={min_cells_per_gene_per_lineage} "
            "after the min_gene_total_per_cell filter. Lower that floor "
            "(and widen early_quantile / late_quantile so it stays above "
            "ceil(10 / min(early, late))), or accept that these genes are "
            "too sparsely detected. Per-lineage counts are in "
            "uns[key_added]['summary']['n_genes_skipped_per_lineage']."
        )
    return (
        "tl.traj_switch: no (gene, lineage) produced a result row and none "
        f"was skipped for cell count — all {n_genes_single_transcript} genes "
        "in var['gene_id'] have a single transcript, so no dominance flip is "
        "definable. Check that the transcript modality is grouped by the "
        "gene ids you expect."
    )
