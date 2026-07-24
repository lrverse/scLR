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

- **Localization** (data-adaptive, smoothed): only *after* the BB-LRT
  is significant, bin all in-lineage cells by pseudotime, compute
  per-bin mean ``π_challenger = challenger / (incumbent + challenger)``,
  apply Savitzky-Golay smoothing, and report the first pseudotime ``t*``
  at which the smoothed curve crosses 0.5 upward. ``t*`` is the
  ``switch_point_pseudotime`` field.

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

from sclr._resolvers import resolve_gene_groups, write_uns_payload
from sclr._stats._beta_binomial import bb_lrt_pooled_vs_split
from sclr._stats._fdr import bh_fdr
from lrdata import LongData

__all__ = ["traj_switch"]


SmoothingMethod = Literal["savgol", "none"]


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
        Per-(gene, lineage) cell-count floor. After filtering to cells
        with ``gene_total ≥ min_gene_total_per_cell`` (see next), the
        gene is skipped on that lineage if fewer than this many cells
        survive. Split-half selection halves each side, so each half of
        the early / late subset must be ``≥ 5`` cells; the floor is
        validated to be ``≥ ceil(10 / min(early_quantile, late_quantile))``
        at config time.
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
        must be odd and ``> polyorder``. Auto-clamped to the number of
        valid bins when smaller (clamp surfaces in summary;
        per-(gene, lineage) clamps are not warned to avoid log spam).
    fdr_threshold
        BH-FDR threshold for the ``significant`` flag. BH is applied
        **per lineage stratum** (so each lineage gets honest local FDR
        rather than mixing strata).
    random_state
        Seed for the split-half partition that separates pair selection
        from the BB-LRT. Each (gene, lineage) derives a distinct but
        deterministic split from this seed, so results are fully
        reproducible across runs. Default ``0``.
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
        (``incumbent_isoform_id != challenger_isoform_id``).
    ``switch_point_pseudotime`` (float)
        Pseudotime ``t*`` where the smoothed challenger π crosses 0.5
        upward. ``NaN`` if ``is_switched`` is False, or if localisation
        had too few bins / never crossed.
    ``incumbent_isoform_id`` (str)
        Dominant transcript in the early subset.
    ``challenger_isoform_id`` (str)
        Dominant transcript in the late subset (== incumbent when no flip).
    ``delta_pi`` (float)
        ``late_pi_challenger − early_pi_challenger`` on the
        (incumbent, challenger) sub-pool. ``NaN`` for non-switched rows.
    ``statistic`` (float)
        Beta-binomial pooled-vs-split LRT statistic (twice the NLL gap).
        ``NaN`` for non-switched rows.
    ``p_value`` (float)
        χ² df=2 right-tail probability of ``statistic``. ``NaN`` for
        non-switched rows.
    ``p_adj`` (float)
        BH-FDR adjusted ``p_value``, applied **per lineage stratum**.
        ``NaN`` on non-switched rows.
    ``significant`` (bool)
        ``p_adj < fdr_threshold``. False on non-switched rows.
    ``n_cells_early`` / ``n_cells_late`` (int)
        Per-(gene, lineage) early / late subset sizes (after the
        ``min_gene_total_per_cell`` filter).
    ``n_cells_lineage`` (int)
        Total cells with ``gene_total ≥ min_gene_total_per_cell`` in
        the lineage for this gene.
    ``incumbent_pi_at_early`` (float)
        Pooled fraction of the incumbent across all transcripts of the
        gene, in the early subset.
    ``challenger_pi_at_late`` (float)
        Pooled fraction of the challenger across all transcripts of the
        gene, in the late subset.
    ``test_used`` (str)
        Always ``"beta_binomial_lrt"`` in v0.2 (kept for forward
        compatibility with alternative test backends).

    Beyond ``tables['results']`` the payload also exposes:

    - ``params`` — the resolved knob set actually used (every parameter
      cast to a JSON-safe type).
    - ``summary`` — counts dict with keys ``n_lineages_tested``,
      ``lineages``, ``n_cells_per_lineage``,
      ``n_cells_per_lineage_skipped``,
      ``n_genes_with_results_per_lineage``,
      ``n_switched_per_lineage``, ``n_significant_per_lineage``,
      ``n_total_rows``.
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
        Emitted (per lineage) when a lineage's cell count is below
        ``min_cells_per_gene_per_lineage`` so that every gene in that
        lineage is skipped. The function still completes and writes
        an (empty-for-that-lineage) results table. Hint includes
        actual cell count and which threshold to lower.
    """
    if copy:
        ldata = ldata.copy()

    # --- Validate everything that can be validated up-front -----------------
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
    pt = ldata.mod['gene'].obs[pseudotime_key].to_numpy(dtype=np.float64)
    pt_finite_mask = np.isfinite(pt)

    counts_dense = _materialise_counts(tx_ad, layer)
    tx_names = list(tx_ad.var_names.astype(str))
    gene_to_idx = resolve_gene_groups(tx_ad)

    lineages, lineage_cell_masks, n_cells_per_lineage_skipped = _resolve_lineages(
        ldata=ldata,
        lineage_key=lineage_key,
        pt_finite_mask=pt_finite_mask,
        min_cells_per_gene_per_lineage=min_cells_per_gene_per_lineage,
    )

    # --- Per (lineage, gene) loop ------------------------------------------
    rows: list[dict] = []
    n_genes_with_results: dict[str, int] = {L: 0 for L in lineages}
    for lineage in lineages:
        cells_mask = lineage_cell_masks[lineage]
        cell_indices = np.flatnonzero(cells_mask)
        pt_lineage = pt[cell_indices]
        counts_lineage = counts_dense[cell_indices]

        # We sort all in-lineage cells by pseudotime once — every
        # gene re-uses this ordering after applying its own
        # min_gene_total_per_cell filter.
        order = np.argsort(pt_lineage, kind="stable")
        pt_sorted = pt_lineage[order]
        counts_sorted = counts_lineage[order]

        for gene_id, tx_idx_array in gene_to_idx.items():
            if tx_idx_array.size < 2:
                # No flip possible with a single transcript.
                continue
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
                continue
            rows.append(row)
            n_genes_with_results[lineage] += 1

    results_df = _assemble_results(rows, fdr_threshold=fdr_threshold)
    summary = _build_summary(
        lineages=lineages,
        lineage_cell_masks=lineage_cell_masks,
        n_cells_per_lineage_skipped=n_cells_per_lineage_skipped,
        n_genes_with_results=n_genes_with_results,
        results_df=results_df,
    )

    write_uns_payload(
        ldata.mod['gene'],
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
    if "transcript" not in ldata.mod:

        raise ValueError("tl.traj_switch" + f" requires modality {'transcript'!r}.")
    tx_ad = ldata.mod['transcript']
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.traj_switch: transcript modality lacks var['gene_id']. "
            "Attach a catalog (or set the column manually) so transcripts "
            "can be grouped per gene."
        )
    if pseudotime_key not in ldata.mod['gene'].obs.columns:
        raise ValueError(
            f"tl.traj_switch: pseudotime_key={pseudotime_key!r} not in "
            f"gene.obs.columns. Available (first 8): "
            f"{list(ldata.mod['gene'].obs.columns)[:8]}..."
        )
    pt_col = ldata.mod['gene'].obs[pseudotime_key]
    if not pd.api.types.is_numeric_dtype(pt_col):
        raise ValueError(
            f"tl.traj_switch: pseudotime_key={pseudotime_key!r} is dtype "
            f"{pt_col.dtype!r}; traj_switch requires a NUMERIC pseudotime "
            "column. For categorical sub-group switches use tl.switch."
        )
    if lineage_key is not None:
        if lineage_key not in ldata.mod['gene'].obs.columns:
            raise ValueError(
                f"tl.traj_switch: lineage_key={lineage_key!r} not in "
                "gene.obs.columns. Available (first 8): "
                f"{list(ldata.mod['gene'].obs.columns)[:8]}..."
            )
        lin_col = ldata.mod['gene'].obs[lineage_key]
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
    # Split-half halves each side, and the per-gene guard hard-requires
    # ≥ 5 cells in each *half* (so ≥ 10 cells per side). Derive the
    # minimum here so the user discovers the constraint at config time,
    # not silently per-gene.
    smaller_q = min(early_quantile, late_quantile)
    required_min = int(np.ceil(10.0 / smaller_q))
    if min_cells_per_gene_per_lineage < required_min:
        raise ValueError(
            f"tl.traj_switch: min_cells_per_gene_per_lineage="
            f"{min_cells_per_gene_per_lineage} is too small for "
            f"early_quantile={early_quantile} / late_quantile="
            f"{late_quantile}. Split-half needs ≥ 5 cells in each half of "
            f"each side (≥ 10 cells per side), so "
            f"min_cells_per_gene_per_lineage must be ≥ {required_min} "
            "(= ceil(10 / min(early, late))). Either raise the cell-count "
            "floor or widen the quantile fractions."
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
    arr = np.asarray(X)
    # Cast to float64 once: BB-LRT and π averaging both need it.
    return arr.astype(np.float64, copy=False)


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
    n_cells = ldata.mod['gene'].n_obs
    if lineage_key is None:
        mask = pt_finite_mask.copy()
        n_cells_in_lineage = int(mask.sum())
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
        return ["all"], {"all": mask}, {}

    lin_col = ldata.mod['gene'].obs[lineage_key].astype("object")
    # Use the categorical category order if available — keeps lineage
    # ordering stable across runs.
    lin_dtype = ldata.mod['gene'].obs[lineage_key].dtype
    if isinstance(lin_dtype, pd.CategoricalDtype):
        all_lineages_ordered = [str(c) for c in lin_dtype.categories]
    else:
        # First-observed order, stable.
        seen: list[str] = []
        seen_set: set[str] = set()
        for v in lin_col.to_numpy():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            s = str(v)
            if s not in seen_set:
                seen.append(s)
                seen_set.add(s)
        all_lineages_ordered = seen

    if not all_lineages_ordered:
        raise ValueError(
            f"tl.traj_switch: lineage_key={lineage_key!r} has no non-NaN "
            "values; nothing to test."
        )

    lin_str = np.where(
        lin_col.isna().to_numpy(),
        "",
        lin_col.astype(str).to_numpy(),
    )

    kept_lineages: list[str] = []
    kept_masks: dict[str, np.ndarray] = {}
    skipped: dict[str, int] = {}
    for L in all_lineages_ordered:
        mask = (lin_str == L) & pt_finite_mask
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

    Returns a single result dict, or ``None`` if the gene is skipped on
    this lineage (too few cells after the per-cell gene-total filter, or
    the BB-LRT degenerated). A returned row may still have
    ``is_switched=False`` — that is a recorded *negative* result, not
    a skip.
    """
    # Slice the gene's transcripts out of the cells-in-lineage block.
    counts_gene = counts_sorted[:, tx_idx_array]  # (n_cells_in_lineage, n_transcripts_for_gene)
    gene_totals = counts_gene.sum(axis=1)
    valid_cells_mask = gene_totals >= min_gene_total_per_cell
    n_valid = int(valid_cells_mask.sum())
    if n_valid < min_cells_per_gene_per_lineage:
        return None

    counts_v = counts_gene[valid_cells_mask]
    pt_v = pt_sorted[valid_cells_mask]
    # pt_sorted was already in ascending order on the full lineage; the
    # boolean mask preserves that order — pt_v is still ascending.

    # Subset sizes — input validation in _validate_inputs guarantees
    # that n_valid (≥ min_cells_per_gene_per_lineage ≥ ceil(10/min(q))) is
    # large enough that both split-half sides end up with ≥ 5 cells, so
    # the LRT retains informative power.
    n_early = max(1, int(round(n_valid * early_quantile)))
    n_late = max(1, int(round(n_valid * late_quantile)))
    # Defensive clamp against pathological rounding (e.g. early+late = 1
    # exactly and n_valid is small).
    n_early = min(n_early, n_valid - n_late)
    if n_early < 1 or n_late < 1:
        return None

    early_counts = counts_v[:n_early]
    late_counts = counts_v[n_valid - n_late:]

    # Split-half to avoid post-selection bias: use one random half to
    # pick the (incumbent, challenger) pair and the other to test it.
    # Seed from a stable digest (Python's builtin hash() is salted per
    # process, so it would make the split — and thus the p-value —
    # non-reproducible across runs); XOR with random_state so each gene
    # gets a distinct-but-deterministic split.
    _digest = hashlib.blake2b(
        f"{gene_id}\x00{lineage}".encode(), digest_size=8
    ).digest()
    _seed = (int(random_state) ^ int.from_bytes(_digest, "little")) & 0xFFFF_FFFF
    rng_split = np.random.default_rng(_seed)
    early_idx = rng_split.permutation(n_early)
    late_idx = rng_split.permutation(n_late)
    half_early = n_early // 2
    half_late = n_late // 2
    if half_early < 5 or half_late < 5:
        return None  # too few cells for split-half

    # Selection half.
    sel_early = early_counts[early_idx[:half_early]]
    sel_late = late_counts[late_idx[:half_late]]
    early_sum = sel_early.sum(axis=0)
    late_sum = sel_late.sum(axis=0)
    incumbent_local = int(np.argmax(early_sum))
    challenger_local = int(np.argmax(late_sum))

    # Build the base row with metadata that is always recorded.
    incumbent_tx_id = tx_names[int(tx_idx_array[incumbent_local])]
    challenger_tx_id = tx_names[int(tx_idx_array[challenger_local])]
    base_row = {
        "gene_id": gene_id,
        "lineage": lineage,
        "incumbent_isoform_id": incumbent_tx_id,
        "challenger_isoform_id": challenger_tx_id,
        "n_cells_early": int(n_early),
        "n_cells_late": int(n_late),
        "n_cells_lineage": int(n_valid),
        "test_used": "beta_binomial_lrt",
    }

    if incumbent_local == challenger_local:
        # Same dominant transcript both ends — by definition no
        # dominance flip. Record an explicit negative row.
        early_total = float(early_sum.sum())
        late_total = float(late_sum.sum())
        return {
            **base_row,
            "is_switched": False,
            "switch_point_pseudotime": np.nan,
            "delta_pi": np.nan,
            "statistic": np.nan,
            "p_value": np.nan,
            "incumbent_pi_at_early": (
                float(early_sum[incumbent_local] / early_total)
                if early_total > 0 else np.nan
            ),
            "challenger_pi_at_late": (
                float(late_sum[challenger_local] / late_total)
                if late_total > 0 else np.nan
            ),
        }

    # Test half — independent of the selection half.
    test_early = early_counts[early_idx[half_early:]]
    test_late = late_counts[late_idx[half_late:]]

    # Dominance flipped → run the BB-LRT on the test half.
    k_early = test_early[:, challenger_local].astype(np.float64)
    n_early_arr = (
        test_early[:, incumbent_local] + test_early[:, challenger_local]
    ).astype(np.float64)
    k_late = test_late[:, challenger_local].astype(np.float64)
    n_late_arr = (
        test_late[:, incumbent_local] + test_late[:, challenger_local]
    ).astype(np.float64)

    stat = bb_lrt_pooled_vs_split(k_early, n_early_arr, k_late, n_late_arr)
    if stat is None:
        # BB-LRT helper returns None when either side has < 2 cells with
        # positive denominator — that means the (incumbent, challenger)
        # pair is so sparse that BB cannot be fit. Skip the gene with a
        # `None` return so the caller doesn't include a misleading row.
        return None

    p_value = float(chi2.sf(stat, df=2))

    early_pi_chal = float(k_early.sum() / max(n_early_arr.sum(), 1e-12))
    late_pi_chal = float(k_late.sum() / max(n_late_arr.sum(), 1e-12))
    incumbent_pi_early = float(
        early_counts[:, incumbent_local].sum() / max(early_sum.sum(), 1e-12)
    )
    challenger_pi_late = float(
        late_counts[:, challenger_local].sum() / max(late_sum.sum(), 1e-12)
    )

    switch_point = _locate_switch_point(
        pt_sorted=pt_v,
        incumbent_counts=counts_v[:, incumbent_local],
        challenger_counts=counts_v[:, challenger_local],
        n_bins=n_pseudotime_bins,
        smoothing=smoothing,
        smoothing_window=smoothing_window,
        smoothing_polyorder=smoothing_polyorder,
    )

    return {
        **base_row,
        "is_switched": True,
        "switch_point_pseudotime": switch_point,
        "delta_pi": late_pi_chal - early_pi_chal,
        "statistic": float(stat),
        "p_value": p_value,
        "incumbent_pi_at_early": incumbent_pi_early,
        "challenger_pi_at_late": challenger_pi_late,
    }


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

    Linear interpolation is used between adjacent bins to refine ``t*``
    so the result is finer than bin width.

    Smoothing fallback
    ------------------
    When ``smoothing == "savgol"`` and the per-(gene, lineage) cell
    count is small enough that the clamped Savitzky-Golay window
    collapses to ``<= smoothing_polyorder`` (or below 3 samples), this
    function silently falls back to the **raw bin means** rather than
    returning NaN. The decision is deliberate: switch-point estimation
    is a *summary* aid (the BB-LRT carries the significance, see
    :func:`traj_switch` module docstring) and a coarse-but-real crossing
    is more useful than NaN. The fallback only kicks in for genes whose
    valid-cell count is barely above ``3 * n_pseudotime_bins``; in that
    regime the smoothed and raw curves agree to within sampling noise.
    """
    n_valid = len(pt_sorted)
    if n_valid < 3 * n_bins:
        return float("nan")

    # Quantile binning so each bin has roughly equal cell count even
    # when pseudotime is non-uniformly distributed.
    edges = np.quantile(pt_sorted, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        # Pseudotime is so concentrated that quantile edges collapse;
        # nothing to interpolate.
        return float("nan")

    # bin_idx ∈ [0, len(edges)-2]; right-most edge needs careful
    # handling so the largest pseudotime lands in the last bin.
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

    if smoothing == "savgol":
        # Clamp window to the available bin count. The clamped window
        # must still be odd and > polyorder, else fall through to raw
        # bin means.
        effective_window = min(smoothing_window, len(pi_raw))
        if effective_window % 2 == 0:
            effective_window -= 1
        if effective_window > smoothing_polyorder and effective_window >= 3:
            pi_smoothed = savgol_filter(
                pi_raw,
                window_length=effective_window,
                polyorder=smoothing_polyorder,
            )
        else:
            pi_smoothed = pi_raw
    else:
        pi_smoothed = pi_raw

    # First upward crossing of 0.5.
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
    frac = (0.5 - v0) / (v1 - v0)
    return float(t0 + frac * (t1 - t0))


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
    if not rows:
        # Empty frame still carries the canonical schema so downstream
        # code can introspect columns without a special-case check.
        empty = pd.DataFrame(
            columns=("gene_id", "lineage") + _RESULT_COLS,
        )
        empty = empty.set_index(["gene_id", "lineage"])
        return empty

    df = pd.DataFrame(rows)
    df["p_adj"] = np.nan
    df["significant"] = False

    # BH per lineage (independent stratum). Only ``is_switched`` rows
    # have a p_value to adjust; the negative-result rows keep NaN.
    for lineage_label, sub in df.groupby("lineage", sort=False):
        mask = sub["is_switched"].to_numpy() & sub["p_value"].notna().to_numpy()
        if not mask.any():
            continue
        pvals = sub.loc[sub.index[mask], "p_value"].to_numpy()
        adj = bh_fdr(pvals)
        df.loc[sub.index[mask], "p_adj"] = adj
        sig = adj < fdr_threshold
        df.loc[sub.index[mask], "significant"] = sig

    ordered_cols = ["gene_id", "lineage", *_RESULT_COLS]
    df = df[[c for c in ordered_cols if c in df.columns]]
    df = df.set_index(["gene_id", "lineage"])
    return df


def _build_summary(
    *,
    lineages: list[str],
    lineage_cell_masks: dict[str, np.ndarray],
    n_cells_per_lineage_skipped: dict[str, int],
    n_genes_with_results: dict[str, int],
    results_df: pd.DataFrame,
) -> dict:
    """Build the per-payload summary block (lineage cell counts + tallies)."""
    n_cells_per_lineage = {
        L: int(lineage_cell_masks[L].sum()) for L in lineages
    }
    if results_df.empty:
        n_switched_per_lineage = {L: 0 for L in lineages}
        n_significant_per_lineage = {L: 0 for L in lineages}
    else:
        present = set(results_df.index.get_level_values("lineage").unique())
        n_switched_per_lineage = {}
        n_significant_per_lineage = {}
        for L in lineages:
            if L not in present:
                # Lineage was iterated but every gene was skipped under
                # the per-cell filter — explicit, not a swallowed error.
                n_switched_per_lineage[L] = 0
                n_significant_per_lineage[L] = 0
                continue
            sub = results_df.xs(L, level="lineage")
            n_switched_per_lineage[L] = int(sub["is_switched"].sum())
            n_significant_per_lineage[L] = int(sub["significant"].sum())
    return {
        "n_lineages_tested": len(lineages),
        "lineages": list(lineages),
        "n_cells_per_lineage": n_cells_per_lineage,
        "n_cells_per_lineage_skipped": dict(n_cells_per_lineage_skipped),
        "n_genes_with_results_per_lineage": dict(n_genes_with_results),
        "n_switched_per_lineage": n_switched_per_lineage,
        "n_significant_per_lineage": n_significant_per_lineage,
        "n_total_rows": int(len(results_df)),
    }
