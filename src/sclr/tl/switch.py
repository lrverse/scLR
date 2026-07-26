"""Isoform switch detection between cell sub-groups.

``along`` must be a **categorical / string** column on
``ldata.mod['gene'].obs`` — typically a cell-type, cluster, region, or
condition label. The function picks unordered pairs of states (via
``contrasts=...``) and, for each pair and each gene, tests whether the
dominant transcript's per-cell proportion differs between the two
sub-groups.

For **continuous** trajectories (pseudotime, Slingshot lineages,
Palantir fate weights) use :func:`sclr.tl.traj_switch` instead — it
handles the per-lineage spline fits, branch-aware testing, and
switch-point estimation that quantile-binning a numeric ``along`` cannot
do honestly. ``tl.switch`` raises :class:`ValueError` if ``along``
points at a numeric column, pointing the caller at the right entry
point.

Method-aware dispatcher between two switch tests:

- ``"delta_pi_ttest"`` (default, scLR-canonical) — per-gene dominant-tx
  Δπ between two states + Welch's t-test on the dominant transcript's
  per-cell proportion. Consumes the proportion layer (default
  ``"proportion"``) so it reads compositional values, not raw counts.

- ``"jsd_chi2"`` — pooled isoform counts per state,
  Jensen-Shannon divergence² of the per-state isoform fraction
  vectors, dominant-isoform switch indicator, χ² of pooled counts.
  Consumes a count layer (``counts_layer``).

Both methods write the same long-form result schema to
``ldata.mod['gene'].uns[key_added]`` with method-specific fields left NaN
where the method doesn't compute them. Genes that never reach a test are
never silently lost: every drop is tallied by reason under
``summary['n_genes_skipped']``.
"""

from __future__ import annotations

import warnings
from collections import Counter
from itertools import combinations
from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import stdtr

from sclr._exceptions import StatisticalError
from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    write_uns_payload,
)
from sclr._stats._testing import fisher_chi2_dispatch, topk_or_active_pool
from sclr._stats._testing import apply_bh_per_pair
from sclr._stats._usage import (
    is_dominant_switched,
    jsd_squared,
    nan_undetected_composition,
)
from lrdata import LongData


__all__ = ["switch"]


SwitchMethod = Literal["delta_pi_ttest", "jsd_chi2"]
SwitchContrasts = Union[
    Literal["auto", "extreme", "pairwise", "one_vs_rest"],
    Sequence[tuple],
]


_RESULT_COLS = [
    "group_a", "group_b", "method",
    "dominant_tx_a", "dominant_tx_b", "dominant_tx_id",
    "delta_pi_max", "ref_pi", "alt_pi",
    "jsd", "is_switched",
    "statistic", "p_value", "p_adj", "significant",
]

# An isoform counts as "active" in a contrast once its pooled count over
# both groups exceeds this; singletons are indistinguishable from noise
# in a contingency test.
_MIN_ACTIVE_TOTAL = 1

# Every reason a gene can fail to produce a row, per method, with the
# knob that fixes it. Keeping the catalogue here (rather than only at the
# `continue` sites) is what lets `summary['n_genes_skipped']` report a
# zero for reasons that did not fire — an absent gene is never
# unexplained.
_SKIP_HINTS: dict[str, dict[str, str]] = {
    "delta_pi_ttest": {
        "single_transcript_gene":
            "these genes have one transcript in var['gene_id'] — a switch "
            "needs at least two",
        "no_finite_delta_pi":
            "the proportion layer is all-NaN for these genes in one of the "
            "groups; re-run pp.normalize_proportion or pick a layer with "
            "coverage",
        "below_min_delta_pi":
            "lower min_delta_pi (currently {min_delta_pi})",
        "fewer_than_2_cells_with_finite_pi":
            "fewer than 2 cells have a finite proportion at the picked "
            "transcript; the groups are too sparse for a Welch t-test",
    },
    "jsd_chi2": {
        "single_transcript_gene":
            "these genes have one transcript in var['gene_id'] — a switch "
            "needs at least two",
        "fewer_than_2_active_isoforms":
            "fewer than 2 isoforms exceed the pooled-count floor; the genes "
            "are too lowly expressed in this contrast",
        "zero_pooled_count_in_a_group":
            "one group has zero pooled counts for these genes",
        "degenerate_contingency_table":
            "the contingency table collapsed below 2x2 or has an empty "
            "margin",
    },
}


def _resolve_states(
    col: pd.Series,
    *,
    ref_state, alt_state,
) -> tuple[np.ndarray, list, str, str]:
    """Return (per-cell state array, ordered unique states, ref, alt).

    ``col`` must be categorical / string. Categorical dtype preserves
    its declared ``categories`` order; plain object / string columns
    sort their observed unique values. Default ref/alt are the first
    and last entries of that ordered set. Numeric ``col`` is rejected
    upstream in :func:`switch` with a hint pointing at
    :func:`tl.traj_switch`.
    """
    valid = col.notna().to_numpy()
    states = np.full(len(col), None, dtype=object)
    states[valid] = col.loc[valid].astype(str).to_numpy()
    if isinstance(col.dtype, pd.CategoricalDtype):
        observed = set(states[valid].tolist())
        unique_states = [
            str(cat) for cat in col.cat.categories if str(cat) in observed
        ]
    else:
        unique_states = sorted(pd.unique(pd.Series(states[valid])).tolist())
    if len(unique_states) < 2:
        raise ValueError(
            "tl.switch: along has fewer than 2 distinct states."
        )
    if ref_state is None:
        ref_state = unique_states[0]
    if alt_state is None:
        alt_state = unique_states[-1]
    return states, unique_states, str(ref_state), str(alt_state)


# ---------------------------------------------------------------------------
# Vectorised primitives shared by the two methods
# ---------------------------------------------------------------------------


def _grouped_nanmean(
    matrix: np.ndarray, finite: np.ndarray, mask: np.ndarray,
) -> np.ndarray:
    """Per-column mean over the ``mask`` cells, ignoring NaN entries.

    ``finite`` is ``~np.isnan(matrix)`` computed once by the caller and
    reused across contrasts. Columns with no finite value in ``mask``
    come back as NaN — without numpy's "Mean of empty slice" warning,
    which :func:`numpy.nanmean` would emit once per such column.
    """
    use = finite & mask[:, None]
    counts = use.sum(axis=0)
    out = np.full(matrix.shape[1], np.nan, dtype=np.float64)
    np.divide(matrix.sum(axis=0, where=use), counts, out=out, where=counts > 0)
    return out


def _welch_ttest_columns(
    a: np.ndarray, b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise Welch t-test on two NaN-aware ``cells × columns`` blocks.

    Reproduces :func:`scipy.stats.ttest_ind` with ``equal_var=False,
    nan_policy="omit"`` column by column — including its "substitute
    df=1 when the Welch-Satterthwaite ratio is 0/0" convention, verified
    against scipy to float precision. Batching matters because scipy's
    per-call dispatch costs more than the arithmetic when a run needs
    one test per gene.

    Returns ``(n_a, n_b, statistic, p_value)``; columns with fewer than
    two finite values on a side yield NaN and are the caller's to skip.
    """
    finite_a = ~np.isnan(a)
    finite_b = ~np.isnan(b)
    n_a = finite_a.sum(axis=0).astype(np.float64)
    n_b = finite_b.sum(axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_a = a.sum(axis=0, where=finite_a) / n_a
        mean_b = b.sum(axis=0, where=finite_b) / n_b
        se_a = ((a - mean_a) ** 2).sum(axis=0, where=finite_a) / (n_a - 1) / n_a
        se_b = ((b - mean_b) ** 2).sum(axis=0, where=finite_b) / (n_b - 1) / n_b
        denom = se_a + se_b
        df = denom ** 2 / (se_a ** 2 / (n_a - 1) + se_b ** 2 / (n_b - 1))
        df = np.where(np.isnan(df), 1.0, df)
        stat = (mean_a - mean_b) / np.sqrt(denom)
        pval = 2.0 * stdtr(df, -np.abs(stat))
    return n_a, n_b, stat, pval


# ---------------------------------------------------------------------------
# Per-method gene loops
# ---------------------------------------------------------------------------


def _switch_delta_pi_ttest(
    *, tx_names, gene_to_idx, proportions, finite, mask_ref, mask_alt,
    ref_state, alt_state, min_delta_pi: float,
) -> tuple[list[dict], Counter]:
    """Per-gene Welch t-test on dominant-tx proportion between two states.

    For each gene with ≥ 2 transcripts, compares per-cell proportion
    (``proportions``) between the ``mask_ref`` and ``mask_alt`` cells.
    Picks the transcript with the largest |Δπ|; skips genes whose |Δπ|
    falls under ``min_delta_pi``, whose Δπ is undefined at every
    transcript, or whose post-NaN filter leaves fewer than 2 cells on
    either side. Returns ``(rows, skip_counter)`` — every skip is
    tallied by reason.
    """
    skipped: Counter = Counter()
    mean_ref = _grouped_nanmean(proportions, finite, mask_ref)
    mean_alt = _grouped_nanmean(proportions, finite, mask_alt)
    delta_all = mean_alt - mean_ref

    genes: list[str] = []
    picked: list[int] = []
    dom_a: list[int] = []
    dom_b: list[int] = []
    for gene, idx in gene_to_idx.items():
        if idx.size < 2:
            skipped["single_transcript_gene"] += 1
            continue
        delta = delta_all[idx]
        defined = np.flatnonzero(np.isfinite(delta))
        if defined.size == 0:
            skipped["no_finite_delta_pi"] += 1
            continue
        j_local = int(defined[np.argmax(np.abs(delta[defined]))])
        if abs(float(delta[j_local])) < min_delta_pi:
            skipped["below_min_delta_pi"] += 1
            continue
        genes.append(gene)
        picked.append(int(idx[j_local]))
        dom_a.append(int(idx[int(np.nanargmax(mean_ref[idx]))]))
        dom_b.append(int(idx[int(np.nanargmax(mean_alt[idx]))]))
    if not genes:
        return [], skipped

    sel = np.asarray(picked, dtype=np.int64)
    n_ref, n_alt, stat, pval = _welch_ttest_columns(
        proportions[np.ix_(mask_ref, sel)],
        proportions[np.ix_(mask_alt, sel)],
    )
    enough = (n_ref >= 2) & (n_alt >= 2)
    skipped["fewer_than_2_cells_with_finite_pi"] += int((~enough).sum())

    rows = []
    for i, gene in enumerate(genes):
        if not enough[i]:
            continue
        j = sel[i]
        rows.append({
            "gene_id": gene,
            "group_a": ref_state,
            "group_b": alt_state,
            "method": "delta_pi_ttest",
            "dominant_tx_a": tx_names[dom_a[i]],
            "dominant_tx_b": tx_names[dom_b[i]],
            "dominant_tx_id": tx_names[j],
            "delta_pi_max": float(delta_all[j]),
            "ref_pi": float(mean_ref[j]),
            "alt_pi": float(mean_alt[j]),
            "jsd": np.nan,
            "is_switched": bool(dom_a[i] != dom_b[i]),
            "statistic": float(stat[i]),
            "p_value": float(pval[i]),
        })
    return rows, skipped


def _switch_jsd_chi2(
    *, tx_names, gene_to_idx, counts, mask_ref, mask_alt,
    ref_state, alt_state,
) -> tuple[list[dict], Counter]:
    """Per-gene JSD + χ² + dominant-isoform switch indicator.

    For each gene with ≥ 2 transcripts and ≥ 2 *active* transcripts
    (active = pooled count > :data:`_MIN_ACTIVE_TOTAL`), pools per-state
    counts, normalises to per-state isoform fraction vectors ``fA`` /
    ``fB``, computes the Jensen-Shannon divergence squared, flags the
    dominant-isoform switch, and runs Fisher / χ² on the
    (groups × active isoforms) contingency table. Genes whose
    contingency reduces to a degenerate table (zero row/col sum, or less
    than 2 × 2 after filtering) are skipped via the dedicated
    :class:`~sclr._exceptions.StatisticalError` from
    :func:`sclr._stats._testing.fisher_chi2_dispatch`. Returns
    ``(rows, skip_counter)`` — every skip is tallied by reason.
    """
    skipped: Counter = Counter()
    rows = []
    for gene, idx in gene_to_idx.items():
        if idx.size < 2:
            skipped["single_transcript_gene"] += 1
            continue
        gene_counts = counts[:, idx]
        pooled_a = gene_counts[mask_ref].sum(axis=0).astype(np.float64)
        pooled_b = gene_counts[mask_alt].sum(axis=0).astype(np.float64)
        active = (pooled_a + pooled_b) > _MIN_ACTIVE_TOTAL
        if int(active.sum()) < 2:
            skipped["fewer_than_2_active_isoforms"] += 1
            continue
        pA = pooled_a[active]
        pB = pooled_b[active]
        total_a = float(pA.sum())
        total_b = float(pB.sum())
        if total_a == 0 or total_b == 0:
            skipped["zero_pooled_count_in_a_group"] += 1
            continue
        fA = pA / total_a
        fB = pB / total_b
        # fA / fB are constructed to sum to exactly 1, so jsd_squared
        # cannot raise its ValueError here — let any unexpected error
        # surface instead of silently dropping the gene.
        jsd = jsd_squared(fA, fB)
        switched, dom_a_idx, dom_b_idx = is_dominant_switched(fA, fB)
        active_idx = np.flatnonzero(active)
        dom_a_pos = int(idx[active_idx[dom_a_idx]])
        dom_b_pos = int(idx[active_idx[dom_b_idx]])
        table, _kept = topk_or_active_pool(
            np.vstack([pooled_a, pooled_b]).astype(np.int64),
            top_k=None, min_active_total=_MIN_ACTIVE_TOTAL,
        )
        try:
            stat, pval, _method = fisher_chi2_dispatch(table)
        except StatisticalError:
            # The documented "skip this gene" path — the table collapsed
            # to < 2×2 or has an empty margin. Any other exception is a
            # bug and is left to propagate.
            skipped["degenerate_contingency_table"] += 1
            continue
        rows.append({
            "gene_id": gene,
            "group_a": ref_state,
            "group_b": alt_state,
            "method": "jsd_chi2",
            "dominant_tx_a": tx_names[dom_a_pos],
            "dominant_tx_b": tx_names[dom_b_pos],
            "dominant_tx_id": tx_names[dom_a_pos],
            # Effect size for parity with the t-test path: the
            # dominant-A isoform's per-group fraction, |Δ| as scale.
            "delta_pi_max": float(np.max(np.abs(fA - fB))),
            "ref_pi": float(fA[dom_a_idx]),
            "alt_pi": float(fB[dom_a_idx]),
            "jsd": float(jsd),
            "is_switched": bool(switched),
            "statistic": float(stat),
            "p_value": float(pval),
        })
    return rows, skipped


def _resolve_contrasts(
    contrasts: SwitchContrasts,
    *,
    unique_states: list,
    ref_state,
    alt_state,
    along_name: str,
) -> list[tuple]:
    """Materialize the contrasts argument into an explicit pair list.

    - ``"auto"`` / ``"extreme"`` ⇒ single pair ``(ref_state, alt_state)``.
    - ``"pairwise"`` ⇒ every unordered pair of observed states.
    - ``"one_vs_rest"`` ⇒ ``(ref_state, other)`` for every other state.
      Requires ``ref_state`` (use it as the "reference" anchor).
    - Sequence of tuples ⇒ user-specified pairs, validated against
      ``unique_states``.

    The function always returns a non-empty list; an empty result for
    any input is a configuration bug and raises.
    """
    if isinstance(contrasts, str):
        if contrasts in ("auto", "extreme"):
            return [(ref_state, alt_state)]
        if contrasts == "pairwise":
            pairs = [(a, b) for a, b in combinations(unique_states, 2)]
            if not pairs:
                raise ValueError(
                    f"tl.switch: along={along_name!r} has < 2 distinct states for pairwise."
                )
            return pairs
        if contrasts == "one_vs_rest":
            if ref_state is None or ref_state not in unique_states:
                raise ValueError(
                    f"tl.switch: contrasts='one_vs_rest' requires ref_state to "
                    f"name a known state of along={along_name!r} (got {ref_state!r})."
                )
            return [(ref_state, other) for other in unique_states if other != ref_state]
        raise ValueError(
            f"tl.switch: unknown contrasts={contrasts!r} (expected 'auto', "
            "'extreme', 'pairwise', 'one_vs_rest', or a list of (a, b) tuples)."
        )
    pairs = [tuple(p) for p in contrasts]
    if not pairs:
        raise ValueError("tl.switch: empty contrasts list.")
    known = set(unique_states)
    for a, b in pairs:
        if a not in known or b not in known:
            raise ValueError(
                f"tl.switch: contrast pair ({a!r}, {b!r}) references states "
                f"not in along={along_name!r} (known: {sorted(known)})."
            )
    return pairs


def switch(
    ldata: LongData,
    along: str,
    *,
    method: SwitchMethod = "delta_pi_ttest",
    contrasts: SwitchContrasts = "auto",
    ref_state: Optional[str] = None,
    alt_state: Optional[str] = None,
    layer: str = "proportion",
    counts_layer: Optional[str] = None,
    min_delta_pi: float = 0.2,
    fdr_threshold: float = 0.05,
    key_added: str = "switch",
    copy: bool = False,
) -> Optional[LongData]:
    """Detect per-gene isoform switching between cell sub-groups.

    Parameters
    ----------
    ldata
        Target container with a ``transcript`` modality.
    along
        **Categorical / string** column on ``ldata.mod['gene'].obs`` carrying
        the sub-group label (cell type, cluster, region, condition,
        …). Numeric columns are rejected — use
        :func:`sclr.tl.traj_switch` for continuous trajectories
        (pseudotime, Slingshot / Palantir lineages).
    method
        ``"delta_pi_ttest"`` (default) — Welch t-test on dominant-tx
        per-cell proportion, consumes the proportion ``layer``.
        ``"jsd_chi2"`` — JSD + χ² on pooled counts, consumes
        ``counts_layer`` (defaults to ``.X`` if ``None``).
    contrasts
        How many pairwise tests to run:

        - ``"auto"`` / ``"extreme"`` (default) — one test of
          ``(ref_state, alt_state)``.
        - ``"pairwise"`` — every unordered pair of observed states (sorted).
        - ``"one_vs_rest"`` — ``(ref_state, other)`` for every other
          observed state. Requires ``ref_state``.
        - Sequence of ``(a, b)`` tuples — explicit pair list.

        Multi-contrast results are concatenated into the long-form
        results DataFrame; BH-FDR is applied **per-(group_a, group_b)
        stratum** (consistent with :func:`sclr.tl.dtu`).
    ref_state, alt_state
        Specific values. Default: first / last entry of the ordered
        unique state set (ordered categoricals preserve their declared
        order; plain strings sort).
    layer
        Proportion layer name for ``delta_pi_ttest`` (default ``"proportion"``).
    counts_layer
        Count source for ``jsd_chi2`` (``None`` ⇒ ``.X``).
    min_delta_pi
        ``delta_pi_ttest`` only — drop genes whose ``|delta_pi_max|``
        is below this in each contrast. Default ``0.2``; genes dropped
        here are counted under
        ``summary['n_genes_skipped']['below_min_delta_pi']``.
    fdr_threshold
        BH-FDR threshold for the ``significant`` column.
    key_added, copy
        Standard scLR semantics.

    Returns
    -------
    ``ldata`` (or a copy when ``copy=True``); ``None`` otherwise. The
    long-form result lives at
    ``ldata.mod['gene'].uns[key_added]['tables']['results']`` (gene-axis
    storage), indexed by ``(gene_id, group_a, group_b)`` and carrying
    the following columns (every row carries every column; method-
    irrelevant fields are NaN):

    ``method`` (str)
        Echoes the dispatcher choice (``"delta_pi_ttest"`` or
        ``"jsd_chi2"``).
    ``dominant_tx_a`` / ``dominant_tx_b`` (str)
        Per-group dominant transcript IDs.
    ``dominant_tx_id`` (str)
        Δπ-method: transcript with the largest |Δπ| between the two
        groups. JSD-method: dominant transcript in ``group_a``.
    ``delta_pi_max`` (float)
        Δπ-method: ``mean_alt - mean_ref`` at the dominant tx (signed).
        JSD-method: ``max(|fA - fB|)`` (unsigned).
    ``ref_pi`` / ``alt_pi`` (float)
        Per-group proportion at the dominant transcript (signed Δπ
        method) or at ``dominant_tx_a`` (JSD method).
    ``jsd`` (float)
        Jensen-Shannon divergence² of (fA, fB). NaN for the Δπ method.
    ``is_switched`` (bool)
        True when dominant transcript IDs differ between groups
        (computed for both methods).
    ``statistic`` (float)
        Δπ-method: Welch's t-statistic. JSD-method: Fisher odds-ratio
        or χ² statistic depending on table size.
    ``p_value`` (float)
        Δπ-method: Welch's two-sided p. JSD-method: Fisher / χ² p.
    ``p_adj`` (float)
        BH-FDR adjusted p applied **per (group_a, group_b) stratum**
        (same convention as :func:`sclr.tl.dtu`). NaN when the row had
        no p_value.
    ``significant`` (bool)
        ``p_adj < fdr_threshold``.

    Beyond ``tables['results']`` the payload also exposes ``params``
    (resolved knob set), the addon §2.7 envelope keys, and ``summary``
    with:

    ``n_pairs_tested`` / ``n_pairs_skipped`` (int)
        Contrasts that were dispatched / dropped because a group had
        fewer than 2 cells.
    ``n_rows``, ``n_significant``, ``n_switched`` (int)
        Result-table tallies.
    ``n_genes_skipped`` (dict)
        ``reason -> count`` summed over the dispatched contrasts, with a
        zero entry for every reason this ``method`` can produce. Reasons:
        ``single_transcript_gene``, ``no_finite_delta_pi``,
        ``below_min_delta_pi``, ``fewer_than_2_cells_with_finite_pi``
        (Δπ method); ``single_transcript_gene``,
        ``fewer_than_2_active_isoforms``,
        ``zero_pooled_count_in_a_group``,
        ``degenerate_contingency_table`` (JSD method). A gene absent
        from ``results`` is always accounted for here — "not tested"
        is never confusable with "tested, no switch".
    ``method`` (str)
        Echoes the dispatcher choice.

    Raises
    ------
    ValueError
        ``along`` is numeric (hint points at :func:`tl.traj_switch`);
        ``along`` is not on ``gene.obs``;
        ``method`` is not one of ``{"delta_pi_ttest", "jsd_chi2"}``;
        ``along`` has fewer than 2 distinct states;
        ``contrasts`` is unknown / empty / references unobserved
        states;
        ``contrasts="one_vs_rest"`` without a valid ``ref_state``;
        ``method="delta_pi_ttest"`` with ``layer`` absent from the
        transcript modality;
        transcript modality lacks ``var['gene_id']``.

    Warns
    -----
    UserWarning
        When at least one contrast ran but the results table is empty.
        The message names the dominant skip reason and the knob that
        controls it, so a zero-row result is always actionable.
    """
    if copy:
        ldata = ldata.copy()
    if method not in ("delta_pi_ttest", "jsd_chi2"):
        raise ValueError(
            f"tl.switch: unknown method={method!r} (expected "
            "'delta_pi_ttest' or 'jsd_chi2')."
        )
    tx_ad = resolve_modality(ldata, "transcript")
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.switch requires var['gene_id'] on the transcript modality."
        )
    if along not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"tl.switch: along={along!r} not in gene.obs.columns."
        )

    col = gene_modality(ldata).obs[along]
    if pd.api.types.is_numeric_dtype(col):
        raise ValueError(
            f"tl.switch: along={along!r} is numeric. tl.switch only "
            "handles categorical along (cell-subgroup switches). For "
            "continuous trajectories (pseudotime, Slingshot / Palantir "
            "lineages) use sclr.tl.traj_switch — it supports per-lineage "
            "spline fits, branch-aware testing, and switch-point "
            "estimation. If you really want a quick categorical proxy, "
            "manually bin the column first, e.g. "
            f"ldata.mod['gene'].obs['{along}_bin'] = pd.qcut("
            f"ldata.mod['gene'].obs['{along}'], q=5, labels=False).astype('category')."
        )
    states, unique_states, ref_state, alt_state = _resolve_states(
        col, ref_state=ref_state, alt_state=alt_state,
    )
    pair_list = _resolve_contrasts(
        contrasts,
        unique_states=unique_states,
        ref_state=ref_state, alt_state=alt_state,
        along_name=along,
    )

    gene_to_idx = resolve_gene_groups(tx_ad)
    tx_names = list(tx_ad.var_names.astype(str))

    # Materialize the source matrix (and, for the Δπ path, its NaN mask)
    # exactly once — both are reused across every contrast.
    proportions = None
    finite = None
    counts = None
    if method == "delta_pi_ttest":
        if layer not in tx_ad.layers:
            raise ValueError(
                f"tl.switch: layer {layer!r} not on transcript modality."
            )
        P = tx_ad.layers[layer]
        # The layer stores 0.0 for a gene the cell never detected, which
        # would otherwise be averaged in as "π = 0" rather than skipped;
        # decode those blocks back to NaN before any reduction sees them.
        proportions = nan_undetected_composition(
            P.toarray() if sp.issparse(P) else np.asarray(P),
            gene_to_idx,
            caller=f"tl.switch(layer={layer!r})",
        )
        finite = ~np.isnan(proportions)
    else:
        counts = resolve_counts_matrix(
            tx_ad, counts_layer, caller="tl.switch(jsd_chi2)",
            require_nonnegative_int=True,
        )

    all_rows: list[dict] = []
    skipped: Counter = Counter()
    n_pairs_skipped = 0
    for a, b in pair_list:
        mask_a = states == a
        mask_b = states == b
        if mask_a.sum() < 2 or mask_b.sum() < 2:
            # A single under-populated pair shouldn't abort a
            # multi-contrast run; n_pairs_skipped makes it observable.
            n_pairs_skipped += 1
            continue
        if method == "delta_pi_ttest":
            rows, pair_skipped = _switch_delta_pi_ttest(
                tx_names=tx_names, gene_to_idx=gene_to_idx,
                proportions=proportions, finite=finite,
                mask_ref=mask_a, mask_alt=mask_b,
                ref_state=a, alt_state=b, min_delta_pi=min_delta_pi,
            )
        else:
            rows, pair_skipped = _switch_jsd_chi2(
                tx_names=tx_names, gene_to_idx=gene_to_idx, counts=counts,
                mask_ref=mask_a, mask_alt=mask_b,
                ref_state=a, alt_state=b,
            )
        all_rows.extend(rows)
        skipped.update(pair_skipped)

    index_cols = ["gene_id", "group_a", "group_b"]
    ordered_cols = index_cols + [
        c for c in _RESULT_COLS if c not in ("group_a", "group_b")
    ]
    if all_rows:
        df = pd.DataFrame(all_rows)
        # BH per-(group_a, group_b) stratum — match tl.dtu convention so
        # multi-contrast switch results have honest per-pair p_adj.
        df = apply_bh_per_pair(df, p_col="p_value", pair_cols=("group_a", "group_b"))
        df["significant"] = df["p_adj"] < fdr_threshold
        # Explicit selection, not reindex: a row builder that ever drops
        # a field should raise here rather than emit a silent NaN column.
        df = df[ordered_cols].set_index(index_cols)
    else:
        df = pd.DataFrame(columns=ordered_cols).set_index(index_cols)

    n_pairs_tested = len(pair_list) - n_pairs_skipped
    skip_counts = {r: int(skipped.get(r, 0)) for r in _SKIP_HINTS[method]}
    if n_pairs_tested and df.empty:
        warnings.warn(
            _empty_result_hint(skip_counts, method=method,
                               min_delta_pi=min_delta_pi),
            UserWarning, stacklevel=2,
        )

    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "along": along,
            "method": method,
            "contrasts": (contrasts if isinstance(contrasts, str)
                          else "<custom_pair_list>"),
            "ref_state": ref_state, "alt_state": alt_state,
            "layer": layer, "counts_layer": counts_layer,
            "min_delta_pi": min_delta_pi,
            "fdr_threshold": fdr_threshold,
        },
        tables={"results": df},
        source_modality="transcript",
        feature_axis="gene",
        summary={
            "n_pairs_tested": int(n_pairs_tested),
            "n_pairs_skipped": int(n_pairs_skipped),
            "n_rows": int(len(df)),
            "n_significant": int(df["significant"].sum()) if len(df) else 0,
            "n_switched": int(df["is_switched"].sum()) if len(df) else 0,
            "n_genes_skipped": skip_counts,
            "method": str(method),
        },
    )
    return ldata if copy else None


def _empty_result_hint(
    skip_counts: dict[str, int], *, method: str, min_delta_pi: float,
) -> str:
    """Actionable message for a contrast set that produced zero rows."""
    ranked = sorted(skip_counts.items(), key=lambda kv: -kv[1])
    if not ranked or ranked[0][1] == 0:
        return (
            f"tl.switch: method={method!r} produced no result rows and no "
            "gene was skipped — the transcript modality has no genes at all "
            "in var['gene_id']."
        )
    top, n_top = ranked[0]
    hint = _SKIP_HINTS[method][top].replace("{min_delta_pi}", str(min_delta_pi))
    breakdown = ", ".join(f"{k}={v}" for k, v in ranked if v)
    return (
        f"tl.switch: method={method!r} produced no result rows. Dominant "
        f"reason: {top} ({n_top} genes) — {hint}. Full breakdown: "
        f"{breakdown}. The same counts are in "
        "uns[key_added]['summary']['n_genes_skipped']."
    )
