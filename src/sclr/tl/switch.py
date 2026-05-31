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
where the method doesn't compute them.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import ttest_ind

from sclr._exceptions import StatisticalError
from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._contingency import fisher_chi2_dispatch, topk_or_active_pool
from sclr._stats._fdr import bh_fdr
from sclr._stats._topology import is_dominant_switched, jsd_squared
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


def _resolve_states(
    col: pd.Series,
    *,
    ref_state, alt_state,
) -> tuple[np.ndarray, list, object, object]:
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
    ref_state = str(ref_state)
    alt_state = str(alt_state)
    return states, unique_states, ref_state, alt_state


def _switch_delta_pi_ttest(
    *, tx_ad, gene_to_idx, P_dense, mask_ref, mask_alt,
    ref_state, alt_state, min_delta_pi: float,
) -> list[dict]:
    """Per-gene Welch t-test on dominant-tx proportion between two states.

    For each gene with ≥ 2 transcripts, compares per-cell proportion
    (``P_dense``) between ``mask_ref`` and ``mask_alt`` cells. Picks
    the transcript with the largest |Δπ|; skips genes whose |Δπ|
    falls under ``min_delta_pi`` or whose post-NaN filter leaves fewer
    than 2 cells on either side.
    """
    rows = []
    for gene, idx in gene_to_idx.items():
        if len(idx) < 2:
            continue
        cols = P_dense[:, idx]
        mean_ref = np.nanmean(cols[mask_ref], axis=0)
        mean_alt = np.nanmean(cols[mask_alt], axis=0)
        if np.isnan(mean_ref).all() or np.isnan(mean_alt).all():
            continue
        delta = mean_alt - mean_ref
        j_max = int(np.nanargmax(np.abs(delta)))
        d_max = float(delta[j_max])
        if abs(d_max) < min_delta_pi:
            continue
        ref_vals = cols[mask_ref, j_max]
        alt_vals = cols[mask_alt, j_max]
        ref_vals = ref_vals[~np.isnan(ref_vals)]
        alt_vals = alt_vals[~np.isnan(alt_vals)]
        if ref_vals.size < 2 or alt_vals.size < 2:
            continue
        res = ttest_ind(ref_vals, alt_vals, equal_var=False, nan_policy="omit")
        # dominant tx ids per side use argmax of per-state mean proportions
        dom_a_pos = int(np.nanargmax(mean_ref))
        dom_b_pos = int(np.nanargmax(mean_alt))
        rows.append({
            "gene_id": gene,
            "group_a": str(ref_state),
            "group_b": str(alt_state),
            "method": "delta_pi_ttest",
            "dominant_tx_a": str(tx_ad.var_names[idx[dom_a_pos]]),
            "dominant_tx_b": str(tx_ad.var_names[idx[dom_b_pos]]),
            "dominant_tx_id": str(tx_ad.var_names[idx[j_max]]),
            "delta_pi_max": d_max,
            "ref_pi": float(mean_ref[j_max]),
            "alt_pi": float(mean_alt[j_max]),
            "jsd": float("nan"),
            "is_switched": bool(dom_a_pos != dom_b_pos),
            "statistic": float(res.statistic),
            "p_value": float(res.pvalue),
        })
    return rows


def _switch_jsd_chi2(
    *, tx_ad, gene_to_idx, counts_dense, mask_ref, mask_alt,
    ref_state, alt_state, min_active_total: int = 1,
) -> list[dict]:
    """Per-gene JSD + χ² + dominant-isoform switch indicator.

    For each gene with ≥ 2 transcripts and ≥ 2 *active* transcripts
    (active = pooled count > ``min_active_total``), pools per-state
    counts, normalises to per-state isoform fraction vectors ``fA`` /
    ``fB``, computes the Jensen-Shannon divergence squared, flags the
    dominant-isoform switch, and runs Fisher / χ² on the
    (groups × active isoforms) contingency table. Genes for which the
    contingency reduces to a degenerate table (zero row/col sum, or
    less than 2 × 2 after filtering) are skipped via the dedicated
    :class:`~sclr._exceptions.StatisticalError` from
    :func:`sclr._stats._contingency.fisher_chi2_dispatch`.
    """
    rows = []
    for gene, idx in gene_to_idx.items():
        if len(idx) < 2:
            continue
        gene_counts = counts_dense[:, idx]
        pooled_a = gene_counts[mask_ref].sum(axis=0).astype(np.float64)
        pooled_b = gene_counts[mask_alt].sum(axis=0).astype(np.float64)
        active = (pooled_a + pooled_b) > min_active_total
        if int(active.sum()) < 2:
            continue
        pA = pooled_a[active]
        pB = pooled_b[active]
        total_a = float(pA.sum())
        total_b = float(pB.sum())
        if total_a == 0 or total_b == 0:
            continue
        fA = pA / total_a
        fB = pB / total_b
        # fA / fB are constructed to sum to exactly 1, so jsd_squared
        # cannot raise its ValueError here — let any unexpected error
        # surface instead of silently dropping the gene.
        jsd = jsd_squared(fA, fB)
        switched, dom_a_idx, dom_b_idx = is_dominant_switched(fA, fB)
        active_idx = np.where(active)[0]
        dom_a_pos = int(active_idx[dom_a_idx])
        dom_b_pos = int(active_idx[dom_b_idx])
        # χ² on (groups × active isoforms) contingency. The dispatcher
        # raises StatisticalError on degenerate tables (zero row/col
        # sum, < 2×2 after filter) — that is the documented "skip this
        # gene" path. Any other exception is a bug and is left to
        # propagate.
        table, _ = topk_or_active_pool(
            np.vstack([pooled_a, pooled_b]).astype(np.int64),
            top_k=None, min_active_total=int(min_active_total),
        )
        try:
            stat, pval, _method = fisher_chi2_dispatch(table)
        except StatisticalError:
            continue
        # Effect size for parity with t-test path: take the dominant-A
        # isoform's per-group proportion as ref_pi/alt_pi, |Δ| as scale.
        ref_pi = float(fA[dom_a_idx])
        alt_pi = float(fB[dom_a_idx])
        delta_pi_max = float(np.max(np.abs(fA - fB)))
        rows.append({
            "gene_id": gene,
            "group_a": str(ref_state),
            "group_b": str(alt_state),
            "method": "jsd_chi2",
            "dominant_tx_a": str(tx_ad.var_names[idx[dom_a_pos]]),
            "dominant_tx_b": str(tx_ad.var_names[idx[dom_b_pos]]),
            "dominant_tx_id": str(tx_ad.var_names[idx[dom_a_pos]]),
            "delta_pi_max": delta_pi_max,
            "ref_pi": ref_pi,
            "alt_pi": alt_pi,
            "jsd": float(jsd),
            "is_switched": bool(switched),
            "statistic": float(stat),
            "p_value": float(pval),
        })
    return rows


def _resolve_contrasts(
    contrasts: SwitchContrasts,
    *,
    unique_states: list,
    ref_state,
    alt_state,
    along_name: str,
) -> list[tuple]:
    """Materialize the contrasts argument into an explicit pair list.

    - ``"auto"`` / ``"extreme"`` ⇒ single pair ``(ref_state, alt_state)``
      (the legacy single-pair behaviour).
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
            from itertools import combinations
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


def _run_one_contrast(
    *,
    method: SwitchMethod,
    tx_ad,
    gene_to_idx,
    states,
    a,
    b,
    layer: str,
    counts: Optional[np.ndarray],
    proportions: Optional[np.ndarray],
    min_delta_pi: float,
) -> list[dict]:
    """Dispatch a single (a, b) contrast through the chosen method.

    Returns an empty list when either ``a`` or ``b`` has fewer than 2
    cells in ``states`` — that pair is recorded in
    ``summary['n_pairs_skipped']`` upstream so the skip surfaces in the
    payload (no silent loss).
    """
    mask_a = (states == a) if not pd.isna(a) else np.zeros_like(states, bool)
    mask_b = (states == b) if not pd.isna(b) else np.zeros_like(states, bool)
    if mask_a.sum() < 2 or mask_b.sum() < 2:
        # A single bad pair shouldn't abort a multi-contrast run; the
        # empty-rows branch in switch() bumps n_pairs_skipped so the
        # decision is observable from the payload.
        return []
    if method == "delta_pi_ttest":
        return _switch_delta_pi_ttest(
            tx_ad=tx_ad, gene_to_idx=gene_to_idx, P_dense=proportions,
            mask_ref=mask_a, mask_alt=mask_b,
            ref_state=a, alt_state=b, min_delta_pi=min_delta_pi,
        )
    return _switch_jsd_chi2(
        tx_ad=tx_ad, gene_to_idx=gene_to_idx, counts_dense=counts,
        mask_ref=mask_a, mask_alt=mask_b,
        ref_state=a, alt_state=b,
    )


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
          ``(ref_state, alt_state)`` (legacy behaviour).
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
        is below this in each contrast.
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
    (resolved knob set), ``summary`` (``n_pairs_tested``,
    ``n_pairs_skipped``, ``n_rows``, ``n_significant``, ``n_switched``,
    ``method``) and the addon §2.7 envelope keys.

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
    """
    if copy:
        ldata = ldata.copy()
    if method not in ("delta_pi_ttest", "jsd_chi2"):
        raise ValueError(
            f"tl.switch: unknown method={method!r} (expected "
            "'delta_pi_ttest' or 'jsd_chi2')."
        )
    if "transcript" not in ldata.mod:

        raise ValueError("tl.switch" + f" requires modality {'transcript'!r}.")
    tx_ad = ldata.mod['transcript']
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.switch requires var['gene_id'] on the transcript modality."
        )
    if along not in ldata.mod['gene'].obs.columns:
        raise ValueError(
            f"tl.switch: along={along!r} not in gene.obs.columns."
        )

    col = ldata.mod['gene'].obs[along]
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

    # Materialize the appropriate source matrix exactly once
    proportions = None
    counts = None
    if method == "delta_pi_ttest":
        if layer not in tx_ad.layers:
            raise ValueError(
                f"tl.switch: layer {layer!r} not on transcript modality."
            )
        P = tx_ad.layers[layer]
        proportions = (
            P.toarray() if sp.issparse(P) else np.asarray(P)
        ).astype(np.float64)
    else:
        counts = resolve_counts_matrix(
            tx_ad, counts_layer, caller="tl.switch(jsd_chi2)",
            require_nonnegative_int=True,
        )

    all_rows: list[dict] = []
    pairs_skipped: list[tuple] = []
    for a, b in pair_list:
        rows = _run_one_contrast(
            method=method, tx_ad=tx_ad, gene_to_idx=gene_to_idx,
            states=states, a=a, b=b,
            layer=layer, counts=counts, proportions=proportions,
            min_delta_pi=min_delta_pi,
        )
        if not rows:
            pairs_skipped.append((a, b))
            continue
        all_rows.extend(rows)

    if all_rows:
        df = pd.DataFrame(all_rows)
        # BH per-(group_a, group_b) stratum — match tl.dtu convention so
        # multi-contrast switch results have honest per-pair p_adj.
        from sclr._stats._fdr import apply_bh_per_pair
        df = apply_bh_per_pair(df, p_col="p_value", pair_cols=("group_a", "group_b"))
        df["significant"] = (df["p_adj"] < fdr_threshold).fillna(False)
        for col_name in _RESULT_COLS:
            if col_name not in df.columns:
                df[col_name] = np.nan
        # MultiIndex (gene_id, group_a, group_b) matches tl.dtu shape
        df = df[["gene_id", "group_a", "group_b"] + [
            c for c in _RESULT_COLS if c not in ("group_a", "group_b")
        ]]
        df = df.set_index(["gene_id", "group_a", "group_b"])
    else:
        cols = ["gene_id", "group_a", "group_b"] + [
            c for c in _RESULT_COLS if c not in ("group_a", "group_b")
        ]
        df = pd.DataFrame(columns=cols).set_index(["gene_id", "group_a", "group_b"])

    write_uns_payload(
        ldata.mod['gene'],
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
            "n_pairs_tested": int(len(pair_list) - len(pairs_skipped)),
            "n_pairs_skipped": int(len(pairs_skipped)),
            "n_rows": int(len(df)),
            "n_significant": int(df["significant"].sum()) if len(df) else 0,
            "n_switched": int(df["is_switched"].sum()) if len(df) else 0,
            "method": str(method),
        },
    )
    return ldata if copy else None
