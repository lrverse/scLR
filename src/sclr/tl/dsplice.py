"""Event-level differential splicing.

Three methods that operate on ``mod['event']`` (created by
:func:`pp.compute_psi`):

- ``"t_test"``     — Welch's t-test on ψ values per event;
- ``"wilcoxon"``  — Mann-Whitney U on ψ values;
- ``"beta_binomial"`` — likelihood-ratio test on per-event inclusion
  vs exclusion counts (uses ``layers['inclusion']`` / ``['exclusion']``).

What "inclusion" means per event type
-------------------------------------
``inclusion`` / ``exclusion`` come straight from
``catalog.detect_events`` and are **not** uniformly "spliced in" vs
"spliced out":

- ``SE`` — inclusion = the two junctions flanking the cassette exon, so
  ψ really is the exon-inclusion ratio.
- ``RI`` — inclusion is an **empty junction list**. ``pp.compute_psi``
  therefore cannot measure the retained form and marks such events NaN
  (see "Unmeasured inclusion" below).
- ``A5SS`` / ``A3SS`` / ``AF`` / ``AL`` / ``MX`` — inclusion is the
  **smaller-coordinate** alternative (donor, acceptor, first/last exon,
  or mutually-exclusive exon). It is a *positional* label, so a positive
  ``effect_size`` means "shifted towards the smaller-coordinate site",
  not "more spliced in".

Which cells enter a test
------------------------
A (cell, event) enters only when ``inclusion + exclusion >=
min_coverage``; on top of that the ψ-based methods drop cells whose ψ is
NaN (``pp.compute_psi`` writes NaN below its own ``min_total``). Events
and (event, pair) comparisons that fail these floors are **absent** from
the result table, never recorded as a NaN row — so a missing event never
means "tested and not significant". The per-reason counts land in the
payload's ``summary``.

Unmeasured inclusion
--------------------
An event whose inclusion side was never observed (inclusion ≡ 0 across
all cells *and* ψ ≡ NaN, while exclusion is non-zero) is dropped with a
``UserWarning``: the counts cannot distinguish "no inclusion" from "the
inclusion junctions are not in ``mod['junction']``". Every ``RI`` event
from ``detect_events`` is in this state; so is any event whose inclusion
junctions were removed by :func:`pp.filter_junctions`. Without this
guard the beta-binomial path would happily report ``ψ_a = ψ_b = 0``,
``p ≈ 1`` for them.
"""

from __future__ import annotations

import warnings
from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import chi2, mannwhitneyu, ttest_ind

from lrdata import LongData
from sclr._resolvers import (
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair

DSPLICEMethod = Literal["t_test", "wilcoxon", "beta_binomial"]

_ID_COLUMNS = ["event_id", "group_a", "group_b"]
_VALUE_COLUMNS = ["statistic", "p_value", "p_adj", "effect_size", "n_a", "n_b"]


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def dsplice(
    ldata: LongData,
    groupby: str,
    *,
    method: DSPLICEMethod = "t_test",
    reference: Optional[str] = None,
    min_coverage: int = 10,
    min_cells_per_group: int = 5,
    event_types: Optional[list[str]] = None,
    key_added: str = "dsplice",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-event differential splicing test.

    Parameters
    ----------
    ldata
        Target container with an ``event`` modality (from
        :func:`sclr.pp.compute_psi`).
    groupby
        Cell-group column, resolved by
        :func:`sclr._resolvers.resolve_obs_groups` (``ldata.obs`` →
        ``mod["event"].obs`` → ``mod["gene"].obs``).
    method
        One of ``"t_test"``, ``"wilcoxon"``, ``"beta_binomial"``.
    reference
        See :func:`tl.dtu`.
    min_coverage
        Per-cell-event inclusion+exclusion total below which the cell is
        dropped from that event's test sample (matches the ψ NaN
        threshold from :func:`pp.compute_psi`).
    min_cells_per_group
        Skip events where either group has fewer than this many covered
        cells.
    event_types
        Optional subset of ``var['event_type']``; default: all events
        present.
    key_added
        ``ldata.mod["event"].uns[key_added]``.
    copy
        Standard semantics.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.

    Results
    -------
    ``ldata.mod["event"].uns[key_added]`` is the canonical payload; its
    ``tables["results"]`` is indexed by ``(event_id, group_a, group_b)``
    with columns ``statistic``, ``p_value``, ``p_adj`` (BH within each
    pair), ``effect_size`` (ψ_b − ψ_a; means for ``t_test`` /
    ``beta_binomial``, medians for ``wilcoxon``), ``n_a`` and ``n_b``
    (cells contributing per side). ``summary`` reports how many events
    were tested and how many were dropped, by reason — see the module
    docstring for what the drop reasons mean.

    Raises
    ------
    ValueError
        Event modality not present, ``groupby`` unresolvable, fewer than
        two groups, unknown ``method``, or ``event_types`` requested on
        an event modality that has no ``var['event_type']``.
    """
    if copy:
        ldata = ldata.copy()

    if "event" not in ldata.mod:
        raise ValueError("tl.dsplice requires modality 'event'.")
    ev = ldata.mod["event"]

    dispatch = {
        "t_test": _dsplice_t,
        "wilcoxon": _dsplice_wilcoxon,
        "beta_binomial": _dsplice_bb,
    }
    if method not in dispatch:
        raise ValueError(
            f"tl.dsplice: method={method!r}; expected one of {list(dispatch)}."
        )
    fn = dispatch[method]

    missing = [name for name in ("inclusion", "exclusion")
               if name not in ev.layers]
    if missing:
        raise ValueError(
            f"tl.dsplice: mod['event'] lacks layer(s) {missing!r} (have: "
            f"{sorted(ev.layers)!r}). Rebuild the modality with pp.compute_psi."
        )
    # Densified in the input dtype — compute_psi writes float32, and these
    # are the three largest arrays in the call.
    psi = _dense(ev.X)
    incl = _dense(ev.layers["inclusion"])
    excl = _dense(ev.layers["exclusion"])
    event_ids = ev.var_names.to_numpy()

    if event_types is not None:
        if "event_type" not in ev.var.columns:
            raise ValueError(
                "tl.dsplice: event_types= was requested but mod['event'].var "
                "has no 'event_type' column, so the subset cannot be applied."
            )
        keep = ev.var["event_type"].isin(event_types).to_numpy()
        psi, incl, excl = psi[:, keep], incl[:, keep], excl[:, keep]
        event_ids = event_ids[keep]

    groups = resolve_group_labels(
        ldata, groupby, caller="tl.dsplice", modality="event"
    )
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValueError(
            f"tl.dsplice: need ≥2 groups in obs[{groupby!r}]; got "
            f"{group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference=reference)
    masks = {label: groups == label for label in group_labels}

    if "psi_incomputable" in ev.var.columns:
        unmeasured = ev.var["psi_incomputable"].to_numpy(dtype=bool)
    else:
        # Older event modalities predate the flag. Inclusion ≡ 0 with ψ ≡ NaN
        # is the fingerprint of an inclusion side that was never measured — a
        # genuinely-zero inclusion with real coverage yields ψ = 0, not NaN.
        # It cannot see the mirror case (a missing *exclusion* side leaves
        # inclusion > 0, so the test reads False and the event is scored),
        # which is why pp.compute_psi now records the fact directly.
        unmeasured = (
            (incl.sum(axis=0) == 0)
            & (excl.sum(axis=0) > 0)
            & np.isnan(psi).all(axis=0)
        )
    if unmeasured.any():
        warnings.warn(
            f"tl.dsplice: {int(unmeasured.sum())} of {len(event_ids)} event(s) "
            "have a side that was never measured and were dropped. "
            "detect_events gives every RI event an empty inclusion-junction "
            "list; pp.filter_junctions can leave an event without either side. "
            "See mod['event'].var['psi_incomputable'].",
            UserWarning,
            stacklevel=2,
        )

    n_skipped_coverage = 0
    n_skipped_comparisons = 0
    rows: list[dict] = []
    for e_idx, event_id in enumerate(event_ids):
        if unmeasured[e_idx]:
            continue
        psi_col = psi[:, e_idx]
        incl_col = incl[:, e_idx]
        excl_col = excl[:, e_idx]
        covered = (incl_col + excl_col) >= min_coverage
        if covered.sum() < 2 * min_cells_per_group:
            n_skipped_coverage += 1
            continue
        for g_a, g_b in pairs:
            mask_a = masks[g_a] & covered
            mask_b = masks[g_b] & covered
            if (
                mask_a.sum() < min_cells_per_group
                or mask_b.sum() < min_cells_per_group
            ):
                n_skipped_comparisons += 1
                continue
            row = fn(psi_col, incl_col, excl_col, mask_a, mask_b)
            if row is None:
                n_skipped_comparisons += 1
                continue
            row["event_id"] = event_id
            row["group_a"] = g_a
            row["group_b"] = g_b
            rows.append(row)

    df = pd.DataFrame(
        rows, columns=_ID_COLUMNS + [c for c in _VALUE_COLUMNS if c != "p_adj"],
    )
    df = apply_bh_per_pair(df, p_col="p_value")
    df = df[_ID_COLUMNS + _VALUE_COLUMNS].set_index(_ID_COLUMNS)

    write_uns_payload(
        ev,
        key_added,
        params={
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "min_coverage": min_coverage,
            "min_cells_per_group": min_cells_per_group,
            "event_types": event_types,
        },
        tables={"results": df},
        source_modality="event",
        feature_axis="event",
        summary={
            "n_events_considered": int(len(event_ids)),
            "n_events_tested": int(
                df.index.get_level_values("event_id").nunique()
            ),
            "n_events_unmeasured_inclusion": int(unmeasured.sum()),
            "n_events_skipped_coverage": int(n_skipped_coverage),
            "n_comparisons": int(len(df)),
            "n_comparisons_skipped": int(n_skipped_comparisons),
        },
    )
    return ldata if copy else None


def _dsplice_t(psi, incl, excl, mask_a, mask_b):
    a = psi[mask_a]
    b = psi[mask_b]
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if a.size < 2 or b.size < 2:
        return None
    res = ttest_ind(a, b, equal_var=False)
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "effect_size": float(b.mean() - a.mean()),
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def _dsplice_wilcoxon(psi, incl, excl, mask_a, mask_b):
    a = psi[mask_a]
    b = psi[mask_b]
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if a.size < 2 or b.size < 2:
        return None
    res = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "effect_size": float(np.median(b) - np.median(a)),
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def _dsplice_bb(psi, incl, excl, mask_a, mask_b):
    """Beta-binomial GLRT on inclusion vs total — Longcell-faithful.

    Per Longcell (Fu et al. 2025, ``yuntianf/Longcell``,
    ``R/GLRT_functions.R::GLRT``):

      - Per-cell observation: ``(k_i, n_i) = (inclusion, inclusion + exclusion)``.
      - Fit BB(α, β) by maximum likelihood **per group** (H₁) and on
        the pooled data (H₀).
      - Test statistic: ``2 · (nll_pooled − nll_a − nll_b)``.
      - χ² with df = **2** (4 free params under H₁ minus 2 under H₀).

    Earlier scLR releases used df = 1, which is anti-conservative
    (inflated false positives). df = 2 is the canonical Longcell choice.
    """
    total = incl + excl
    k_a, n_a = incl[mask_a], total[mask_a]
    k_b, n_b = incl[mask_b], total[mask_b]
    keep_a = n_a > 0
    keep_b = n_b > 0
    if keep_a.sum() < 2 or keep_b.sum() < 2:
        return None
    k_a, n_a = k_a[keep_a], n_a[keep_a]
    k_b, n_b = k_b[keep_b], n_b[keep_b]
    nll_pooled = _bb_fit(
        np.concatenate([k_a, k_b]), np.concatenate([n_a, n_b]),
    )
    nll_split = _bb_fit(k_a, n_a) + _bb_fit(k_b, n_b)
    stat = max(2.0 * (nll_pooled - nll_split), 0.0)
    if not np.isfinite(stat):
        return None
    return {
        "statistic": float(stat),
        "p_value": float(chi2.sf(stat, df=2)),
        "effect_size": float((k_b / n_b).mean() - (k_a / n_a).mean()),
        "n_a": int(k_a.size),
        "n_b": int(k_b.size),
    }


def _bb_nll(params, k, n):
    """Beta-binomial negative log-likelihood, (μ, ρ) parameterization.

    ``μ ∈ (0, 1)`` mean parameter, ``ρ ∈ (0, 1)`` over-dispersion
    (ρ → 0 = binomial, ρ → 1 = single draw); ``α = μ(1−ρ)/ρ``,
    ``β = (1−μ)(1−ρ)/ρ``. Computed as a sigmoid-transform of two
    unconstrained reals so the optimiser does not have to handle box
    constraints explicitly.
    """
    mu = 1.0 / (1.0 + np.exp(-params[0]))
    rho = 1.0 / (1.0 + np.exp(-params[1]))
    if rho <= 0 or rho >= 1:
        return np.inf
    a = mu * (1 - rho) / rho
    b = (1 - mu) * (1 - rho) / rho
    if a <= 0 or b <= 0:
        return np.inf
    return -(
        gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
        + gammaln(k + a) + gammaln(n - k + b) - gammaln(n + a + b)
        + gammaln(a + b) - gammaln(a) - gammaln(b)
    ).sum()


def _bb_fit(k, n):
    """Multi-start Nelder-Mead MLE for the BB (μ, ρ) parameters.

    Mirrors Longcell's ``mle_bb`` fallback: if the moment-based start
    fails to converge, retry from a battery of fixed (α, β) starts
    converted to (μ, ρ) space. Returns the best negative log-likelihood
    across attempts.
    """
    if (n == 0).all():
        return 0.0
    # Primary start: moment estimator from observed ψ.
    p0 = (k.sum() + 0.5) / (n.sum() + 1.0)
    primary = [np.log(p0 / (1 - p0)), np.log(0.1 / 0.9)]
    # Fallback starts: (α, β) ∈ {(0.5,0.5), (2,2), (1,3), (3,1)} converted
    # to (μ, ρ): μ = α/(α+β), ρ = 1/(α+β+1).
    starts = [primary]
    for a, b in ((0.5, 0.5), (2.0, 2.0), (1.0, 3.0), (3.0, 1.0)):
        mu = a / (a + b)
        rho = 1.0 / (a + b + 1.0)
        starts.append([
            np.log(mu / (1.0 - mu)),
            np.log(rho / (1.0 - rho)),
        ])

    best = float("inf")
    for x0 in starts:
        res = minimize(
            _bb_nll, x0, args=(k, n),
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 400},
        )
        if res.success and np.isfinite(res.fun) and res.fun < best:
            best = float(res.fun)
    return best
