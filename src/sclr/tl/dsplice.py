"""Event-level differential splicing on ``mod['event']``.

Per event and group pair: Welch's t-test or Mann-Whitney U on per-cell
ψ, or the Longcell beta-binomial LRT (Fu et al. 2025) on per-cell
inclusion / exclusion counts. Inclusion is the smaller-coordinate
alternative for A5SS / A3SS / AF / AL / MX and the empty junction list
for RI, so RI events are never measurable from junction counts.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import chi2, mannwhitneyu, ttest_ind

from sclr._resolvers import (
    dense_subframe,
    require_layer,
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._models import bb_lrt_pooled_vs_split
from sclr._stats._testing import apply_bh_per_pair

DSPLICEMethod = Literal["t_test", "wilcoxon", "beta_binomial"]

_INDEX_COLS = ["event_id", "group_a", "group_b"]
_RESULT_COLS = ["statistic", "p_value", "p_adj", "effect_size", "n_a", "n_b"]


def dsplice(
    ldata: LongData,
    groupby: str,
    *,
    method: DSPLICEMethod = "t_test",
    reference: str | None = None,
    min_coverage: int = 10,
    min_cells_per_group: int = 5,
    event_types: list[str] | None = None,
    key_added: str = "dsplice",
    copy: bool = False,
) -> LongData | None:
    """Per-event differential splicing between groups.

    Parameters
    ----------
    ldata
        Container with an ``event`` modality from :func:`sclr.pp.compute_psi`.
    groupby
        Cell-group column (``ldata.obs``, ``mod['event'].obs`` or
        ``mod['gene'].obs``).
    method
        ``"t_test"`` (Welch on ψ), ``"wilcoxon"`` (Mann-Whitney U on ψ)
        or ``"beta_binomial"`` (LRT on inclusion vs total, χ² 2 df).
    reference
        Compare every other group against this one; ``None`` tests all
        unordered pairs.
    min_coverage
        A cell enters an event's test only when its inclusion +
        exclusion count reaches this.
    min_cells_per_group
        Skip a (event, pair) when either group has fewer covered cells.
    event_types
        Restrict to these ``var['event_type']`` values.
    key_added
        Key under ``ldata.mod['event'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['event'].uns[key_added]['tables']
    ['results']`` is indexed by ``(event_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH within each pair),
    ``effect_size`` (ψ_b − ψ_a; means, or medians for ``"wilcoxon"``),
    ``n_a`` and ``n_b``. Events whose inclusion side was never measured
    (``var['psi_incomputable']``) are dropped with a warning; untestable
    (event, pair) combinations are absent rather than NaN.
    """
    if copy:
        ldata = ldata.copy()
    ev = ldata.require("event")
    dispatch = {
        "t_test": _dsplice_t,
        "wilcoxon": _dsplice_wilcoxon,
        "beta_binomial": _dsplice_bb,
    }
    if method not in dispatch:
        msg = f"method={method!r}; expected one of {list(dispatch)}"
        raise ValueError(msg)
    fn = dispatch[method]

    if "psi_incomputable" not in ev.var.columns:
        msg = "mod['event'].var has no 'psi_incomputable' column; rebuild the event modality with pp.compute_psi."
        raise ValueError(msg)
    unmeasured = ev.var["psi_incomputable"].to_numpy(dtype=bool)
    selected = np.ones(ev.n_vars, dtype=bool)
    if event_types is not None:
        selected = ev.var["event_type"].isin(event_types).to_numpy()
    keep = selected & ~unmeasured
    n_unmeasured = int((selected & unmeasured).sum())
    if n_unmeasured:
        warnings.warn(
            f"{n_unmeasured} of {int(selected.sum())} event(s) have a side that was "
            "never measured (var['psi_incomputable']) and are dropped; "
            "detect_events gives every RI event an empty inclusion list.",
            UserWarning,
            stacklevel=2,
        )
    event_ids = ev.var_names[keep]
    psi = dense_subframe(ev, ev.X, event_ids).to_numpy()
    incl = dense_subframe(
        ev, require_layer(ev, "inclusion", modality="event", producer="sclr.pp.compute_psi"), event_ids,
    ).to_numpy()
    excl = dense_subframe(
        ev, require_layer(ev, "exclusion", modality="event", producer="sclr.pp.compute_psi"), event_ids,
    ).to_numpy()

    groups = resolve_group_labels(ldata, groupby, modality="event")
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        msg = f"need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}"
        raise ValueError(msg)
    pairs = resolve_group_pairs(group_labels, reference=reference)
    masks = {label: groups == label for label in group_labels}

    rows: list[dict] = []
    for e_idx, event_id in enumerate(event_ids):
        covered = (incl[:, e_idx] + excl[:, e_idx]) >= min_coverage
        for g_a, g_b in pairs:
            mask_a = masks[g_a] & covered
            mask_b = masks[g_b] & covered
            if mask_a.sum() < min_cells_per_group or mask_b.sum() < min_cells_per_group:
                continue
            row = fn(psi[:, e_idx], incl[:, e_idx], excl[:, e_idx], mask_a, mask_b)
            if row is not None:
                row.update(event_id=event_id, group_a=g_a, group_b=g_b)
                rows.append(row)

    df = pd.DataFrame(rows, columns=_INDEX_COLS + _RESULT_COLS)
    df = apply_bh_per_pair(df, p_col="p_value").set_index(_INDEX_COLS)[_RESULT_COLS]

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
        summary={
            "n_events_tested": int(df.index.get_level_values("event_id").nunique()),
            "n_events_unmeasured": n_unmeasured,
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
    """Longcell GLRT: per-group vs pooled beta-binomial fits, χ² with 2 df."""
    total = incl + excl
    k_a, n_a = incl[mask_a], total[mask_a]
    k_b, n_b = incl[mask_b], total[mask_b]
    keep_a, keep_b = n_a > 0, n_b > 0
    stat = bb_lrt_pooled_vs_split(k_a, n_a, k_b, n_b)
    if stat is None:
        return None
    return {
        "statistic": float(stat),
        "p_value": float(chi2.sf(stat, df=2)),
        "effect_size": float(
            (k_b[keep_b] / n_b[keep_b]).mean() - (k_a[keep_a] / n_a[keep_a]).mean()
        ),
        "n_a": int(keep_a.sum()),
        "n_b": int(keep_b.sum()),
    }
