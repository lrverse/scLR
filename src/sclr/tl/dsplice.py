"""Differential alternative splicing on the ``event`` modality.

Tests per-event inclusion ratios (ψ) across cell groups with one of
three methods:

- ``"t_test"`` — Welch's t-test on per-cell ψ (effect size: Δmean ψ,
  signed ``group_b − group_a``).
- ``"wilcoxon"`` — two-sided Mann-Whitney U on per-cell ψ (effect size:
  Δmedian ψ).
- ``"beta_binomial"`` — Longcell's generalised likelihood ratio test on
  per-cell ``(inclusion, inclusion + exclusion)`` counts, fitting a
  Beta-Binomial per group and pooled and comparing them with a 2-df χ²
  LRT (note: tests joint mean + dispersion shifts; effect size reported
  is empirical Δmean ψ).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData
from scipy.stats import chi2, mannwhitneyu, ttest_ind
from scipy.stats import t as student_t

from sclr._resolvers import (
    require_layer,
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._models import bb_lrt_pooled_vs_split
from sclr._stats._testing import apply_bh_per_pair
from sclr._stats._usage import group_sum_matrix
from sclr.pp._mudata_utils import safe_copy

__all__ = ["dsplice"]

DSpliceMethod = Literal["t_test", "wilcoxon", "beta_binomial"]
_METHODS: tuple[DSpliceMethod, ...] = ("t_test", "wilcoxon", "beta_binomial")
_INDEX_COLS = ["event_id", "group_a", "group_b"]
_RESULT_COLS = ["statistic", "p_value", "p_adj", "effect_size", "n_a", "n_b"]
_RESULT_DTYPES: dict[str, str] = {
    "statistic": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "effect_size": "float64",
    "n_a": "int64",
    "n_b": "int64",
}
_EVENT_CHUNK = 1024


def _empty_dsplice_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in _RESULT_COLS}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[_RESULT_COLS]


def _slice_dense_f64(mat, cols: np.ndarray) -> np.ndarray:
    sub = mat[:, cols]
    if hasattr(sub, "to_memory"):
        sub = sub.to_memory()
    if sp.issparse(sub):
        return sub.toarray().astype(np.float64, copy=False)
    return np.asarray(sub, dtype=np.float64)


def dsplice(
    ldata: LongData,
    groupby: str,
    *,
    method: DSpliceMethod = "t_test",
    reference: str | None = None,
    min_coverage: int = 5,
    min_cells_per_group: int = 5,
    event_types: Sequence[str] | None = None,
    key_added: str = "dsplice",
    copy: bool = False,
) -> LongData | None:
    """Test each splicing event for differential inclusion between cell groups.

    Parameters
    ----------
    ldata
        Container with ``mod['event']`` (from :func:`sclr.pp.compute_psi`,
        bearing ``layers['inclusion']`` and ``layers['exclusion']``).
    groupby
        Column of ``ldata.mod['gene'].obs`` with the cell group labels.
    method
        ``"t_test"``, ``"wilcoxon"`` or ``"beta_binomial"``.
    reference
        When given, test ``(reference, g)`` for every other group ``g``;
        otherwise every unordered pair ``(g_a, g_b)``.
    min_coverage
        Minimum ``inclusion + exclusion`` reads for a cell to count.
    min_cells_per_group
        Minimum valid covered cells in each group of a pair (``>= 2``).
    event_types
        Optional subset of ``ev.var['event_type']`` (e.g. ``["SE", "A5SS"]``).
    key_added
        Key under ``ldata.mod['event'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['event'].uns[key_added]['tables']
    ['results']`` is indexed by ``(event_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH per pair), ``effect_size``
    (``group_b − group_a``), ``n_a`` and ``n_b``. Untestable
    ``(event, pair)`` combinations are absent rather than NaN.
    """
    if method not in _METHODS:
        msg = f"method={method!r}; expected one of {list(_METHODS)}"
        raise ValueError(msg)
    if min_coverage < 0:
        msg = f"min_coverage must be >= 0; got {min_coverage!r}"
        raise ValueError(msg)
    if min_cells_per_group < 2:
        msg = f"min_cells_per_group must be >= 2; got {min_cells_per_group!r}"
        raise ValueError(msg)
    if isinstance(event_types, str):
        event_types = [event_types]

    ev = ldata.require("event")
    groups = resolve_group_labels(ldata, groupby, modality="event")
    group_labels = sorted(pd.unique(groups).tolist())
    pairs = resolve_group_pairs(group_labels, reference=reference)
    masks = {label: groups == label for label in group_labels}

    incl_raw = require_layer(ev, "inclusion", modality="event", producer="sclr.pp.compute_psi")
    excl_raw = require_layer(ev, "exclusion", modality="event", producer="sclr.pp.compute_psi")
    psi_raw = (
        None if method == "beta_binomial"
        else require_layer(ev, None, modality="event", producer="sclr.pp.compute_psi")
    )

    unmeasured = (
        ev.var["psi_incomputable"].fillna(value=True).to_numpy(dtype=bool)
        if "psi_incomputable" in ev.var.columns
        else np.zeros(ev.n_vars, dtype=bool)
    )
    if event_types is None:
        selected = np.ones(ev.n_vars, dtype=bool)
    else:
        if "event_type" not in ev.var.columns:
            msg = "mod['event'].var lacks 'event_type'; cannot filter by event_types=."
            raise ValueError(msg)
        selected = ev.var["event_type"].isin(list(event_types)).to_numpy()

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

    cand_cols = np.flatnonzero(keep)
    # Sparse coverage pre-filter: prune events with < min_cells_per_group in every pair.
    if cand_cols.size and sp.issparse(incl_raw) and sp.issparse(excl_raw):
        cov_floor = max(min_coverage, 1) if method == "beta_binomial" else min_coverage
        if cov_floor > 0:
            tot_sp = (incl_raw[:, cand_cols] + excl_raw[:, cand_cols]).tocsr()
            cov_bin = (tot_sp >= cov_floor).astype(np.float64)
            per_group_cov = group_sum_matrix(cov_bin, groups, group_labels)
            g_pos = {g: i for i, g in enumerate(group_labels)}
            any_pair_ok = np.zeros(cand_cols.size, dtype=bool)
            for g_a, g_b in pairs:
                any_pair_ok |= (
                    (per_group_cov[g_pos[g_a]] >= min_cells_per_group)
                    & (per_group_cov[g_pos[g_b]] >= min_cells_per_group)
                )
            cand_cols = cand_cols[any_pair_ok]

    # Convert sparse inputs to CSC once for fast O(nnz_chunk) column chunking.
    incl_src = incl_raw.tocsc() if sp.issparse(incl_raw) else incl_raw
    excl_src = excl_raw.tocsc() if sp.issparse(excl_raw) else excl_raw
    psi_src = psi_raw.tocsc() if (psi_raw is not None and sp.issparse(psi_raw)) else psi_raw
    ev_names = ev.var_names.to_numpy()

    rows: list[dict] = []
    for start in range(0, cand_cols.size, _EVENT_CHUNK):
        chunk_cols = cand_cols[start:start + _EVENT_CHUNK]
        incl_blk = _slice_dense_f64(incl_src, chunk_cols)
        excl_blk = _slice_dense_f64(excl_src, chunk_cols)
        if not np.isfinite(incl_blk).all() or not np.isfinite(excl_blk).all():
            msg = "mod['event'] inclusion/exclusion layers contain NaN or infinite values."
            raise ValueError(msg)
        if np.any(incl_blk < 0.0) or np.any(excl_blk < 0.0):
            msg = "mod['event'] inclusion/exclusion layers must be non-negative."
            raise ValueError(msg)
        tot_blk = incl_blk + excl_blk
        psi_blk = None if psi_src is None else _slice_dense_f64(psi_src, chunk_cols)

        if method == "t_test":
            _eval_t_chunk(
                psi_blk, tot_blk, ev_names[chunk_cols], pairs, masks,
                min_coverage=min_coverage, min_cells=min_cells_per_group, out=rows,
            )
            continue

        for local_i, col_idx in enumerate(chunk_cols):
            event_id = str(ev_names[col_idx])
            tot = tot_blk[:, local_i]
            if method == "wilcoxon":
                psi_col = psi_blk[:, local_i]
                valid = (tot >= min_coverage) & np.isfinite(psi_col)
                for g_a, g_b in pairs:
                    ma = masks[g_a] & valid
                    mb = masks[g_b] & valid
                    if int(ma.sum()) < min_cells_per_group or int(mb.sum()) < min_cells_per_group:
                        continue
                    row = _dsplice_wilcoxon(psi_col, incl_blk[:, local_i], excl_blk[:, local_i], ma, mb)
                    if row is not None:
                        row.update(event_id=event_id, group_a=g_a, group_b=g_b)
                        rows.append(row)
            else:
                valid = (tot >= min_coverage) & (tot > 0.0)
                inc_col = incl_blk[:, local_i]
                exc_col = excl_blk[:, local_i]
                for g_a, g_b in pairs:
                    ma = masks[g_a] & valid
                    mb = masks[g_b] & valid
                    if int(ma.sum()) < min_cells_per_group or int(mb.sum()) < min_cells_per_group:
                        continue
                    row = _dsplice_bb(None, inc_col, exc_col, ma, mb)
                    if row is not None:
                        row.update(event_id=event_id, group_a=g_a, group_b=g_b)
                        rows.append(row)

    if rows:
        df = apply_bh_per_pair(pd.DataFrame(rows), p_col="p_value").set_index(_INDEX_COLS)[_RESULT_COLS]
    else:
        df = _empty_dsplice_frame()

    if copy:
        ldata = safe_copy(ldata)
    write_uns_payload(
        ldata.require("event"),
        key_added,
        params={
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "min_coverage": min_coverage,
            "min_cells_per_group": min_cells_per_group,
            "event_types": list(event_types) if event_types is not None else None,
        },
        tables={"results": df},
        summary={
            "n_events_tested": int(df.index.get_level_values("event_id").nunique()),
            "n_events_unmeasured": n_unmeasured,
        },
    )
    return ldata if copy else None


def _eval_t_chunk(
    psi_blk: np.ndarray,
    tot_blk: np.ndarray,
    event_ids: np.ndarray,
    pairs: list[tuple[str, str]],
    masks: dict[str, np.ndarray],
    *,
    min_coverage: int,
    min_cells: int,
    out: list[dict],
) -> None:
    """Vectorised Welch's t-test across a chunk of events (signed ``group_b - group_a``)."""
    valid = (tot_blk >= min_coverage) & np.isfinite(psi_blk)
    clean = np.where(valid, psi_blk, 0.0)
    # Precompute per-group (n, mean, var) once across all pairs.
    n_by_g: dict[str, np.ndarray] = {}
    mu_by_g: dict[str, np.ndarray] = {}
    var_by_g: dict[str, np.ndarray] = {}
    for g, m in masks.items():
        vm = valid[m]
        xm = clean[m]
        n = vm.sum(axis=0).astype(np.float64)
        mu = np.divide(xm.sum(axis=0), n, out=np.full(n.shape, np.nan), where=n > 0.0)
        sse = np.where(vm, (xm - mu) ** 2, 0.0).sum(axis=0)
        var = np.divide(sse, n - 1.0, out=np.full(n.shape, np.nan), where=n > 1.0)
        n_by_g[g] = n
        mu_by_g[g] = mu
        var_by_g[g] = np.maximum(0.0, var)

    for g_a, g_b in pairs:
        na, nb = n_by_g[g_a], n_by_g[g_b]
        ok = (na >= min_cells) & (nb >= min_cells)
        if not ok.any():
            continue
        cols = np.flatnonzero(ok)
        mu_a, mu_b = mu_by_g[g_a][cols], mu_by_g[g_b][cols]
        va_n = var_by_g[g_a][cols] / na[cols]
        vb_n = var_by_g[g_b][cols] / nb[cols]
        se2 = va_n + vb_n
        delta = mu_b - mu_a
        stat = np.zeros(cols.size, dtype=np.float64)
        pval = np.ones(cols.size, dtype=np.float64)

        pos = se2 > 0.0
        if pos.any():
            t_val = delta[pos] / np.sqrt(se2[pos])
            denom = (va_n[pos] ** 2) / (na[cols[pos]] - 1.0) + (vb_n[pos] ** 2) / (nb[cols[pos]] - 1.0)
            df = np.divide(se2[pos] ** 2, denom, out=np.full_like(t_val, np.nan), where=denom > 0.0)
            stat[pos] = t_val
            pval[pos] = 2.0 * student_t.sf(np.abs(t_val), df)

        const_diff = (~pos) & (delta != 0.0)
        if const_diff.any():
            stat[const_diff] = np.copysign(np.inf, delta[const_diff])
            pval[const_diff] = 0.0

        for i, c in enumerate(cols):
            out.append({
                "event_id": str(event_ids[c]),
                "group_a": g_a,
                "group_b": g_b,
                "statistic": float(stat[i]),
                "p_value": float(pval[i]),
                "effect_size": float(delta[i]),
                "n_a": int(na[c]),
                "n_b": int(nb[c]),
            })


def _dsplice_t(psi, incl, excl, mask_a, mask_b):
    a = psi[mask_a]
    b = psi[mask_b]
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return None
    diff = float(b.mean() - a.mean())
    va = float(a.var(ddof=1))
    vb = float(b.var(ddof=1))
    if va == 0.0 and vb == 0.0:
        stat = 0.0 if diff == 0.0 else float(np.copysign(np.inf, diff))
        pval = 1.0 if diff == 0.0 else 0.0
    else:
        res = ttest_ind(b, a, equal_var=False)
        stat, pval = float(res.statistic), float(res.pvalue)
    return {
        "statistic": stat,
        "p_value": pval,
        "effect_size": diff,
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def _dsplice_wilcoxon(psi, incl, excl, mask_a, mask_b):
    a = psi[mask_a]
    b = psi[mask_b]
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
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
