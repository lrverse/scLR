"""Isoform switch detection between categorical cell states.

Per gene and state pair, the transcript with the largest Δπ between the
two states is tested with Welch's t-test on its per-cell proportion;
``is_switched`` flags a change of dominant transcript. Continuous
trajectories belong to :func:`sclr.tl.traj_switch`.

Note
----
Because the winning isoform is chosen on the same cells as the t-test
without within-gene multiplicity adjustment and cells are treated as
independent observations, ``switch`` is designed for fast exploratory
screening; use :func:`sclr.tl.dtu` (``dirichlet_multinomial`` or
``pseudobulk_glm``) for calibrated gene-level inference.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData
from scipy.stats import t as student_t

from sclr._resolvers import (
    gene_modality,
    require_layer,
    resolve_gene_groups,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair
from sclr._stats._usage import gene_incidence, nan_undetected_composition
from sclr.pp._mudata_utils import safe_copy
from sclr.tl.dtu import _most_shifted

__all__ = ["switch"]

SwitchContrasts = Literal["auto", "pairwise", "one_vs_rest"] | Sequence[tuple]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "dominant_tx_a", "dominant_tx_b", "dominant_tx_id",
    "delta_pi_max", "ref_pi", "alt_pi", "is_switched",
    "statistic", "p_value", "p_adj", "significant",
]
_RESULT_DTYPES: dict[str, str] = {
    "dominant_tx_a": "object",
    "dominant_tx_b": "object",
    "dominant_tx_id": "object",
    "delta_pi_max": "float64",
    "ref_pi": "float64",
    "alt_pi": "float64",
    "is_switched": "bool",
    "statistic": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "significant": "bool",
}


def _empty_switch_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in _RESULT_COLS}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[_RESULT_COLS]


def switch(
    ldata: LongData,
    along: str,
    *,
    contrasts: SwitchContrasts = "auto",
    ref_state: str | None = None,
    alt_state: str | None = None,
    layer: str = "proportion",
    min_delta_pi: float = 0.2,
    fdr_threshold: float = 0.05,
    key_added: str = "switch",
    copy: bool = False,
) -> LongData | None:
    """Detect per-gene isoform switching between cell states.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality carrying a proportion
        layer from :func:`sclr.pp.normalize_proportion`.
    along
        Categorical / string / boolean column of ``ldata.mod['gene'].obs``;
        numeric columns are rejected.
    contrasts
        ``"auto"`` tests ``(ref_state, alt_state)``; ``"pairwise"`` every
        unordered pair; ``"one_vs_rest"`` ``(ref_state, other)`` for every
        other state; or an explicit list of ``(a, b)`` pairs.
    ref_state, alt_state
        Default to the first / last state (Categorical level order, else
        sorted).
    layer
        Transcript proportion layer.
    min_delta_pi
        Skip genes whose largest ``|Δπ|`` is below this.
    fdr_threshold
        ``significant`` is ``p_adj < fdr_threshold``.
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``dominant_tx_a`` / ``dominant_tx_b``, ``dominant_tx_id`` (largest
    |Δπ|), ``delta_pi_max`` (π_b − π_a there), ``ref_pi``, ``alt_pi``,
    ``is_switched``, ``statistic`` (signed matching ``delta_pi_max``),
    ``p_value``, ``p_adj`` (BH within each pair) and ``significant``.
    ``summary['n_genes_skipped']`` counts skipped genes by reason.
    """
    if not np.isfinite(min_delta_pi) or not (0.0 <= min_delta_pi <= 1.0):
        msg = f"min_delta_pi must be in [0, 1]; got {min_delta_pi!r}"
        raise ValueError(msg)
    if not np.isfinite(fdr_threshold) or not (0.0 < fdr_threshold <= 1.0):
        msg = f"fdr_threshold must be in (0, 1]; got {fdr_threshold!r}"
        raise ValueError(msg)

    gene_ad = gene_modality(ldata)
    tx_ad = ldata.require("transcript")
    gene_obs = gene_ad.obs
    if along not in gene_obs.columns:
        raise KeyError(along)
    if not tx_ad.obs_names.equals(gene_obs.index):
        missing = ~tx_ad.obs_names.isin(gene_obs.index)
        if missing.any():
            msg = (
                f"{int(missing.sum())} cell(s) in mod['transcript'] are absent from "
                "mod['gene'].obs."
            )
            raise ValueError(msg)
        col = gene_obs[along].reindex(tx_ad.obs_names)
    else:
        col = gene_obs[along]

    if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
        msg = (
            f"along={along!r} is numeric; use sclr.tl.traj_switch for a "
            "continuous trajectory or bin the column into categories first"
        )
        raise ValueError(msg)

    unique_states, state_codes, ref_resolved, alt_resolved = _resolve_states(
        col, ref_state=ref_state, alt_state=alt_state,
    )
    if contrasts == "auto":
        pair_list = resolve_group_pairs(
            unique_states, contrasts=[(ref_resolved, alt_resolved)],
        )
    elif contrasts == "one_vs_rest":
        pair_list = resolve_group_pairs(unique_states, reference=ref_resolved)
    else:
        pair_list = resolve_group_pairs(unique_states, contrasts=contrasts)

    raw_prop = require_layer(
        tx_ad, layer, modality="transcript", producer="sclr.pp.normalize_proportion",
    )
    if hasattr(raw_prop, "to_memory"):
        raw_prop = raw_prop.to_memory()
    gene_to_idx = resolve_gene_groups(tx_ad)
    tx_names = tx_ad.var_names.to_numpy().astype(str)

    if sp.issparse(raw_prop):
        stats_ctx = _prepare_sparse_stats(raw_prop, gene_to_idx, state_codes, len(unique_states))
    else:
        stats_ctx = _prepare_dense_stats(raw_prop, gene_to_idx, state_codes, len(unique_states))

    state_to_code = {s: i for i, s in enumerate(unique_states)}
    rows: list[dict] = []
    skipped: Counter = Counter()
    for g_a, g_b in pair_list:
        pair_rows, pair_skipped = _switch_pair(
            ctx=stats_ctx, tx_names=tx_names, gene_to_idx=gene_to_idx,
            code_ref=state_to_code[g_a], code_alt=state_to_code[g_b],
            ref_state=g_a, alt_state=g_b, min_delta_pi=min_delta_pi,
        )
        rows.extend(pair_rows)
        skipped.update(pair_skipped)

    if rows:
        df = apply_bh_per_pair(pd.DataFrame(rows), p_col="p_value")
        df["significant"] = df["p_adj"] < fdr_threshold
        df = df.set_index(_INDEX_COLS)[_RESULT_COLS]
    else:
        df = _empty_switch_frame()

    if copy:
        ldata = safe_copy(ldata)
    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "along": along,
            "contrasts": contrasts if isinstance(contrasts, str) else [list(p) for p in pair_list],
            "ref_state": ref_resolved,
            "alt_state": alt_resolved,
            "layer": layer,
            "min_delta_pi": min_delta_pi,
            "fdr_threshold": fdr_threshold,
            "n_pairs": len(pair_list),
        },
        tables={"results": df},
        summary={"n_genes_skipped": {k: v for k, v in skipped.items() if v > 0}},
    )
    return ldata if copy else None


def _resolve_states(
    col: pd.Series, *, ref_state, alt_state,
) -> tuple[list[str], np.ndarray, str, str]:
    """Ordered unique non-NaN state labels, integer cell codes (``-1`` for NaN), and ref / alt."""
    valid = col.notna().to_numpy()
    if isinstance(col.dtype, pd.CategoricalDtype):
        observed = set(col.iloc[np.flatnonzero(valid)].astype(str).tolist())
        unique_states = [str(cat) for cat in col.cat.categories if str(cat) in observed]
    else:
        unique_states = sorted(
            pd.unique(col.iloc[np.flatnonzero(valid)].astype(str)).tolist()
        )
    if len(unique_states) < 2:
        msg = "along has fewer than 2 distinct states"
        raise ValueError(msg)

    if ref_state is None and alt_state is None:
        ref_r, alt_r = unique_states[0], unique_states[-1]
    elif ref_state is not None and alt_state is None:
        ref_r = str(ref_state)
        others = [s for s in unique_states if s != ref_r]
        alt_r = others[-1] if others else unique_states[-1]
    elif ref_state is None and alt_state is not None:
        alt_r = str(alt_state)
        others = [s for s in unique_states if s != alt_r]
        ref_r = others[0] if others else unique_states[0]
    else:
        ref_r, alt_r = str(ref_state), str(alt_state)

    label_to_code = {s: i for i, s in enumerate(unique_states)}
    codes = np.full(len(col), -1, dtype=np.int64)
    if valid.any():
        vpos = np.flatnonzero(valid)
        vals = col.iloc[vpos].astype(str).to_numpy()
        codes[vpos] = np.fromiter(
            (label_to_code[v] for v in vals), dtype=np.int64, count=vpos.size,
        )
    return unique_states, codes, ref_r, alt_r


def _prepare_sparse_stats(
    raw_prop, gene_to_idx: dict[str, np.ndarray], state_codes: np.ndarray, n_states: int,
) -> dict:
    """Precompute per-state finite counts and means in O(nnz) without densifying."""
    P = raw_prop.tocsr().astype(np.float64, copy=True)
    nan_mask = np.isnan(P.data)
    non_nan = P.data[~nan_mask]
    if not np.isfinite(non_nan).all():
        msg = "proportion layer contains infinite values; pass the pp.normalize_proportion layer."
        raise ValueError(msg)
    if non_nan.size and float(non_nan.min()) < 0.0:
        msg = (
            "the matrix is not a per-gene composition — it holds negative values "
            f"(min {float(non_nan.min())!r}); pass the pp.normalize_proportion layer."
        )
        raise ValueError(msg)

    n_obs, n_vars = P.shape
    has_nan = bool(nan_mask.any())
    if has_nan:
        nan_csr = sp.csr_matrix(
            (nan_mask.astype(np.float64), P.indices.copy(), P.indptr.copy()),
            shape=P.shape,
        )
        nan_csr.eliminate_zeros()
        P.data[nan_mask] = 0.0
    else:
        nan_csr = None
    P.eliminate_zeros()

    codes, inc = gene_incidence(gene_to_idx, n_vars)
    valid_cols = np.flatnonzero(codes >= 0)
    det_cg = ((P @ inc) > 0.0).astype(np.float64)

    valid_obs = np.flatnonzero(state_codes >= 0)
    G_ind = sp.csr_matrix(
        (np.ones(valid_obs.size, dtype=np.float64), (state_codes[valid_obs], valid_obs)),
        shape=(n_states, n_obs),
    )
    n_det_gene = (G_ind @ det_cg).toarray()
    n_finite = np.zeros((n_states, n_vars), dtype=np.float64)
    if valid_cols.size:
        n_finite[:, valid_cols] = n_det_gene[:, codes[valid_cols]]
    if nan_csr is not None and nan_csr.nnz:
        coo = nan_csr.tocoo()
        in_gene = codes[coo.col] >= 0
        if in_gene.any():
            r_in = coo.row[in_gene]
            c_in = coo.col[in_gene]
            g_in = codes[c_in]
            is_det = np.asarray(det_cg[r_in, g_in]).ravel() > 0.0
            if is_det.any():
                nan_det = sp.csr_matrix(
                    (np.ones(int(is_det.sum()), dtype=np.float64), (r_in[is_det], c_in[is_det])),
                    shape=P.shape,
                )
                n_finite -= (G_ind @ nan_det).toarray()

    sum_all = (G_ind @ P).toarray()
    mean_all = np.divide(
        sum_all, n_finite, out=np.full_like(sum_all, np.nan), where=n_finite > 0.0,
    )
    return {
        "sparse": True,
        "P_csc": P.tocsc(),
        "state_codes": state_codes,
        "n_finite": n_finite,
        "mean_all": mean_all,
    }


def _prepare_dense_stats(
    raw_prop, gene_to_idx: dict[str, np.ndarray], state_codes: np.ndarray, n_states: int,
) -> dict:
    """Decode undetected blocks and cache per-state finite counts and means once."""
    proportions = nan_undetected_composition(raw_prop, gene_to_idx)
    if np.isinf(proportions).any():
        msg = "proportion layer contains infinite values; pass the pp.normalize_proportion layer."
        raise ValueError(msg)
    finite = np.isfinite(proportions)
    n_vars = proportions.shape[1]
    n_finite = np.zeros((n_states, n_vars), dtype=np.float64)
    mean_all = np.full((n_states, n_vars), np.nan, dtype=np.float64)
    for sc in range(n_states):
        mask = state_codes == sc
        if not mask.any():
            continue
        f_sub = finite[mask]
        cnt = f_sub.sum(axis=0).astype(np.float64)
        n_finite[sc] = cnt
        tot = np.where(f_sub, proportions[mask], 0.0).sum(axis=0)
        mean_all[sc] = np.divide(tot, cnt, out=np.full(n_vars, np.nan), where=cnt > 0.0)
    return {
        "sparse": False,
        "proportions": proportions,
        "finite": finite,
        "state_codes": state_codes,
        "n_finite": n_finite,
        "mean_all": mean_all,
    }


def _welch_from_moments(
    mu_a: np.ndarray, var_a: np.ndarray, n_a: np.ndarray,
    mu_b: np.ndarray, var_b: np.ndarray, n_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Welch's t-test returning ``(statistic, p_value)`` signed as ``mu_b - mu_a``."""
    delta = mu_b - mu_a
    va_n = var_a / n_a
    vb_n = var_b / n_b
    se2 = va_n + vb_n
    stat = np.zeros_like(delta, dtype=np.float64)
    pval = np.ones_like(delta, dtype=np.float64)

    pos = se2 > 0.0
    if pos.any():
        t_val = delta[pos] / np.sqrt(se2[pos])
        denom = (va_n[pos] ** 2) / (n_a[pos] - 1.0) + (vb_n[pos] ** 2) / (n_b[pos] - 1.0)
        df = np.divide(se2[pos] ** 2, denom, out=np.full_like(t_val, np.nan), where=denom > 0.0)
        stat[pos] = t_val
        pval[pos] = 2.0 * student_t.sf(np.abs(t_val), df)

    zero_nonzero_delta = (~pos) & (delta != 0.0)
    if zero_nonzero_delta.any():
        stat[zero_nonzero_delta] = np.copysign(np.inf, delta[zero_nonzero_delta])
        pval[zero_nonzero_delta] = 0.0
    return stat, pval


def _switch_pair(
    *, ctx: dict, tx_names: np.ndarray, gene_to_idx: dict[str, np.ndarray],
    code_ref: int, code_alt: int, ref_state: str, alt_state: str,
    min_delta_pi: float,
) -> tuple[list[dict], Counter]:
    """Welch t-test on the largest-|Δπ| transcript of every multi-isoform gene."""
    skipped: Counter = Counter()
    mean_ref = ctx["mean_all"][code_ref]
    mean_alt = ctx["mean_all"][code_alt]
    n_ref_all = ctx["n_finite"][code_ref]
    n_alt_all = ctx["n_finite"][code_alt]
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
        j_local = int(defined[_most_shifted(delta[defined])])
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
    n_a = n_ref_all[sel]
    n_b = n_alt_all[sel]
    enough = (n_a >= 2.0) & (n_b >= 2.0)
    n_low = int((~enough).sum())
    if n_low:
        skipped["fewer_than_2_cells_with_finite_pi"] += n_low
    if not enough.any():
        return [], skipped

    sel_ok = sel[enough]
    mu_a = mean_ref[sel_ok]
    mu_b = mean_alt[sel_ok]
    n_a_ok = n_a[enough]
    n_b_ok = n_b[enough]

    if ctx["sparse"]:
        P_csc = ctx["P_csc"]
        sc_all = ctx["state_codes"]
        var_a = np.empty(sel_ok.size, dtype=np.float64)
        var_b = np.empty(sel_ok.size, dtype=np.float64)
        for pos_i, col_j in enumerate(sel_ok):
            s_ptr, e_ptr = P_csc.indptr[col_j], P_csc.indptr[col_j + 1]
            rows_j = P_csc.indices[s_ptr:e_ptr]
            vals_j = P_csc.data[s_ptr:e_ptr]
            sc_j = sc_all[rows_j]

            va = vals_j[sc_j == code_ref]
            ma = mu_a[pos_i]
            sse_a = float(np.sum((va - ma) ** 2)) + (n_a_ok[pos_i] - va.size) * (ma * ma)
            var_a[pos_i] = max(0.0, sse_a / (n_a_ok[pos_i] - 1.0))

            vb = vals_j[sc_j == code_alt]
            mb = mu_b[pos_i]
            sse_b = float(np.sum((vb - mb) ** 2)) + (n_b_ok[pos_i] - vb.size) * (mb * mb)
            var_b[pos_i] = max(0.0, sse_b / (n_b_ok[pos_i] - 1.0))
    else:
        props = ctx["proportions"]
        fin = ctx["finite"]
        sc_all = ctx["state_codes"]
        mask_ref = sc_all == code_ref
        mask_alt = sc_all == code_alt
        xa = props[np.ix_(mask_ref, sel_ok)]
        fa = fin[np.ix_(mask_ref, sel_ok)]
        xb = props[np.ix_(mask_alt, sel_ok)]
        fb = fin[np.ix_(mask_alt, sel_ok)]
        sse_a = np.where(fa, (xa - mu_a) ** 2, 0.0).sum(axis=0)
        sse_b = np.where(fb, (xb - mu_b) ** 2, 0.0).sum(axis=0)
        var_a = np.maximum(0.0, sse_a / (n_a_ok - 1.0))
        var_b = np.maximum(0.0, sse_b / (n_b_ok - 1.0))

    stat, pval = _welch_from_moments(mu_a, var_a, n_a_ok, mu_b, var_b, n_b_ok)
    rows = []
    for k, i in enumerate(np.flatnonzero(enough)):
        j = sel[i]
        rows.append({
            "gene_id": genes[i],
            "group_a": ref_state,
            "group_b": alt_state,
            "dominant_tx_a": tx_names[dom_a[i]],
            "dominant_tx_b": tx_names[dom_b[i]],
            "dominant_tx_id": tx_names[j],
            "delta_pi_max": float(delta_all[j]),
            "ref_pi": float(mean_ref[j]),
            "alt_pi": float(mean_alt[j]),
            "is_switched": bool(dom_a[i] != dom_b[i]),
            "statistic": float(stat[k]),
            "p_value": float(pval[k]),
        })
    return rows, skipped
