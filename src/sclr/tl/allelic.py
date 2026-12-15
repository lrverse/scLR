"""Allelic-imbalance HMM segmentation, molecule-block LOH scoring, clone calling, and cis-splicing prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations, pairwise
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData
from scipy.optimize import minimize_scalar
from scipy.special import betaln, expit
from scipy.stats import binomtest

from sclr._resolvers import read_uns_payload, require_layer, resolve_obs_groups, write_uns_payload
from sclr._stats._usage import group_sum_matrix
from sclr.pp._mudata_utils import safe_copy

__all__ = [
    "assign_allelic_clones",
    "predict_cis_splicing",
    "score_allelic_regions",
    "segment_allelic_imbalance",
]

StateLevels = Literal["ternary", "binary"]
_STR = pd.StringDtype()


def _typed_frame(rows: list[dict], dtypes: Mapping[str, object]) -> pd.DataFrame:
    """Build a DataFrame with exact column dtypes even when ``rows`` is empty."""
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=dt) for c, dt in dtypes.items()})
    return pd.DataFrame(rows, columns=list(dtypes)).astype(dtypes)


def _opt_str(val: object) -> str:
    return "" if pd.isna(val) else str(val)


def _chrom_sort_key(chrom: str) -> tuple[int, int, str]:
    core = chrom[3:] if chrom.startswith("chr") else chrom
    if core.isdigit():
        return (0, int(core), chrom)
    special = {"X": 1, "Y": 2, "M": 3, "MT": 3}
    return (1, special[core], chrom) if core in special else (2, 0, chrom)


def _normalize_group_list(groups: str | Sequence[str], valid: set[str], *, param: str) -> list[str]:
    items = [groups] if isinstance(groups, str) else [str(g) for g in groups]
    if not items:
        msg = f"`{param}` must contain at least one group label"
        raise ValueError(msg)
    dedup = list(dict.fromkeys(items))
    unknown = [g for g in dedup if g not in valid]
    if unknown:
        msg = f"`{param}` contains unknown label(s) {unknown!r} (available: {sorted(valid)!r})"
        raise ValueError(msg)
    return dedup


def _resolve_ref_and_target_groups(
    labels: pd.Series,
    reference_group: str | Sequence[str],
    target_groups: Sequence[str] | None,
) -> tuple[list[str], list[str]]:
    ordered = list(dict.fromkeys(labels.dropna().astype(str)))
    valid = set(ordered)
    ref_groups = _normalize_group_list(reference_group, valid, param="reference_group")
    if target_groups is not None:
        return ref_groups, _normalize_group_list(target_groups, valid, param="target_groups")
    ref_set = set(ref_groups)
    t_groups = [g for g in ordered if g not in ref_set]
    if not t_groups:
        msg = "no non-reference groups available for `target_groups`"
        raise ValueError(msg)
    return ref_groups, t_groups


def _resolve_container_groups(ldata: LongData, groupby: str) -> pd.Series:
    """Resolve a container-level ``obs`` column directly without requiring ``mod['gene']``."""
    if groupby in ldata.obs.columns:
        return ldata.obs[groupby]
    if "gene" in ldata.mod and groupby in ldata.mod["gene"].obs.columns:
        return ldata.mod["gene"].obs[groupby].reindex(ldata.obs_names)
    msg = f"groupby={groupby!r} not found in ldata.obs" + (" or mod['gene'].obs" if "gene" in ldata.mod else "")
    raise ValueError(msg)


def _clean_count_csr(mat, *, modality: str, layer: str) -> sp.csr_matrix:
    """Return a canonical, finite, non-negative CSR matrix without explicit zeros."""
    if hasattr(mat, "to_memory"):
        mat = mat.to_memory()
    csr = mat.tocsr(copy=False) if sp.issparse(mat) else sp.csr_matrix(np.asarray(mat))
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    if csr.nnz > 0:
        if not np.isfinite(csr.data).all() or (csr.data < 0).any():
            msg = f"mod[{modality!r}].layers[{layer!r}] must contain finite non-negative counts."
            raise ValueError(msg)
        if (csr.data == 0).any():
            csr = csr.copy()
            csr.eliminate_zeros()
    return csr


def _require_allele_modality(ldata: LongData, modality: str):
    ad = ldata.require(modality)
    ref = require_layer(ad, "ref", modality=modality, producer="sclr.bam.recover_alleles_from_bam")
    alt = require_layer(ad, "alt", modality=modality, producer="sclr.bam.recover_alleles_from_bam")
    missing_var = [c for c in ("chrom", "pos") if c not in ad.var.columns]
    if missing_var:
        msg = (
            f"mod[{modality!r}].var is missing required column(s) {missing_var!r}; "
            "run sclr.bam.recover_alleles_from_bam first."
        )
        raise ValueError(msg)
    if ad.var["chrom"].isna().any() or ad.var["pos"].isna().any():
        msg = f"mod[{modality!r}].var['chrom'] and ['pos'] must not contain missing values."
        raise ValueError(msg)
    return ad, _clean_count_csr(ref, modality=modality, layer="ref"), _clean_count_csr(alt, modality=modality, layer="alt")


def _group_allele_sums(
    labels: pd.Series,
    group_names: list[str],
    ref_csr: sp.csr_matrix,
    alt_csr: sp.csr_matrix,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum sparse ref/alt counts per group -> dense ``(n_groups, n_vars)`` int64 arrays."""
    safe_labels = np.where(labels.isna(), None, labels.astype(str))
    r_sum = np.rint(group_sum_matrix(ref_csr, safe_labels, group_names)).astype(np.int64)
    a_sum = np.rint(group_sum_matrix(alt_csr, safe_labels, group_names)).astype(np.int64)
    return r_sum, a_sum


def _het_variant_mask(
    ref_r: np.ndarray, ref_a: np.ndarray, min_ref_molecules: int, ref_baf_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    ref_n = ref_r + ref_a
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_baf = np.where(ref_n > 0, ref_a / ref_n, np.nan)
    return (ref_n >= min_ref_molecules) & (ref_baf >= ref_baf_range[0]) & (ref_baf <= ref_baf_range[1]), ref_n


def _bb_log_kernel(k: np.ndarray, n: np.ndarray, f: float, rho: float) -> np.ndarray:
    """Beta-Binomial log-PMF up to the state-independent ``log_binom_coeff(k, n)``."""
    a = f * (1.0 - rho) / rho
    b = (1.0 - f) * (1.0 - rho) / rho
    return betaln(k + a, n - k + b) - betaln(a, b)


def _fit_reference_rho(alt_ref: np.ndarray, n_ref: np.ndarray) -> float:
    if len(n_ref) == 0:
        return 0.01
    k = alt_ref.astype(np.float64)
    n = n_ref.astype(np.float64)
    res = minimize_scalar(lambda rho: -float(_bb_log_kernel(k, n, 0.5, rho).sum()), bounds=(1e-4, 0.5), method="bounded")
    return float(np.clip(res.x, 1e-4, 0.5)) if res.success and np.isfinite(res.x) else 0.01


def _sym_bb_emission(alt: np.ndarray, n: np.ndarray, states: np.ndarray, rho: float) -> np.ndarray:
    k = alt.astype(np.float64)
    nn = n.astype(np.float64)
    emit = np.empty((len(k), len(states)), dtype=np.float64)
    log2 = np.log(2.0)
    for j, f in enumerate(states):
        if np.isclose(f, 0.5):
            emit[:, j] = _bb_log_kernel(k, nn, 0.5, rho)
        else:
            emit[:, j] = np.logaddexp(_bb_log_kernel(k, nn, f, rho), _bb_log_kernel(k, nn, 1.0 - f, rho)) - log2
    return emit


def _viterbi(emit: np.ndarray, p_switch: float) -> np.ndarray:
    n_obs, n_states = emit.shape
    if n_states == 1:
        return np.zeros(n_obs, dtype=np.int64)
    log_trans = np.full((n_states, n_states), np.log(p_switch / (n_states - 1)), dtype=np.float64)
    np.fill_diagonal(log_trans, np.log(1.0 - p_switch))
    v = -np.log(n_states) + emit[0]
    back = np.zeros((n_obs, n_states), dtype=np.int64)
    for i in range(1, n_obs):
        cand = v[:, None] + log_trans
        back[i] = cand.argmax(axis=0)
        v = cand.max(axis=0) + emit[i]
    path = np.empty(n_obs, dtype=np.int64)
    path[-1] = int(v.argmax())
    for i in range(n_obs - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def _binom_ll(k: np.ndarray, n: np.ndarray, p: float | np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return k * np.log(p_c) + (n - k) * np.log(1.0 - p_c)


def _em_binomial_mixture(k: np.ndarray, n: np.ndarray, q0: float, *, max_iter: int = 300) -> tuple[float, float, float]:
    """2-component Binomial EM: ``pi * Bin(p1) + (1 - pi) * Bin(q0)`` with ``q0`` fixed."""
    if len(n) == 0:
        return 0.05, 0.0, 0.0
    p1 = min(0.05, max(q0 - 0.05, 0.003))
    pi = 0.5
    upper_p1 = min(0.45, max(q0 - 1e-4, 0.004))
    l0 = _binom_ll(k, n, q0)
    for _ in range(max_iter):
        l1 = _binom_ll(k, n, p1)
        w = expit(l1 - l0 + np.log(pi / (1.0 - pi)))
        pi_new = float(np.clip(w.mean(), 1e-4, 1.0 - 1e-4))
        p1_new = float(np.clip((w * k).sum() / max(float((w * n).sum()), 1e-9), 0.003, upper_p1))
        if abs(pi_new - pi) < 1e-7 and abs(p1_new - p1) < 1e-7:
            pi, p1 = pi_new, p1_new
            break
        pi, p1 = pi_new, p1_new
    l1 = _binom_ll(k, n, p1)
    ll_gain = float(np.logaddexp(np.log(pi) + l1, np.log(1.0 - pi) + l0).sum() - l0.sum())
    return p1, pi, ll_gain


def _em_prevalence_from_llr(llr: np.ndarray, *, max_iter: int = 300) -> float:
    if len(llr) == 0:
        return float("nan")
    pi = 0.5
    for _ in range(max_iter):
        pi_new = float(np.clip(expit(llr + np.log(pi / (1.0 - pi))).mean(), 1e-4, 1.0 - 1e-4))
        if abs(pi_new - pi) < 1e-7:
            return pi_new
        pi = pi_new
    return pi


def _cell_ratio_share(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Pooled share ``K / N`` and cell-robust ratio SE (floored at binomial SE)."""
    total_n = float(n.sum())
    if total_n <= 0.0:
        return float("nan"), float("nan")
    total_k = float(k.sum())
    p = total_k / total_n
    m = int((n > 0).sum())
    v_ratio = float(((k - p * n) ** 2).sum()) / (total_n * total_n) * (m / max(m - 1, 1))
    p_sm = (total_k + 0.5) / (total_n + 1.0)
    return p, float(np.sqrt(max(v_ratio, p_sm * (1.0 - p_sm) / total_n)))


def segment_allelic_imbalance(  # noqa: PLR0913
    ldata: LongData,
    *,
    groupby: str,
    reference_group: str | Sequence[str],
    target_groups: Sequence[str] | None = None,
    modality: str = "allele",
    states: Sequence[float] = (0.5, 0.6, 0.67, 0.75, 0.85, 0.97),
    ref_baf_range: tuple[float, float] = (0.25, 0.75),
    min_ref_molecules: int = 10,
    p_switch: float = 1e-3,
    min_snp_molecules: int = 4,
    min_region_snps: int = 8,
    bridge_gap: int = 2,
    loh_state: float = 0.85,
    imbalance_state: float = 0.6,
    state_levels: StateLevels = "ternary",
    key_added: str = "allelic_imbalance",
    copy: bool = False,
) -> LongData | None:
    """Segment chromosome-wide allelic imbalance via a symmetric Beta-Binomial HMM.

    Fits Beta-Binomial over-dispersion on diploid ``reference_group`` cells,
    runs per-chromosome Viterbi segmentation for each group in
    ``target_groups``, consolidates non-overlapping imbalanced regions under a
    uniform ``K``-group schema, and computes pairwise haplotype concordance.
    """
    if state_levels not in ("ternary", "binary"):
        msg = f"state_levels={state_levels!r}; expected 'ternary' or 'binary'"
        raise ValueError(msg)
    state_arr = np.asarray(list(states), dtype=np.float64)
    if (
        state_arr.size < 2
        or not np.all(np.isfinite(state_arr))
        or np.any(state_arr < 0.5)
        or np.any(state_arr >= 1.0)
        or np.unique(state_arr).size != state_arr.size
    ):
        msg = "`states` must have >= 2 distinct finite values in [0.5, 1.0)"
        raise ValueError(msg)
    if not (np.isfinite(p_switch) and 0.0 < p_switch < 0.5):
        msg = f"p_switch must be in (0, 0.5), got {p_switch}"
        raise ValueError(msg)
    if min_ref_molecules < 1 or min_snp_molecules < 1 or min_region_snps < 1 or bridge_gap < 0:
        msg = "min_ref_molecules, min_snp_molecules, min_region_snps must be >= 1 and bridge_gap >= 0."
        raise ValueError(msg)

    src_ad, ref_csr, alt_csr = _require_allele_modality(ldata, modality)
    labels = resolve_obs_groups(ldata, groupby, modality=modality)
    ref_groups, t_groups = _resolve_ref_and_target_groups(labels, reference_group, target_groups)
    ref_set = set(ref_groups)

    chrom_vals = src_ad.var["chrom"].astype(str).to_numpy()
    pos_vals = src_ad.var["pos"].to_numpy(dtype=np.int64)
    chrom_order = {c: i for i, c in enumerate(sorted(dict.fromkeys(chrom_vals), key=_chrom_sort_key))}
    chrom_code = np.fromiter((chrom_order[c] for c in chrom_vals), dtype=np.int64, count=len(chrom_vals))
    sort_idx = np.lexsort((pos_vals, chrom_code))

    all_groups = ref_groups + [g for g in t_groups if g not in ref_set]
    r_sum_all, a_sum_all = _group_allele_sums(labels, all_groups, ref_csr, alt_csr)
    g_pos = {g: i for i, g in enumerate(all_groups)}

    ref_idx = [g_pos[g] for g in ref_groups]
    ref_r = r_sum_all[ref_idx].sum(axis=0)[sort_idx]
    ref_a = a_sum_all[ref_idx].sum(axis=0)[sort_idx]
    het_mask, ref_n = _het_variant_mask(ref_r, ref_a, min_ref_molecules, ref_baf_range)
    rho = _fit_reference_rho(ref_a[het_mask], ref_n[het_mask])

    arm_sorted = (
        np.where(src_ad.var["arm"].isna(), "", src_ad.var["arm"].astype(str).str.strip())[sort_idx]
        if "arm" in src_ad.var.columns
        else None
    )

    het_pos = np.flatnonzero(het_mask)
    n_het = len(het_pos)
    het_chrom = chrom_vals[sort_idx][het_pos]
    het_pos_bp = pos_vals[sort_idx][het_pos]

    chrom_slices: list[tuple[str, int, int]] = []
    if n_het:
        ch_brks = np.flatnonzero(het_chrom[1:] != het_chrom[:-1]) + 1
        chrom_slices = [
            (str(het_chrom[c0]), int(c0), int(c1))
            for c0, c1 in zip(np.r_[0, ch_brks], np.r_[ch_brks, n_het], strict=True)
        ]

    # Per-group HMM segmentation on het SNPs.
    seg_rows: list[dict] = []
    state_mat = np.full((len(t_groups), n_het), -1, dtype=np.int64)
    covered_mat = np.zeros((len(t_groups), n_het), dtype=bool)
    t_ref_het = np.empty((len(t_groups), n_het), dtype=np.int64)
    t_alt_het = np.empty((len(t_groups), n_het), dtype=np.int64)

    for gi, g in enumerate(t_groups):
        rg = r_sum_all[g_pos[g]][sort_idx][het_pos]
        ag = a_sum_all[g_pos[g]][sort_idx][het_pos]
        t_ref_het[gi], t_alt_het[gi] = rg, ag
        ng = rg + ag

        for ch, c_lo, c_hi in chrom_slices:
            idx = c_lo + np.flatnonzero(ng[c_lo:c_hi] >= min_snp_molecules)
            if len(idx) < 3:
                continue
            covered_mat[gi, idx] = True
            path = _viterbi(_sym_bb_emission(ag[idx], ng[idx], state_arr, rho), p_switch)
            brks = np.flatnonzero(np.diff(path)) + 1
            seg_bounds: list[tuple[int, int, int]] = []
            for a0, a1 in zip(np.r_[0, brks], np.r_[brks, len(path)], strict=True):
                sub = idx[a0:a1]
                st = int(path[a0])
                seg_bounds.append((int(sub[0]), int(sub[-1]), st))
                seg_rows.append(
                    {
                        "group": g, "chrom": ch, "start": int(het_pos_bp[sub[0]]),
                        "end": int(het_pos_bp[sub[-1]]), "n_snps": len(sub),
                        "state_f": float(state_arr[st]),
                        "median_abs_dev": float(np.median(np.abs(ag[sub] / ng[sub] - 0.5))),
                        "molecules": int(ng[sub].sum()),
                    }
                )

            # Piecewise-constant HMM missing-emission interpolation across all het SNPs on ch.
            state_mat[gi, c_lo : seg_bounds[0][0] + 1] = seg_bounds[0][2]
            for s0, s1, st in seg_bounds:
                state_mat[gi, s0 : s1 + 1] = st
            state_mat[gi, seg_bounds[-1][1] : c_hi] = seg_bounds[-1][2]
            for (_p0, prev_end, prev_st), (next_start, _n1, next_st) in pairwise(seg_bounds):
                if next_start > prev_end + 1:
                    gap = np.arange(prev_end + 1, next_start)
                    mid_bp = (int(het_pos_bp[prev_end]) + int(het_pos_bp[next_start])) // 2
                    left = het_pos_bp[gap] <= mid_bp
                    state_mat[gi, gap[left]] = prev_st
                    state_mat[gi, gap[~left]] = next_st

    segments_df = _typed_frame(
        seg_rows,
        {
            "group": _STR, "chrom": _STR, "start": np.int64, "end": np.int64,
            "n_snps": np.int64, "state_f": np.float64, "median_abs_dev": np.float64, "molecules": np.int64,
        },
    )

    # Consolidate K-agnostic regions across target_groups.
    inf_any = np.any(state_mat >= 0, axis=0) if n_het else np.zeros(0, dtype=bool)
    f_mat = np.where(state_mat >= 0, state_arr[np.maximum(state_mat, 0)], np.nan)

    def _call_label(f_val: float) -> str:
        if np.isnan(f_val):
            return "unmeasured"
        if state_levels == "ternary" and f_val >= loh_state:
            return "loh"
        return "imbalanced" if f_val >= imbalance_state else "balanced"

    joint_labels = np.full(n_het, "-", dtype=object)
    for s in np.flatnonzero(inf_any):
        calls = [_call_label(float(f_mat[gi, s])) for gi in range(len(t_groups))]
        if any(c in ("loh", "imbalanced") for c in calls):
            joint_labels[s] = "|".join(calls)

    region_rows: list[dict] = []
    het_region_id = np.full(n_het, "", dtype=object)
    used_ids: set[str] = set()

    for ch, c_lo, c_hi in chrom_slices:
        idx = c_lo + np.flatnonzero(inf_any[c_lo:c_hi])
        if idx.size == 0:
            continue
        lab = joint_labels[idx].copy()
        for _ in range(2):
            brks = np.flatnonzero(lab[1:] != lab[:-1]) + 1
            runs = list(zip(np.r_[0, brks], np.r_[brks, len(lab)], strict=True))
            for r_i in range(1, len(runs) - 1):
                (a0, _), (c0, c1), (d0, _) = runs[r_i - 1], runs[r_i], runs[r_i + 1]
                if (c1 - c0) <= bridge_gap and lab[a0] == lab[d0] and lab[a0] != "-":
                    lab[c0:c1] = lab[a0]
        brks = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        for a0, a1 in zip(np.r_[0, brks], np.r_[brks, len(lab)], strict=True):
            if lab[a0] == "-" or (a1 - a0) < min_region_snps:
                continue
            sub = idx[a0:a1]
            p0, p1 = int(het_pos_bp[sub[0]]), int(het_pos_bp[sub[-1]])
            rid = base_id = f"{ch}:{p0}-{p1}"
            suffix = 2
            while rid in used_ids:
                rid = f"{base_id}_{suffix}"
                suffix += 1
            used_ids.add(rid)
            het_region_id[sub] = rid

            calls_t = tuple(str(lab[a0]).split("|"))
            imb_groups = [g for g, c in zip(t_groups, calls_t, strict=True) if c in ("loh", "imbalanced")]
            loh_groups = [g for g, c in zip(t_groups, calls_t, strict=True) if c == "loh"]

            rec: dict[str, object] = {
                "region_id": rid, "chrom": ch, "start": p0, "end": p1, "n_snps": len(sub),
                "imbalanced_groups": ";".join(imb_groups), "loh_groups": ";".join(loh_groups),
                "n_imbalanced_groups": len(imb_groups),
                "pattern": ";".join(
                    f"{g}:{c}" for g, c in zip(t_groups, calls_t, strict=True) if c in ("loh", "imbalanced")
                ),
            }
            phase_scores: dict[str, tuple[float, int]] = {}
            for gi, (g, c) in enumerate(zip(t_groups, calls_t, strict=True)):
                ng = t_ref_het[gi, sub] + t_alt_het[gi, sub]
                cov = ng >= min_snp_molecules
                if not np.any(cov):
                    cov = ng > 0
                med_dev = float(np.median(np.abs(t_alt_het[gi, sub[cov]] / ng[cov] - 0.5))) if np.any(cov) else float("nan")
                valid_f = f_mat[gi, sub][~np.isnan(f_mat[gi, sub])]
                rec[f"state_{g}"] = c
                rec[f"state_f_{g}"] = float(np.median(valid_f)) if len(valid_f) else float("nan")
                rec[f"median_dev_{g}"] = med_dev
                phase_scores[g] = (-1.0 if np.isnan(med_dev) else med_dev, int(ng.sum()))
            rec["phase_group"] = max(imb_groups, key=phase_scores.__getitem__)
            region_rows.append(rec)

    reg_dtypes: dict[str, object] = {
        "region_id": _STR, "chrom": _STR, "start": np.int64, "end": np.int64, "n_snps": np.int64,
        "phase_group": _STR, "imbalanced_groups": _STR, "loh_groups": _STR,
        "n_imbalanced_groups": np.int64, "pattern": _STR,
    }
    for g in t_groups:
        reg_dtypes.update({f"state_{g}": _STR, f"state_f_{g}": np.float64, f"median_dev_{g}": np.float64})
    regions_df = _typed_frame(region_rows, reg_dtypes)

    # Pairwise haplotype concordance across imbalanced regions/arms.
    conc_rows: list[dict] = []
    if len(t_groups) >= 2 and n_het:
        units = (
            arm_sorted[het_pos]
            if arm_sorted is not None
            else (np.where(het_region_id != "", het_region_id, het_chrom) if np.any(het_region_id != "") else het_chrom)
        )
        u_codes, u_names = pd.factorize(units, sort=False)
        unit_slices = [(str(u), np.flatnonzero(u_codes == c)) for c, u in enumerate(u_names) if u]
        imb_mask = covered_mat & (f_mat >= imbalance_state)
        unamb_mask = t_alt_het != t_ref_het
        alt_lt_ref = t_alt_het < t_ref_het
        for gi, gj in combinations(range(len(t_groups)), 2):
            valid = imb_mask[gi] & imb_mask[gj] & unamb_mask[gi] & unamb_mask[gj]
            if not np.any(valid):
                continue
            for u, u_idx in unit_slices:
                sub = u_idx[valid[u_idx]]
                n_tot = len(sub)
                if n_tot < min_region_snps:
                    continue
                n_same = int((alt_lt_ref[gi, sub] == alt_lt_ref[gj, sub]).sum())
                conc_rows.append(
                    {
                        "group_a": t_groups[gi], "group_b": t_groups[gj], "unit": u,
                        "n_snps": n_tot, "n_concordant": n_same, "concordance": n_same / n_tot,
                        "p_value": float(binomtest(n_same, n_tot, 0.5).pvalue),
                    }
                )
    conc_df = _typed_frame(
        conc_rows,
        {
            "group_a": _STR, "group_b": _STR, "unit": _STR,
            "n_snps": np.int64, "n_concordant": np.int64, "concordance": np.float64, "p_value": np.float64,
        },
    )

    target_ld = safe_copy(ldata) if copy else ldata
    write_uns_payload(
        target_ld.require(modality),
        key_added,
        params={
            "groupby": groupby, "reference_group": list(ref_groups), "target_groups": list(t_groups),
            "states": [float(x) for x in state_arr],
            "ref_baf_range": [float(ref_baf_range[0]), float(ref_baf_range[1])],
            "min_ref_molecules": int(min_ref_molecules), "p_switch": float(p_switch),
            "min_snp_molecules": int(min_snp_molecules), "min_region_snps": int(min_region_snps),
            "bridge_gap": int(bridge_gap), "loh_state": float(loh_state),
            "imbalance_state": float(imbalance_state), "state_levels": state_levels,
        },
        tables={"segments": segments_df, "regions": regions_df, "haplotype_concordance": conc_df},
        summary={
            "n_het_variants": int(n_het), "rho": float(rho), "n_segments": len(segments_df),
            "n_regions": len(regions_df), "n_concordance_tests": len(conc_df),
        },
    )
    return target_ld if copy else None


def _resolve_block_ids(var_df: pd.DataFrame, snp_idx: np.ndarray, *, use_molecule_blocks: bool) -> np.ndarray:
    """Assign each SNP a non-negative block ID; missing/blank entries get unique singleton IDs."""
    n_s = len(snp_idx)
    col = next((c for c in ("molecule_block", "gene_id") if c in var_df.columns), None) if use_molecule_blocks else None
    if col is None:
        return np.arange(n_s, dtype=np.int64)
    raw = var_df[col].iloc[snp_idx]
    if pd.api.types.is_numeric_dtype(raw.dtype):
        missing = raw.isna().to_numpy()
        vals = raw
    else:
        vals = raw.astype("string").str.strip()
        missing = (vals.isna() | (vals == "")).to_numpy()
    out = np.empty(n_s, dtype=np.int64)
    valid = np.flatnonzero(~missing)
    codes, uniques = pd.factorize(vals.iloc[valid], sort=False) if valid.size else (np.empty(0, np.int64), ())
    out[valid] = codes
    miss = np.flatnonzero(missing)
    out[miss] = np.arange(len(uniques), len(uniques) + miss.size, dtype=np.int64)
    return out


def _score_one_region_counts(
    ref_sub: sp.csc_matrix,
    alt_sub: sp.csc_matrix,
    in_phase: np.ndarray,
    block_ids: np.ndarray,
    *,
    leave_one_cell_out: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_eff, n_eff)`` per cell with vectorized sparse LOCO and molecule-block collapse."""
    n_cells = ref_sub.shape[0]
    phase_w = in_phase.astype(np.int64)
    r_g = np.asarray(phase_w @ ref_sub, dtype=np.int64).ravel()
    a_g = np.asarray(phase_w @ alt_sub, dtype=np.int64).ravel()

    tot_sub = ref_sub + alt_sub
    tot_sub.eliminate_zeros()
    tot_coo = tot_sub.tocoo()
    if tot_coo.nnz == 0:
        return np.zeros(n_cells, dtype=np.float64), np.zeros(n_cells, dtype=np.int32)

    rows = tot_coo.row.astype(np.int64)
    cols = tot_coo.col.astype(np.int64)
    r_cs = np.asarray(ref_sub[rows, cols]).ravel().astype(np.int64)
    a_cs = np.asarray(alt_sub[rows, cols]).ravel().astype(np.int64)
    t_cs = r_cs + a_cs

    r_eff = r_g[cols].copy()
    a_eff = a_g[cols].copy()
    if leave_one_cell_out:
        own = in_phase[rows]
        r_eff[own] -= r_cs[own]
        a_eff[own] -= a_cs[own]

    phased = (a_eff != r_eff) & (t_cs > 0)
    if not np.any(phased):
        return np.zeros(n_cells, dtype=np.float64), np.zeros(n_cells, dtype=np.int32)

    rows, cols = rows[phased], cols[phased]
    t_cs = t_cs[phased]
    lost_cs = np.where(a_eff[phased] < r_eff[phased], a_cs[phased], r_cs[phased])

    n_blocks = int(block_ids.max()) + 1
    if n_blocks == ref_sub.shape[1]:
        return (
            np.bincount(rows, weights=lost_cs, minlength=n_cells).astype(np.float64),
            np.bincount(rows, weights=t_cs, minlength=n_cells).astype(np.int32),
        )

    keys = rows * n_blocks + block_ids[cols]
    order = np.argsort(keys, kind="mergesort")
    keys_s, rows_s, t_s, lost_s = keys[order], rows[order], t_cs[order], lost_cs[order]
    starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
    blk_cells = rows_s[starts]
    n_blk = np.maximum.reduceat(t_s, starts)
    k_blk = n_blk * (np.add.reduceat(lost_s, starts) / np.add.reduceat(t_s, starts))
    return (
        np.bincount(blk_cells, weights=k_blk, minlength=n_cells).astype(np.float64),
        np.bincount(blk_cells, weights=n_blk, minlength=n_cells).astype(np.int32),
    )


def score_allelic_regions(  # noqa: PLR0913
    ldata: LongData,
    *,
    reference_group: str | Sequence[str],
    groupby: str | None = None,
    fit_groups: Sequence[str] | None = None,
    regions: pd.DataFrame | None = None,
    modality: str = "allele",
    imbalance_key: str = "allelic_imbalance",
    leave_one_cell_out: bool = True,
    use_molecule_blocks: bool = True,
    key_added: str = "allelic_regions",
    copy: bool = False,
) -> LongData | None:
    """Score per-cell LOH / allelic-imbalance log-likelihood ratios across segmented regions."""
    src_ad, ref_csr, alt_csr = _require_allele_modality(ldata, modality)

    imb_params: dict = {}
    if regions is None:
        payload, reg_df = read_uns_payload(
            ldata, imbalance_key, modality=modality, table="regions",
            require=True, producer="sclr.tl.segment_allelic_imbalance",
        )
        imb_params = payload.get("params", {})
    else:
        missing = [c for c in ("region_id", "chrom", "start", "end", "phase_group") if c not in regions.columns]
        if missing:
            msg = f"`regions` is missing required column(s) {missing!r}"
            raise ValueError(msg)
        if regions["region_id"].isna().any() or regions["region_id"].astype(str).duplicated().any():
            msg = "`regions['region_id']` must contain unique, non-null region IDs."
            raise ValueError(msg)
        reg_df = regions.copy()

    if groupby is None:
        groupby = imb_params.get("groupby")
        if groupby is None:
            msg = "`groupby` is required when `regions` is supplied explicitly without an allelic_imbalance payload"
            raise ValueError(msg)

    labels = resolve_obs_groups(ldata, groupby, modality=modality)
    notna = labels.notna().to_numpy()
    valid_labels = set(labels.dropna().astype(str))
    ref_groups = _normalize_group_list(reference_group, valid_labels, param="reference_group")
    lbl_arr = np.where(notna, labels.astype(str), "")
    ref_mask = notna & np.isin(lbl_arr, ref_groups)

    if fit_groups is None:
        ref_set = set(ref_groups)
        fit_group_list = [g for g in sorted(valid_labels) if g not in ref_set]
        if not fit_group_list:
            msg = "no non-reference groups available for `fit_groups`"
            raise ValueError(msg)
        fit_mask = notna & ~ref_mask
    else:
        fit_group_list = _normalize_group_list(fit_groups, valid_labels, param="fit_groups")
        fit_mask = notna & np.isin(lbl_arr, fit_group_list)

    for row in reg_df.itertuples(index=False):
        if str(row.phase_group) not in valid_labels:
            msg = f"region {str(row.region_id)!r} references phase_group={str(row.phase_group)!r} not found in obs[{groupby!r}]"
            raise ValueError(msg)

    ref_w = ref_mask.astype(np.int64)
    het_mask, _ = _het_variant_mask(
        np.asarray(ref_w @ ref_csr, dtype=np.int64).ravel(),
        np.asarray(ref_w @ alt_csr, dtype=np.int64).ravel(),
        int(imb_params.get("min_ref_molecules", 1)),
        tuple(imb_params.get("ref_baf_range", (0.0, 1.0))),
    )

    ref_csc, alt_csc = ref_csr.tocsc(), alt_csr.tocsc()
    chrom_arr = src_ad.var["chrom"].astype(str).to_numpy()
    pos_arr = src_ad.var["pos"].to_numpy(dtype=np.int64)
    n_cells = src_ad.n_obs

    region_ids = [str(r) for r in reg_df["region_id"]]
    llr_mat = np.zeros((n_cells, len(region_ids)), dtype=np.float32)
    post_mat = np.full((n_cells, len(region_ids)), 0.5, dtype=np.float32)
    n_mat = np.zeros((n_cells, len(region_ids)), dtype=np.int32)
    em_rows: list[dict] = []

    for ri, row in enumerate(reg_df.itertuples(index=False)):
        rid, chrom, start, end, phase_grp = str(row.region_id), str(row.chrom), int(row.start), int(row.end), str(row.phase_group)
        snp_idx = np.flatnonzero(het_mask & (chrom_arr == chrom) & (pos_arr >= start) & (pos_arr <= end))
        if len(snp_idx) == 0:
            n_blocks, q0, p1, pi, prev_phase, ll_gain = 0, np.nan, np.nan, np.nan, np.nan, 0.0
        else:
            block_ids = _resolve_block_ids(src_ad.var, snp_idx, use_molecule_blocks=use_molecule_blocks)
            in_phase = notna & (lbl_arr == phase_grp)
            k_cell, n_cell = _score_one_region_counts(
                ref_csc[:, snp_idx], alt_csc[:, snp_idx], in_phase, block_ids,
                leave_one_cell_out=leave_one_cell_out,
            )
            ref_tot = float(n_cell[ref_mask].sum())
            q0 = float(np.clip(k_cell[ref_mask].sum() / ref_tot if ref_tot > 0 else 0.5, 0.05, 0.95))
            fit_cov = fit_mask & (n_cell > 0)
            p1, pi, ll_gain = _em_binomial_mixture(k_cell[fit_cov], n_cell[fit_cov].astype(np.float64), q0)

            cov = n_cell > 0
            llr = np.zeros(n_cells, dtype=np.float64)
            llr[cov] = _binom_ll(k_cell[cov], n_cell[cov], p1) - _binom_ll(k_cell[cov], n_cell[cov], q0)
            prev_phase = _em_prevalence_from_llr(llr[in_phase & cov])
            n_blocks = int(block_ids.max()) + 1

            llr_mat[:, ri] = llr.astype(np.float32)
            post_mat[:, ri] = expit(llr).astype(np.float32)
            n_mat[:, ri] = n_cell

        em_rows.append(
            {
                "region_id": rid, "chrom": chrom, "start": start, "end": end, "phase_group": phase_grp,
                "n_snps": len(snp_idx), "n_blocks": n_blocks, "q0": q0, "p1": p1,
                "prevalence": pi, "prevalence_phase_group": prev_phase, "ll_gain": ll_gain,
            }
        )

    em_df = _typed_frame(
        em_rows,
        {
            "region_id": _STR, "chrom": _STR, "start": np.int64, "end": np.int64, "phase_group": _STR,
            "n_snps": np.int64, "n_blocks": np.int64, "q0": np.float64, "p1": np.float64,
            "prevalence": np.float64, "prevalence_phase_group": np.float64, "ll_gain": np.float64,
        },
    )

    target_ld = safe_copy(ldata) if copy else ldata
    ad = target_ld.require(modality)
    cols = pd.Index(region_ids, name=None)
    ad.obsm["region_llr"] = pd.DataFrame(llr_mat, index=ad.obs_names, columns=cols)
    ad.obsm["region_posterior"] = pd.DataFrame(post_mat, index=ad.obs_names, columns=cols)
    ad.obsm["region_n"] = pd.DataFrame(n_mat, index=ad.obs_names, columns=cols)
    write_uns_payload(
        ad,
        key_added,
        params={
            "groupby": groupby, "reference_group": list(ref_groups), "fit_groups": list(fit_group_list),
            "imbalance_key": None if regions is not None else imbalance_key,
            "leave_one_cell_out": bool(leave_one_cell_out), "use_molecule_blocks": bool(use_molecule_blocks),
        },
        tables={"region_em": em_df},
        summary={"n_regions": len(em_df), "n_cells": int(n_cells)},
    )
    return target_ld if copy else None


def assign_allelic_clones(
    ldata: LongData,
    region_sets: Mapping[str, Sequence[str]],
    *,
    profiles: Mapping[str, Mapping[str, bool]] | None = None,
    modality: str = "allele",
    regions_key: str = "allelic_regions",
    prior: float = 0.5,
    posterior_threshold: float = 0.9,
    min_molecules: int = 3,
    key_added: str = "allelic_clones",
    copy: bool = False,
) -> LongData | None:
    """Aggregate per-region LLRs into multi-event posteriors and optional clone labels."""
    if not region_sets:
        msg = "`region_sets` must be a non-empty mapping"
        raise ValueError(msg)
    if not (0.0 < prior < 1.0):
        msg = f"prior must be in (0, 1), got {prior}"
        raise ValueError(msg)
    if not (0.5 < posterior_threshold < 1.0):
        msg = f"posterior_threshold must be in (0.5, 1), got {posterior_threshold}"
        raise ValueError(msg)

    src_ad = ldata.require(modality)
    for key in ("region_llr", "region_n"):
        if key not in src_ad.obsm or not isinstance(src_ad.obsm[key], pd.DataFrame):
            msg = f"mod[{modality!r}].obsm[{key!r}] DataFrame not found; run sclr.tl.score_allelic_regions first."
            raise ValueError(msg)

    llr_df: pd.DataFrame = src_ad.obsm["region_llr"]
    n_df: pd.DataFrame = src_ad.obsm["region_n"]
    avail = set(llr_df.columns) & set(n_df.columns)

    clean_sets: dict[str, list[str]] = {}
    for ev, rids in region_sets.items():
        rlist = list(dict.fromkeys(str(r) for r in rids))
        if not rlist:
            msg = f"region_sets[{ev!r}] is empty"
            raise ValueError(msg)
        unknown = [r for r in rlist if r not in avail]
        if unknown:
            msg = f"region_sets[{ev!r}] references unknown region_id(s) {unknown!r}"
            raise ValueError(msg)
        clean_sets[str(ev)] = rlist
    event_names = list(clean_sets)

    if profiles is not None:
        ev_set = set(clean_sets)
        for cname, pred in profiles.items():
            bad_ev = [e for e in pred if e not in ev_set]
            if bad_ev:
                msg = f"profiles[{cname!r}] references unknown event(s) {bad_ev!r} (known: {event_names!r})"
                raise ValueError(msg)
            for ek, want in pred.items():
                if not isinstance(want, (bool, np.bool_)):
                    msg = f"profiles[{cname!r}][{ek!r}] must be a bool (True/False), got {want!r}."
                    raise ValueError(msg)

    log_prior_odds = float(np.log(prior / (1.0 - prior)))
    n_cells = src_ad.n_obs
    ev_status: dict[str, np.ndarray] = {}
    ev_data: dict[str, object] = {"cell": pd.Series(src_ad.obs_names.astype(str), dtype=_STR)}
    total_n = np.zeros(n_cells, dtype=np.int32)

    for ev, rlist in clean_sets.items():
        s_llr = llr_df[rlist].fillna(0.0).to_numpy(dtype=np.float64).sum(axis=1)
        s_n = n_df[rlist].fillna(0).to_numpy(dtype=np.int32).sum(axis=1)
        post = expit(s_llr + log_prior_odds)
        status = np.full(n_cells, "ambiguous", dtype=object)
        status[post >= posterior_threshold] = "present"
        status[post <= (1.0 - posterior_threshold)] = "absent"
        status[s_n == 0] = "no_data"
        ev_status[ev] = status
        ev_data[f"llr_{ev}"] = s_llr.astype(np.float32)
        ev_data[f"post_{ev}"] = post.astype(np.float32)
        ev_data[f"n_{ev}"] = s_n
        ev_data[f"status_{ev}"] = pd.Series(status, dtype=_STR)
        total_n += s_n
    events_df = pd.DataFrame(ev_data)

    signatures = [";".join(f"{ev}:{ev_status[ev][i]}" for ev in event_names) for i in range(n_cells)]
    if profiles is not None:
        ordered = sorted(enumerate(profiles.items()), key=lambda item: (-len(item[1][1]), item[0]))
        clone_calls = np.full(n_cells, "unresolved", dtype=object)
        matched = np.zeros(n_cells, dtype=bool)
        for _order, (cname, pred) in ordered:
            cond = ~matched
            for ev, want in pred.items():
                cond &= ev_status[ev] == ("present" if want else "absent")
            clone_calls[cond] = str(cname)
            matched |= cond
        clone_calls[total_n < min_molecules] = "no_data"
    else:
        clone_calls = np.where(total_n < min_molecules, "no_data", signatures)

    clones_df = pd.DataFrame(
        {
            "cell": pd.Series(src_ad.obs_names.astype(str), dtype=_STR),
            "total_molecules": total_n,
            "signature": pd.Series(signatures, dtype=_STR),
            "clone": pd.Series(clone_calls, dtype=_STR),
        }
    )

    target_ld = safe_copy(ldata) if copy else ldata
    write_uns_payload(
        target_ld.require(modality),
        key_added,
        params={
            "region_sets": {k: list(v) for k, v in clean_sets.items()},
            "profiles": {k: {ek: bool(ev) for ek, ev in v.items()} for k, v in profiles.items()} if profiles is not None else None,
            "regions_key": regions_key, "prior": float(prior),
            "posterior_threshold": float(posterior_threshold), "min_molecules": int(min_molecules),
        },
        tables={"events": events_df, "clones": clones_df},
        summary={"n_cells": int(n_cells), "clone_counts": {str(k): int(v) for k, v in clones_df["clone"].value_counts().items()}},
    )
    return target_ld if copy else None


def predict_cis_splicing(  # noqa: PLR0913
    ldata: LongData,
    *,
    groupby: str,
    reference_group: str | Sequence[str],
    target_groups: Sequence[str] | None = None,
    counts_key: str = "allelic_junction_counts",
    min_ref_molecules: int = 20,
    ref_baf_range: tuple[float, float] = (0.3, 0.7),
    min_group_molecules: int = 10,
    loh_threshold: float = 0.35,
    imbalance_threshold: float = 0.15,
    key_added: str = "cis_splicing",
    copy: bool = False,
) -> LongData | None:
    """Predict group splicing shifts from allelic composition and decompose *trans* residuals."""
    payload, counts_df = read_uns_payload(
        ldata, counts_key, modality=None, table="cell_counts",
        require=True, producer="sclr.bam.count_allelic_junctions",
    )
    pairs_meta: pd.DataFrame | None = payload.get("tables", {}).get("pairs")
    labels = _resolve_container_groups(ldata, groupby)
    ref_groups, t_groups = _resolve_ref_and_target_groups(labels, reference_group, target_groups)
    ref_set = set(ref_groups)

    lbl_map = labels.dropna().astype(str).to_dict()
    mapped = counts_df["cell"].astype(str).map(lbl_map)
    keep = mapped.isin(ref_set | set(t_groups))
    df = counts_df.loc[keep].copy()
    df["group"] = mapped.loc[keep]
    df["ref_tot"] = df["ref_inc"].to_numpy(dtype=np.float64) + df["ref_exc"].to_numpy(dtype=np.float64)
    df["alt_tot"] = df["alt_inc"].to_numpy(dtype=np.float64) + df["alt_exc"].to_numpy(dtype=np.float64)
    df["all_inc"] = df["ref_inc"].to_numpy(dtype=np.float64) + df["alt_inc"].to_numpy(dtype=np.float64)
    df["all_tot"] = df["ref_tot"].to_numpy(dtype=np.float64) + df["alt_tot"].to_numpy(dtype=np.float64)

    def _stats_frame(sub: pd.DataFrame) -> dict[str, float]:
        s_all, se_all = _cell_ratio_share(sub["all_inc"].to_numpy(), sub["all_tot"].to_numpy())
        s_alt, se_alt = _cell_ratio_share(sub["alt_inc"].to_numpy(dtype=np.float64), sub["alt_tot"].to_numpy())
        s_ref, se_ref = _cell_ratio_share(sub["ref_inc"].to_numpy(dtype=np.float64), sub["ref_tot"].to_numpy())
        n_all, n_alt, n_ref = float(sub["all_tot"].sum()), float(sub["alt_tot"].sum()), float(sub["ref_tot"].sum())
        return {
            "s_all": s_all, "se_all": se_all, "s_alt": s_alt, "se_alt": se_alt,
            "s_ref": s_ref, "se_ref": se_ref, "n_all": n_all, "n_alt": n_alt, "n_ref": n_ref,
            "f_alt": n_alt / n_all if n_all > 0 else float("nan"),
        }

    pair_to_meta = (
        pairs_meta.drop_duplicates(subset=["pair_id"]).set_index("pair_id").to_dict("index")
        if pairs_meta is not None and "pair_id" in pairs_meta.columns
        else {}
    )

    rows: list[dict] = []
    for pid, p_df in df.groupby("pair_id", sort=False, observed=True):
        ref_sub = p_df[p_df["group"].isin(ref_set)]
        if ref_sub.empty:
            continue
        rs = _stats_frame(ref_sub)
        if rs["n_all"] < min_ref_molecules or rs["n_alt"] <= 0 or rs["n_ref"] <= 0 or not (ref_baf_range[0] <= rs["f_alt"] <= ref_baf_range[1]):
            continue
        meta = pair_to_meta.get(str(pid), {})
        gene_id, chrom, junction = _opt_str(meta.get("gene_id", "")), _opt_str(meta.get("chrom", "")), _opt_str(meta.get("junction", ""))
        pos = int(meta["pos"]) if "pos" in meta and pd.notna(meta["pos"]) else -1

        by_group = {str(gk): g_df for gk, g_df in p_df.groupby("group", sort=False, observed=True)}
        for g in t_groups:
            g_sub = by_group.get(g)
            if g_sub is None or g_sub.empty:
                continue
            gs = _stats_frame(g_sub)
            if gs["n_all"] < min_group_molecules:
                continue
            p_imb = float(binomtest(round(gs["n_alt"]), round(gs["n_all"]), rs["f_alt"]).pvalue)
            dev = abs(gs["f_alt"] - 0.5)
            state = (
                "loh" if p_imb < 0.01 and dev >= loh_threshold
                else "imbalanced" if p_imb < 0.01 and dev >= imbalance_threshold
                else "balanced" if dev < imbalance_threshold
                else "undetermined"
            )
            s_pred = gs["f_alt"] * rs["s_alt"] + (1.0 - gs["f_alt"]) * rs["s_ref"]
            retained = "alt" if gs["f_alt"] >= 0.5 else "ref"
            t_res = gs[f"s_{retained}"] - rs[f"s_{retained}"]
            t_se = float(np.hypot(gs[f"se_{retained}"], rs[f"se_{retained}"]))
            rows.append(
                {
                    "pair_id": str(pid), "gene_id": gene_id, "chrom": chrom, "pos": pos, "junction": junction,
                    "group": g, "allelic_state": state, "p_imbalance": p_imb,
                    "n_ref_group": round(rs["n_all"]), "f_alt_ref": rs["f_alt"],
                    "s_all_ref": rs["s_all"], "s_ref_ref": rs["s_ref"], "s_alt_ref": rs["s_alt"],
                    "n_group": round(gs["n_all"]), "f_alt": gs["f_alt"], "s_obs": gs["s_all"], "se_obs": gs["se_all"],
                    "s_pred": s_pred, "d_obs": gs["s_all"] - rs["s_all"], "d_pred": s_pred - rs["s_all"],
                    "retained_allele": retained, "trans_residual": t_res, "trans_se": t_se,
                    "trans_z": float(t_res / t_se) if np.isfinite(t_se) and t_se > 0 else float("nan"),
                }
            )

    res_df = _typed_frame(
        rows,
        {
            "pair_id": _STR, "gene_id": _STR, "chrom": _STR, "pos": np.int64, "junction": _STR,
            "group": _STR, "allelic_state": _STR, "p_imbalance": np.float64, "n_ref_group": np.int64,
            "f_alt_ref": np.float64, "s_all_ref": np.float64, "s_ref_ref": np.float64, "s_alt_ref": np.float64,
            "n_group": np.int64, "f_alt": np.float64, "s_obs": np.float64, "se_obs": np.float64,
            "s_pred": np.float64, "d_obs": np.float64, "d_pred": np.float64, "retained_allele": _STR,
            "trans_residual": np.float64, "trans_se": np.float64, "trans_z": np.float64,
        },
    )

    def _uncentered_r2(sub: pd.DataFrame) -> tuple[float, int]:
        if sub.empty:
            return float("nan"), 0
        tmp = sub.assign(_dedup_key=sub["gene_id"].where(sub["gene_id"] != "", sub["pair_id"]))
        best = tmp.sort_values(["n_group", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates(["_dedup_key", "group"])
        obs_v, pred_v = best["d_obs"].to_numpy(dtype=np.float64), best["d_pred"].to_numpy(dtype=np.float64)
        denom = float(np.sum(obs_v * obs_v))
        return (float(1.0 - np.sum((obs_v - pred_v) ** 2) / denom), len(best)) if denom > 0.0 else (float("nan"), len(best))

    r2_loh, n_loh_genes = _uncentered_r2(res_df[res_df["allelic_state"] == "loh"])
    r2_all, n_all_genes = _uncentered_r2(res_df)

    target_ld = safe_copy(ldata) if copy else ldata
    write_uns_payload(
        target_ld,
        key_added,
        params={
            "groupby": groupby, "reference_group": list(ref_groups), "target_groups": list(t_groups),
            "counts_key": counts_key, "min_ref_molecules": int(min_ref_molecules),
            "ref_baf_range": [float(ref_baf_range[0]), float(ref_baf_range[1])],
            "min_group_molecules": int(min_group_molecules), "loh_threshold": float(loh_threshold),
            "imbalance_threshold": float(imbalance_threshold),
        },
        tables={"results": res_df},
        summary={
            "n_rows": len(res_df),
            "n_loh_rows": int((res_df["allelic_state"] == "loh").sum()) if len(res_df) else 0,
            "n_loh_gene_groups": int(n_loh_genes), "r2_loh": r2_loh,
            "n_all_gene_groups": int(n_all_genes), "r2_all": r2_all,
        },
    )
    return target_ld if copy else None
