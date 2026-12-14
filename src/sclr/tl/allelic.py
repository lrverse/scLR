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
from scipy.special import betaln
from scipy.stats import binomtest

from sclr._resolvers import read_uns_payload, require_layer, resolve_obs_groups, write_uns_payload
from sclr._stats._models import log_binom_coeff

__all__ = [
    "assign_allelic_clones",
    "predict_cis_splicing",
    "score_allelic_regions",
    "segment_allelic_imbalance",
]

StateLevels = Literal["ternary", "binary"]



def _chrom_sort_key(chrom: str) -> tuple[int, int, str]:
    core = chrom[3:] if chrom.startswith("chr") else chrom
    if core.isdigit():
        return (0, int(core), chrom)
    special = {"X": 1, "Y": 2, "M": 3, "MT": 3}
    if core in special:
        return (1, special[core], chrom)
    return (2, 0, chrom)


def _normalize_group_list(
    groups: str | Sequence[str],
    valid: set[str],
    *,
    param: str,
) -> list[str]:
    items = [groups] if isinstance(groups, str) else [str(g) for g in groups]
    if not items:
        msg = f"`{param}` must contain at least one group label"
        raise ValueError(msg)
    # Preserve order while deduplicating.
    dedup = list(dict.fromkeys(items))
    unknown = [g for g in dedup if g not in valid]
    if unknown:
        msg = f"`{param}` contains unknown label(s) {unknown!r} (available: {sorted(valid)!r})"
        raise ValueError(msg)
    return dedup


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
    return ad, sp.csr_matrix(ref, dtype=np.int64), sp.csr_matrix(alt, dtype=np.int64)


def _group_allele_sums(
    labels: pd.Series,
    group_names: list[str],
    ref_csr: sp.csr_matrix,
    alt_csr: sp.csr_matrix,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum sparse ref/alt counts per group -> dense ``(n_groups, n_vars)`` int64 arrays."""
    lbl_arr = labels.astype(str).to_numpy()
    rows: list[int] = []
    cols: list[int] = []
    g_to_i = {g: i for i, g in enumerate(group_names)}
    for ci, g in enumerate(lbl_arr):
        gi = g_to_i.get(g)
        if gi is not None:
            rows.append(gi)
            cols.append(ci)
    ind = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.int64), (rows, cols)),
        shape=(len(group_names), len(lbl_arr)),
    )
    r_sum = np.asarray((ind @ ref_csr).toarray(), dtype=np.int64)
    a_sum = np.asarray((ind @ alt_csr).toarray(), dtype=np.int64)
    return r_sum, a_sum


def _bb_logpmf(k: np.ndarray, n: np.ndarray, f: float, rho: float) -> np.ndarray:
    a = f * (1.0 - rho) / rho
    b = (1.0 - f) * (1.0 - rho) / rho
    return log_binom_coeff(k, n) + betaln(k + a, n - k + b) - betaln(a, b)


def _fit_reference_rho(alt_ref: np.ndarray, n_ref: np.ndarray) -> float:
    if len(n_ref) == 0:
        return 0.01
    k = alt_ref.astype(np.float64)
    n = n_ref.astype(np.float64)
    lbc = log_binom_coeff(k, n)

    def _nll(rho: float) -> float:
        a = 0.5 * (1.0 - rho) / rho
        return -float((lbc + betaln(k + a, n - k + a) - betaln(a, a)).sum())

    res = minimize_scalar(_nll, bounds=(1e-4, 0.5), method="bounded")
    return float(np.clip(res.x, 1e-4, 0.5)) if res.success and np.isfinite(res.x) else 0.01


def _sym_bb_emission(alt: np.ndarray, n: np.ndarray, states: np.ndarray, rho: float) -> np.ndarray:
    k = alt.astype(np.float64)
    nn = n.astype(np.float64)
    emit = np.empty((len(k), len(states)), dtype=np.float64)
    log2 = np.log(2.0)
    for j, f in enumerate(states):
        if np.isclose(f, 0.5):
            emit[:, j] = _bb_logpmf(k, nn, 0.5, rho)
        else:
            emit[:, j] = np.logaddexp(_bb_logpmf(k, nn, f, rho), _bb_logpmf(k, nn, 1.0 - f, rho)) - log2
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


def _em_binomial_mixture(
    k: np.ndarray,
    n: np.ndarray,
    q0: float,
    *,
    max_iter: int = 300,
) -> tuple[float, float, float]:
    """2-component Binomial EM: ``pi * Bin(p1) + (1 - pi) * Bin(q0)`` with ``q0`` fixed."""
    if len(n) == 0:
        return 0.05, 0.0, 0.0
    p1 = min(0.05, max(q0 - 0.05, 0.003))
    pi = 0.5
    upper_p1 = min(0.45, max(q0 - 1e-4, 0.004))
    l0 = _binom_ll(k, n, q0)
    for _ in range(max_iter):
        l1 = _binom_ll(k, n, p1)
        w = 1.0 / (1.0 + ((1.0 - pi) / pi) * np.exp(np.clip(l0 - l1, -50.0, 50.0)))
        pi_new = float(np.clip(w.mean(), 1e-4, 1.0 - 1e-4))
        denom = float((w * n).sum())
        p1_new = float(np.clip((w * k).sum() / max(denom, 1e-9), 0.003, upper_p1))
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
    c = np.clip(llr, -50.0, 50.0)
    for _ in range(max_iter):
        w = 1.0 / (1.0 + ((1.0 - pi) / pi) * np.exp(-c))
        pi_new = float(np.clip(w.mean(), 1e-4, 1.0 - 1e-4))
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
    v_binom = p_sm * (1.0 - p_sm) / total_n
    return p, float(np.sqrt(max(v_ratio, v_binom)))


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

    Parameters
    ----------
    ldata
        Container with ``mod[modality]`` built by
        :func:`sclr.bam.recover_alleles_from_bam`.
    groupby
        ``obs`` column defining cell groups.
    reference_group
        One or more diploid control group labels in ``obs[groupby]``.
    target_groups
        Target groups to segment (default: all non-reference groups).
    modality
        Allele modality name (default: ``"allele"``).
    states
        Symmetric major-allele fraction HMM states (must lie in ``[0.5, 1)``).
    ref_baf_range, min_ref_molecules
        Filters selecting diploid-balanced heterozygous variants.
    p_switch, min_snp_molecules, min_region_snps, bridge_gap
        HMM transition probability, minimum SNP depth, minimum region SNP
        count, and gap bridging tolerance.
    loh_state, imbalance_state, state_levels
        Discrete call thresholds (``"ternary"``: ``loh``/``imbalanced``/``balanced``;
        ``"binary"``: ``imbalanced``/``balanced``).
    key_added, copy
        Output ``uns`` payload key on ``mod[modality]``, and copy flag.
    """
    if state_levels not in ("ternary", "binary"):
        msg = f"state_levels={state_levels!r}; expected 'ternary' or 'binary'"
        raise ValueError(msg)
    state_arr = np.asarray(list(states), dtype=np.float64)
    if state_arr.size < 2 or np.any(state_arr < 0.5) or np.any(state_arr >= 1.0):
        msg = "`states` must have >= 2 values in [0.5, 1.0)"
        raise ValueError(msg)
    if not (0.0 < p_switch < 0.5):
        msg = f"p_switch must be in (0, 0.5), got {p_switch}"
        raise ValueError(msg)

    target_ld = ldata.copy() if copy else ldata
    ad, ref_csr, alt_csr = _require_allele_modality(target_ld, modality)
    labels = resolve_obs_groups(target_ld, groupby, modality=modality)
    ordered_labels = list(dict.fromkeys(labels.dropna().astype(str)))
    valid_labels = set(ordered_labels)

    ref_groups = _normalize_group_list(reference_group, valid_labels, param="reference_group")
    ref_set = set(ref_groups)
    if target_groups is None:
        t_groups = [g for g in ordered_labels if g not in ref_set]
        if not t_groups:
            msg = "no non-reference groups available for `target_groups`"
            raise ValueError(msg)
    else:
        t_groups = _normalize_group_list(target_groups, valid_labels, param="target_groups")

    # Sort variants in natural genomic chromosome order, then position.
    chrom_vals = ad.var["chrom"].astype(str).to_numpy()
    pos_vals = ad.var["pos"].to_numpy(dtype=np.int64)
    ordered_chroms = sorted(dict.fromkeys(chrom_vals), key=_chrom_sort_key)
    chrom_order = {c: i for i, c in enumerate(ordered_chroms)}
    chrom_code = np.fromiter((chrom_order[c] for c in chrom_vals), dtype=np.int64, count=len(chrom_vals))
    sort_idx = np.lexsort((pos_vals, chrom_code))

    all_groups = ref_groups + [g for g in t_groups if g not in ref_set]
    r_sum_all, a_sum_all = _group_allele_sums(labels, all_groups, ref_csr, alt_csr)
    g_pos = {g: i for i, g in enumerate(all_groups)}

    ref_idx = [g_pos[g] for g in ref_groups]
    ref_r = r_sum_all[ref_idx].sum(axis=0)[sort_idx]
    ref_a = a_sum_all[ref_idx].sum(axis=0)[sort_idx]
    ref_n = ref_r + ref_a
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_baf = np.where(ref_n > 0, ref_a / ref_n, np.nan)
    het_mask = (ref_n >= min_ref_molecules) & (ref_baf >= ref_baf_range[0]) & (ref_baf <= ref_baf_range[1])
    rho = _fit_reference_rho(ref_a[het_mask], ref_n[het_mask])

    chrom_sorted = chrom_vals[sort_idx]
    pos_sorted = pos_vals[sort_idx]
    arm_sorted = ad.var["arm"].astype(str).to_numpy()[sort_idx] if "arm" in ad.var.columns else None

    het_pos = np.flatnonzero(het_mask)
    n_het = len(het_pos)
    het_chrom = chrom_sorted[het_pos]
    het_pos_bp = pos_sorted[het_pos]

    # Per-group HMM segmentation on het SNPs.
    seg_rows: list[dict] = []
    state_mat = np.full((len(t_groups), n_het), -1, dtype=np.int64)
    covered_mat = np.zeros((len(t_groups), n_het), dtype=bool)
    t_ref_het = np.empty((len(t_groups), n_het), dtype=np.int64)
    t_alt_het = np.empty((len(t_groups), n_het), dtype=np.int64)

    for gi, g in enumerate(t_groups):
        rg = r_sum_all[g_pos[g]][sort_idx][het_pos]
        ag = a_sum_all[g_pos[g]][sort_idx][het_pos]
        t_ref_het[gi] = rg
        t_alt_het[gi] = ag
        ng = rg + ag

        for ch in dict.fromkeys(het_chrom):
            ch_idx = np.flatnonzero(het_chrom == ch)
            idx = ch_idx[ng[ch_idx] >= min_snp_molecules]
            if len(idx) < 3:
                continue
            covered_mat[gi, idx] = True
            path = _viterbi(_sym_bb_emission(ag[idx], ng[idx], state_arr, rho), p_switch)
            brks = np.flatnonzero(np.diff(path)) + 1
            seg_bounds: list[tuple[int, int, int]] = []
            for a0, a1 in zip(np.r_[0, brks], np.r_[brks, len(path)], strict=False):
                sub = idx[a0:a1]
                st = int(path[a0])
                seg_bounds.append((int(sub[0]), int(sub[-1]), st))
                baf = ag[sub] / ng[sub]
                seg_rows.append(
                    {
                        "group": g,
                        "chrom": str(ch),
                        "start": int(het_pos_bp[sub[0]]),
                        "end": int(het_pos_bp[sub[-1]]),
                        "n_snps": len(sub),
                        "state_f": float(state_arr[st]),
                        "median_abs_dev": float(np.median(np.abs(baf - 0.5))),
                        "molecules": int(ng[sub].sum()),
                    }
                )

            # Piecewise-constant HMM missing-emission interpolation across all het SNPs on ch,
            # so a sparse subcluster never erases chromosome arms covered by other target_groups.
            c_lo_idx, c_hi_idx = int(ch_idx[0]), int(ch_idx[-1])
            state_mat[gi, c_lo_idx : seg_bounds[0][0] + 1] = seg_bounds[0][2]
            for s0, s1, st in seg_bounds:
                state_mat[gi, s0 : s1 + 1] = st
            state_mat[gi, seg_bounds[-1][1] : c_hi_idx + 1] = seg_bounds[-1][2]
            for (_p0, prev_end, prev_st), (next_start, _n1, next_st) in pairwise(seg_bounds):
                if next_start > prev_end + 1:
                    gap = np.arange(prev_end + 1, next_start)
                    mid_bp = (int(het_pos_bp[prev_end]) + int(het_pos_bp[next_start])) // 2
                    left_mask = het_pos_bp[gap] <= mid_bp
                    state_mat[gi, gap[left_mask]] = prev_st
                    state_mat[gi, gap[~left_mask]] = next_st

    segments_df = pd.DataFrame(
        seg_rows,
        columns=["group", "chrom", "start", "end", "n_snps", "state_f", "median_abs_dev", "molecules"],
    )
    if len(segments_df):
        for col in ("group", "chrom"):
            segments_df[col] = segments_df[col].astype(pd.StringDtype())

    # Consolidate K-agnostic regions across target_groups.
    inf_any = np.any(state_mat >= 0, axis=0) if n_het else np.zeros(0, dtype=bool)
    f_mat = np.where(state_mat >= 0, state_arr[np.maximum(state_mat, 0)], np.nan)

    def _call_label(f_val: float) -> str:
        if np.isnan(f_val):
            return "unmeasured"
        if state_levels == "ternary" and f_val >= loh_state:
            return "loh"
        if f_val >= imbalance_state:
            return "imbalanced"
        return "balanced"

    joint_labels = np.full(n_het, "-", dtype=object)
    for s in np.flatnonzero(inf_any):
        calls = [_call_label(float(f_mat[gi, s])) for gi in range(len(t_groups))]
        if any(c in ("loh", "imbalanced") for c in calls):
            joint_labels[s] = "|".join(calls)

    region_rows: list[dict] = []
    het_region_id = np.full(n_het, "", dtype=object)
    used_ids: set[str] = set()

    for ch in dict.fromkeys(het_chrom[inf_any]):
        idx = np.flatnonzero((het_chrom == ch) & inf_any)
        lab = joint_labels[idx].copy()
        for _ in range(2):
            brks = np.flatnonzero(lab[1:] != lab[:-1]) + 1
            runs = list(zip(np.r_[0, brks], np.r_[brks, len(lab)], strict=False))
            for r_i in range(1, len(runs) - 1):
                (a0, _), (c0, c1), (d0, _) = runs[r_i - 1], runs[r_i], runs[r_i + 1]
                if (c1 - c0) <= bridge_gap and lab[a0] == lab[d0] and lab[a0] != "-":
                    lab[c0:c1] = lab[a0]
        brks = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        for a0, a1 in zip(np.r_[0, brks], np.r_[brks, len(lab)], strict=False):
            if lab[a0] == "-" or (a1 - a0) < min_region_snps:
                continue
            sub = idx[a0:a1]
            p0, p1 = int(het_pos_bp[sub[0]]), int(het_pos_bp[sub[-1]])
            base_id = f"{ch}:{p0}-{p1}"
            rid = base_id
            suffix = 2
            while rid in used_ids:
                rid = f"{base_id}_{suffix}"
                suffix += 1
            used_ids.add(rid)
            het_region_id[sub] = rid

            calls_t = tuple(str(lab[a0]).split("|"))
            imb_groups = [g for g, c in zip(t_groups, calls_t, strict=False) if c in ("loh", "imbalanced")]
            loh_groups = [g for g, c in zip(t_groups, calls_t, strict=False) if c == "loh"]
            pattern = ";".join(
                f"{g}:{c}" for g, c in zip(t_groups, calls_t, strict=False) if c in ("loh", "imbalanced")
            )

            # Choose phase_group as the imbalanced group with strongest median |BAF - 0.5| over covered SNPs.
            med_devs: dict[str, float] = {}
            mean_fs: dict[str, float] = {}
            mols_g: dict[str, int] = {}
            for gi, g in enumerate(t_groups):
                ng = t_ref_het[gi, sub] + t_alt_het[gi, sub]
                cov = ng >= min_snp_molecules
                if not np.any(cov):
                    cov = ng > 0
                if np.any(cov):
                    baf = t_alt_het[gi, sub[cov]] / ng[cov]
                    med_devs[g] = float(np.median(np.abs(baf - 0.5)))
                else:
                    med_devs[g] = float("nan")
                f_sub = f_mat[gi, sub]
                valid_f = f_sub[~np.isnan(f_sub)]
                mean_fs[g] = float(np.median(valid_f)) if len(valid_f) else float("nan")
                mols_g[g] = int(ng.sum())
            phase_group = max(
                imb_groups,
                key=lambda g: (-1.0 if np.isnan(med_devs[g]) else med_devs[g], mols_g[g]),
            )

            rec = {
                "region_id": rid,
                "chrom": str(ch),
                "start": p0,
                "end": p1,
                "n_snps": len(sub),
                "phase_group": phase_group,
                "imbalanced_groups": ";".join(imb_groups),
                "loh_groups": ";".join(loh_groups),
                "n_imbalanced_groups": len(imb_groups),
                "pattern": pattern,
            }
            for g, c in zip(t_groups, calls_t, strict=False):
                rec[f"state_{g}"] = c
                rec[f"state_f_{g}"] = mean_fs[g]
                rec[f"median_dev_{g}"] = med_devs[g]
            region_rows.append(rec)

    base_reg_cols = [
        "region_id", "chrom", "start", "end", "n_snps",
        "phase_group", "imbalanced_groups", "loh_groups", "n_imbalanced_groups", "pattern",
    ]
    extra_reg_cols = [c for g in t_groups for c in (f"state_{g}", f"state_f_{g}", f"median_dev_{g}")]
    regions_df = pd.DataFrame(region_rows, columns=base_reg_cols + extra_reg_cols)
    for col in ("region_id", "chrom", "phase_group", "imbalanced_groups", "loh_groups", "pattern"):
        regions_df[col] = regions_df[col].astype(pd.StringDtype())
    for g in t_groups:
        regions_df[f"state_{g}"] = regions_df[f"state_{g}"].astype(pd.StringDtype())

    # Pairwise haplotype concordance across imbalanced regions/arms.
    conc_rows: list[dict] = []
    if len(t_groups) >= 2 and n_het:
        if arm_sorted is not None:
            units = arm_sorted[het_pos]
        elif np.any(het_region_id != ""):
            units = np.where(het_region_id != "", het_region_id, het_chrom)
        else:
            units = het_chrom
        for gi, gj in combinations(range(len(t_groups)), 2):
            imb_both = covered_mat[gi] & covered_mat[gj] & (f_mat[gi] >= imbalance_state) & (f_mat[gj] >= imbalance_state)
            unamb = (t_alt_het[gi] != t_ref_het[gi]) & (t_alt_het[gj] != t_ref_het[gj])
            valid = imb_both & unamb
            for u in dict.fromkeys(units[valid]):
                if not u:
                    continue
                sub = np.flatnonzero(valid & (units == u))
                if len(sub) < min_region_snps:
                    continue
                same = (t_alt_het[gi, sub] < t_ref_het[gi, sub]) == (t_alt_het[gj, sub] < t_ref_het[gj, sub])
                n_same = int(same.sum())
                n_tot = len(sub)
                conc_rows.append(
                    {
                        "group_a": t_groups[gi],
                        "group_b": t_groups[gj],
                        "unit": str(u),
                        "n_snps": n_tot,
                        "n_concordant": n_same,
                        "concordance": n_same / n_tot,
                        "p_value": float(binomtest(n_same, n_tot, 0.5).pvalue),
                    }
                )
    conc_df = pd.DataFrame(
        conc_rows,
        columns=["group_a", "group_b", "unit", "n_snps", "n_concordant", "concordance", "p_value"],
    )
    for col in ("group_a", "group_b", "unit"):
        conc_df[col] = conc_df[col].astype(pd.StringDtype())

    write_uns_payload(
        ad,
        key_added,
        params={
            "groupby": groupby,
            "reference_group": list(ref_groups),
            "target_groups": list(t_groups),
            "states": [float(x) for x in state_arr],
            "ref_baf_range": [float(ref_baf_range[0]), float(ref_baf_range[1])],
            "min_ref_molecules": int(min_ref_molecules),
            "p_switch": float(p_switch),
            "min_snp_molecules": int(min_snp_molecules),
            "min_region_snps": int(min_region_snps),
            "bridge_gap": int(bridge_gap),
            "loh_state": float(loh_state),
            "imbalance_state": float(imbalance_state),
            "state_levels": state_levels,
        },
        tables={
            "segments": segments_df,
            "regions": regions_df,
            "haplotype_concordance": conc_df,
        },
        summary={
            "n_het_variants": int(n_het),
            "rho": float(rho),
            "n_segments": len(segments_df),
            "n_regions": len(regions_df),
            "n_concordance_tests": len(conc_df),
        },
    )
    return target_ld if copy else None


def _resolve_block_ids(var_df: pd.DataFrame, snp_idx: np.ndarray, *, use_molecule_blocks: bool) -> np.ndarray:
    n_s = len(snp_idx)
    if not use_molecule_blocks:
        return np.arange(n_s, dtype=np.int64)
    if "molecule_block" in var_df.columns:
        raw = var_df["molecule_block"].to_numpy()[snp_idx]
        codes, _ = pd.factorize(raw)
        return codes.astype(np.int64)
    if "gene_id" in var_df.columns:
        raw = var_df["gene_id"].astype(object).to_numpy()[snp_idx]
        labels = [str(g) if pd.notna(g) and str(g) else f"__snp_{i}" for i, g in enumerate(raw)]
        codes, _ = pd.factorize(labels)
        return codes.astype(np.int64)
    return np.arange(n_s, dtype=np.int64)


def _score_one_region_counts(
    ref_sub: sp.csr_matrix,
    alt_sub: sp.csr_matrix,
    in_phase: np.ndarray,
    block_ids: np.ndarray,
    *,
    leave_one_cell_out: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_eff, n_eff)`` per cell with vectorized sparse LOCO and molecule-block collapse."""
    n_cells = ref_sub.shape[0]
    r_g = np.asarray(ref_sub[in_phase].sum(axis=0)).ravel().astype(np.int64)
    a_g = np.asarray(alt_sub[in_phase].sum(axis=0)).ravel().astype(np.int64)

    tot_coo = (ref_sub + alt_sub).tocoo()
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

    phased = a_eff != r_eff
    if not np.any(phased):
        return np.zeros(n_cells, dtype=np.float64), np.zeros(n_cells, dtype=np.int32)

    rows = rows[phased]
    cols = cols[phased]
    r_cs = r_cs[phased]
    a_cs = a_cs[phased]
    t_cs = t_cs[phased]
    lost_is_alt = a_eff[phased] < r_eff[phased]
    lost_cs = np.where(lost_is_alt, a_cs, r_cs)

    n_blocks = int(block_ids.max()) + 1
    if n_blocks == ref_sub.shape[1]:
        # Each SNP is its own block: direct bincount without grouping.
        n_cell = np.bincount(rows, weights=t_cs, minlength=n_cells).astype(np.int32)
        k_cell = np.bincount(rows, weights=lost_cs, minlength=n_cells).astype(np.float64)
        return k_cell, n_cell

    # Collapse per (cell, block): n_blk = max_s(tot), k_blk = n_blk * sum_s(lost) / sum_s(tot).
    keys = rows * n_blocks + block_ids[cols]
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    rows_s = rows[order]
    t_s = t_cs[order]
    lost_s = lost_cs[order]

    starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
    blk_cells = rows_s[starts]
    n_blk = np.maximum.reduceat(t_s, starts)
    t_blk_sum = np.add.reduceat(t_s, starts)
    k_blk_sum = np.add.reduceat(lost_s, starts)
    k_blk = n_blk * (k_blk_sum / t_blk_sum)

    n_cell = np.bincount(blk_cells, weights=n_blk, minlength=n_cells).astype(np.int32)
    k_cell = np.bincount(blk_cells, weights=k_blk, minlength=n_cells).astype(np.float64)
    return k_cell, n_cell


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
    """Score per-cell LOH / allelic-imbalance log-likelihood ratios across segmented regions.

    Uses vectorized sparse leave-one-cell-out (LOCO) phasing from each region's
    ``phase_group``, collapses correlated multi-SNP long-read counts via
    ``var["molecule_block"]`` (when ``use_molecule_blocks=True``), and fits a
    2-component Binomial EM on ``fit_groups`` anchored at diploid
    ``reference_group`` ``q0``.

    Writes ``tables["region_em"]`` to ``mod[modality].uns[key_added]`` and
    region-indexed DataFrames ``obsm["region_llr"]``,
    ``obsm["region_posterior"]``, and ``obsm["region_n"]`` on ``mod[modality]``.
    """
    target_ld = ldata.copy() if copy else ldata
    ad, ref_csr, alt_csr = _require_allele_modality(target_ld, modality)

    imb_params: dict = {}
    if regions is None:
        payload, reg_df = read_uns_payload(
            target_ld,
            imbalance_key,
            modality=modality,
            table="regions",
            require=True,
            producer="sclr.tl.segment_allelic_imbalance",
        )
        imb_params = payload.get("params", {})
    else:
        required = ("region_id", "chrom", "start", "end", "phase_group")
        missing = [c for c in required if c not in regions.columns]
        if missing:
            msg = f"`regions` is missing required column(s) {missing!r}"
            raise ValueError(msg)
        reg_df = regions.copy()

    if groupby is None:
        groupby = imb_params.get("groupby")
        if groupby is None:
            msg = "`groupby` is required when `regions` is supplied explicitly without an allelic_imbalance payload"
            raise ValueError(msg)

    labels = resolve_obs_groups(target_ld, groupby, modality=modality)
    valid_labels = set(labels.dropna().astype(str))
    ref_groups = _normalize_group_list(reference_group, valid_labels, param="reference_group")
    ref_set = set(ref_groups)
    lbl_arr = labels.astype(str).to_numpy()
    ref_mask = np.isin(lbl_arr, ref_groups)

    if fit_groups is None:
        fit_mask = ~ref_mask & labels.notna().to_numpy()
        fit_group_list = [g for g in sorted(valid_labels) if g not in ref_set]
    else:
        fit_group_list = _normalize_group_list(fit_groups, valid_labels, param="fit_groups")
        fit_mask = np.isin(lbl_arr, fit_group_list)

    # Match heterozygous filter used in segmentation when available.
    r_ref = np.asarray(ref_csr[ref_mask].sum(axis=0)).ravel().astype(np.int64)
    a_ref = np.asarray(alt_csr[ref_mask].sum(axis=0)).ravel().astype(np.int64)
    n_ref = r_ref + a_ref
    min_ref_mol = int(imb_params.get("min_ref_molecules", 1))
    baf_lo, baf_hi = imb_params.get("ref_baf_range", (0.0, 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_baf = np.where(n_ref > 0, a_ref / n_ref, np.nan)
    het_mask = (n_ref >= min_ref_mol) & (ref_baf >= baf_lo) & (ref_baf <= baf_hi)

    chrom_arr = ad.var["chrom"].astype(str).to_numpy()
    pos_arr = ad.var["pos"].to_numpy(dtype=np.int64)
    n_cells = ad.n_obs

    region_ids = [str(r) for r in reg_df["region_id"]]
    llr_mat = np.zeros((n_cells, len(region_ids)), dtype=np.float32)
    post_mat = np.full((n_cells, len(region_ids)), 0.5, dtype=np.float32)
    n_mat = np.zeros((n_cells, len(region_ids)), dtype=np.int32)
    em_rows: list[dict] = []

    for ri, row in enumerate(reg_df.itertuples(index=False)):
        rid = str(row.region_id)
        chrom = str(row.chrom)
        start, end = int(row.start), int(row.end)
        phase_grp = str(row.phase_group)
        if phase_grp not in valid_labels:
            msg = f"region {rid!r} references phase_group={phase_grp!r} not found in obs[{groupby!r}]"
            raise ValueError(msg)

        snp_idx = np.flatnonzero(het_mask & (chrom_arr == chrom) & (pos_arr >= start) & (pos_arr <= end))
        if len(snp_idx) == 0:
            em_rows.append(
                {
                    "region_id": rid,
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "phase_group": phase_grp,
                    "n_snps": 0,
                    "n_blocks": 0,
                    "q0": np.nan,
                    "p1": np.nan,
                    "prevalence": np.nan,
                    "prevalence_phase_group": np.nan,
                    "ll_gain": 0.0,
                }
            )
            continue

        block_ids = _resolve_block_ids(ad.var, snp_idx, use_molecule_blocks=use_molecule_blocks)
        in_phase = lbl_arr == phase_grp
        k_cell, n_cell = _score_one_region_counts(
            ref_csr[:, snp_idx],
            alt_csr[:, snp_idx],
            in_phase,
            block_ids,
            leave_one_cell_out=leave_one_cell_out,
        )

        ref_tot = float(n_cell[ref_mask].sum())
        q0 = float(k_cell[ref_mask].sum() / ref_tot) if ref_tot > 0 else 0.5
        q0 = float(np.clip(q0, 0.05, 0.95))

        fit_cov = fit_mask & (n_cell > 0)
        p1, pi, ll_gain = _em_binomial_mixture(k_cell[fit_cov], n_cell[fit_cov].astype(np.float64), q0)

        cov = n_cell > 0
        llr = np.zeros(n_cells, dtype=np.float64)
        llr[cov] = _binom_ll(k_cell[cov], n_cell[cov], p1) - _binom_ll(k_cell[cov], n_cell[cov], q0)
        post = 1.0 / (1.0 + np.exp(-np.clip(llr, -40.0, 40.0)))

        phase_cov = in_phase & cov
        prev_phase = _em_prevalence_from_llr(llr[phase_cov])

        llr_mat[:, ri] = llr.astype(np.float32)
        post_mat[:, ri] = post.astype(np.float32)
        n_mat[:, ri] = n_cell
        em_rows.append(
            {
                "region_id": rid,
                "chrom": chrom,
                "start": start,
                "end": end,
                "phase_group": phase_grp,
                "n_snps": len(snp_idx),
                "n_blocks": int(block_ids.max()) + 1,
                "q0": q0,
                "p1": p1,
                "prevalence": pi,
                "prevalence_phase_group": prev_phase,
                "ll_gain": ll_gain,
            }
        )

    cols = pd.Index(region_ids, name=None)
    ad.obsm["region_llr"] = pd.DataFrame(llr_mat, index=ad.obs_names, columns=cols)
    ad.obsm["region_posterior"] = pd.DataFrame(post_mat, index=ad.obs_names, columns=cols)
    ad.obsm["region_n"] = pd.DataFrame(n_mat, index=ad.obs_names, columns=cols)

    em_df = pd.DataFrame(
        em_rows,
        columns=[
            "region_id", "chrom", "start", "end", "phase_group",
            "n_snps", "n_blocks", "q0", "p1", "prevalence", "prevalence_phase_group", "ll_gain",
        ],
    )
    for col in ("region_id", "chrom", "phase_group"):
        em_df[col] = em_df[col].astype(pd.StringDtype())

    write_uns_payload(
        ad,
        key_added,
        params={
            "groupby": groupby,
            "reference_group": list(ref_groups),
            "fit_groups": list(fit_group_list),
            "imbalance_key": None if regions is not None else imbalance_key,
            "leave_one_cell_out": bool(leave_one_cell_out),
            "use_molecule_blocks": bool(use_molecule_blocks),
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
    """Aggregate per-region LLRs into multi-event posteriors and optional clone labels.

    Parameters
    ----------
    ldata
        Container with ``mod[modality].obsm["region_llr"]`` and
        ``obsm["region_n"]`` produced by :func:`score_allelic_regions`.
    region_sets
        Mapping ``{event_name: [region_id, ...]}``.
    profiles
        Optional ``{clone_name: {event_name: True | False}}`` partial
        predicates. Omitted event keys act as wildcards (don't-care). Evaluated
        from most constrained (most event keys) to least constrained, breaking
        ties by declaration order.
    modality, regions_key
        Allele modality and upstream regions payload key.
    prior, posterior_threshold, min_molecules
        Event prior, posterior cutoff for ``present`` / ``absent``, and minimum
        total marker molecules across all events to avoid ``no_data``.
    key_added, copy
        Output payload key on ``mod[modality].uns`` and copy flag.
    """
    if not region_sets:
        msg = "`region_sets` must be a non-empty mapping"
        raise ValueError(msg)
    if not (0.0 < prior < 1.0):
        msg = f"prior must be in (0, 1), got {prior}"
        raise ValueError(msg)
    if not (0.5 < posterior_threshold < 1.0):
        msg = f"posterior_threshold must be in (0.5, 1), got {posterior_threshold}"
        raise ValueError(msg)

    target_ld = ldata.copy() if copy else ldata
    ad = target_ld.require(modality)
    for key in ("region_llr", "region_n"):
        if key not in ad.obsm or not isinstance(ad.obsm[key], pd.DataFrame):
            msg = (
                f"mod[{modality!r}].obsm[{key!r}] DataFrame not found; "
                "run sclr.tl.score_allelic_regions first."
            )
            raise ValueError(msg)

    llr_df: pd.DataFrame = ad.obsm["region_llr"]
    n_df: pd.DataFrame = ad.obsm["region_n"]
    avail_regions = set(llr_df.columns)

    event_names = list(region_sets.keys())
    clean_sets: dict[str, list[str]] = {}
    for ev, rids in region_sets.items():
        rlist = [str(r) for r in rids]
        if not rlist:
            msg = f"region_sets[{ev!r}] is empty"
            raise ValueError(msg)
        unknown = [r for r in rlist if r not in avail_regions]
        if unknown:
            msg = f"region_sets[{ev!r}] references unknown region_id(s) {unknown!r}"
            raise ValueError(msg)
        clean_sets[str(ev)] = rlist

    if profiles is not None:
        ev_set = set(clean_sets)
        for cname, pred in profiles.items():
            bad_ev = [e for e in pred if e not in ev_set]
            if bad_ev:
                msg = f"profiles[{cname!r}] references unknown event(s) {bad_ev!r} (known: {event_names!r})"
                raise ValueError(msg)

    log_prior_odds = float(np.log(prior / (1.0 - prior)))
    n_cells = ad.n_obs
    ev_llr: dict[str, np.ndarray] = {}
    ev_n: dict[str, np.ndarray] = {}
    ev_post: dict[str, np.ndarray] = {}
    ev_status: dict[str, np.ndarray] = {}
    total_n = np.zeros(n_cells, dtype=np.int32)

    for ev, rlist in clean_sets.items():
        s_llr = llr_df[rlist].fillna(0.0).to_numpy(dtype=np.float64).sum(axis=1)
        s_n = n_df[rlist].fillna(0).to_numpy(dtype=np.int32).sum(axis=1)
        post = 1.0 / (1.0 + np.exp(-np.clip(s_llr + log_prior_odds, -40.0, 40.0)))
        status = np.full(n_cells, "ambiguous", dtype=object)
        status[post >= posterior_threshold] = "present"
        status[post <= (1.0 - posterior_threshold)] = "absent"
        status[s_n == 0] = "no_data"

        ev_llr[ev] = s_llr
        ev_n[ev] = s_n
        ev_post[ev] = post
        ev_status[ev] = status
        total_n += s_n

    # Build events table (flat-indexed, cell as column).
    ev_data: dict[str, object] = {"cell": ad.obs_names.astype(str)}
    for ev in event_names:
        ev_data[f"llr_{ev}"] = ev_llr[ev].astype(np.float32)
        ev_data[f"post_{ev}"] = ev_post[ev].astype(np.float32)
        ev_data[f"n_{ev}"] = ev_n[ev]
        ev_data[f"status_{ev}"] = pd.Series(ev_status[ev], dtype=pd.StringDtype())
    events_df = pd.DataFrame(ev_data)
    events_df["cell"] = events_df["cell"].astype(pd.StringDtype())

    signatures = [
        ";".join(f"{ev}:{ev_status[ev][i]}" for ev in event_names)
        for i in range(n_cells)
    ]

    if profiles is not None:
        # Specificity-first partial predicate evaluation; ties broken by declaration order.
        ordered_profiles = sorted(
            enumerate(profiles.items()),
            key=lambda item: (-len(item[1][1]), item[0]),
        )
        clone_calls = np.full(n_cells, "unresolved", dtype=object)
        matched = np.zeros(n_cells, dtype=bool)
        for _order, (cname, pred) in ordered_profiles:
            cond = ~matched
            for ev, want in pred.items():
                target_st = "present" if want else "absent"
                cond = cond & (ev_status[ev] == target_st)
            clone_calls[cond] = str(cname)
            matched |= cond
        clone_calls[total_n < min_molecules] = "no_data"
    else:
        clone_calls = np.where(total_n < min_molecules, "no_data", signatures)

    clones_df = pd.DataFrame(
        {
            "cell": pd.Series(ad.obs_names.astype(str), dtype=pd.StringDtype()),
            "total_molecules": total_n,
            "signature": pd.Series(signatures, dtype=pd.StringDtype()),
            "clone": pd.Series(clone_calls, dtype=pd.StringDtype()),
        }
    )

    counts_summary = {str(k): int(v) for k, v in clones_df["clone"].value_counts().items()}
    write_uns_payload(
        ad,
        key_added,
        params={
            "region_sets": {k: list(v) for k, v in clean_sets.items()},
            "profiles": {k: {ek: bool(ev) for ek, ev in v.items()} for k, v in profiles.items()} if profiles is not None else None,
            "regions_key": regions_key,
            "prior": float(prior),
            "posterior_threshold": float(posterior_threshold),
            "min_molecules": int(min_molecules),
        },
        tables={"events": events_df, "clones": clones_df},
        summary={"n_cells": int(n_cells), "clone_counts": counts_summary},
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
    """Predict group splicing shifts from allelic composition and decompose *trans* residuals.

    Evaluates ``s_pred = f * s_alt_ref + (1 - f) * s_ref_ref`` with cell-robust
    ratio standard errors on per-cell phased junction counts built by
    :func:`sclr.bam.count_allelic_junctions`.
    """
    target_ld = ldata.copy() if copy else ldata
    payload, counts_df = read_uns_payload(
        target_ld,
        counts_key,
        modality=None,
        table="cell_counts",
        require=True,
        producer="sclr.bam.count_allelic_junctions",
    )
    pairs_meta: pd.DataFrame | None = payload.get("tables", {}).get("pairs")
    labels = resolve_obs_groups(target_ld, groupby, modality=None)
    ordered_labels = list(dict.fromkeys(labels.dropna().astype(str)))
    valid_labels = set(ordered_labels)

    ref_groups = _normalize_group_list(reference_group, valid_labels, param="reference_group")
    ref_set = set(ref_groups)
    if target_groups is None:
        t_groups = [g for g in ordered_labels if g not in ref_set]
        if not t_groups:
            msg = "no non-reference groups available for `target_groups`"
            raise ValueError(msg)
    else:
        t_groups = _normalize_group_list(target_groups, valid_labels, param="target_groups")

    lbl_map = labels.dropna().astype(str).to_dict()
    df = counts_df.copy()
    df["group"] = df["cell"].astype(str).map(lbl_map)
    df = df.dropna(subset=["group"]).copy()
    df["ref_tot"] = df["ref_inc"].to_numpy(dtype=np.float64) + df["ref_exc"].to_numpy(dtype=np.float64)
    df["alt_tot"] = df["alt_inc"].to_numpy(dtype=np.float64) + df["alt_exc"].to_numpy(dtype=np.float64)
    df["all_inc"] = df["ref_inc"].to_numpy(dtype=np.float64) + df["alt_inc"].to_numpy(dtype=np.float64)
    df["all_tot"] = df["ref_tot"].to_numpy(dtype=np.float64) + df["alt_tot"].to_numpy(dtype=np.float64)

    def _stats_frame(sub: pd.DataFrame) -> dict[str, float]:
        s_all, se_all = _cell_ratio_share(sub["all_inc"].to_numpy(), sub["all_tot"].to_numpy())
        s_alt, se_alt = _cell_ratio_share(sub["alt_inc"].to_numpy(dtype=np.float64), sub["alt_tot"].to_numpy())
        s_ref, se_ref = _cell_ratio_share(sub["ref_inc"].to_numpy(dtype=np.float64), sub["ref_tot"].to_numpy())
        n_all = float(sub["all_tot"].sum())
        n_alt = float(sub["alt_tot"].sum())
        n_ref = float(sub["ref_tot"].sum())
        return {
            "s_all": s_all, "se_all": se_all,
            "s_alt": s_alt, "se_alt": se_alt,
            "s_ref": s_ref, "se_ref": se_ref,
            "n_all": n_all, "n_alt": n_alt, "n_ref": n_ref,
            "f_alt": n_alt / n_all if n_all > 0 else float("nan"),
        }

    pair_to_meta = (
        pairs_meta.set_index("pair_id").to_dict("index")
        if pairs_meta is not None and "pair_id" in pairs_meta.columns
        else {}
    )

    rows: list[dict] = []
    for pid, p_df in df.groupby("pair_id", sort=False):
        ref_sub = p_df[p_df["group"].isin(ref_set)]
        if ref_sub.empty:
            continue
        rs = _stats_frame(ref_sub)
        if (
            rs["n_all"] < min_ref_molecules
            or rs["n_alt"] <= 0
            or rs["n_ref"] <= 0
            or not (ref_baf_range[0] <= rs["f_alt"] <= ref_baf_range[1])
        ):
            continue
        meta = pair_to_meta.get(str(pid), {})
        gene_id = str(meta.get("gene_id", ""))
        chrom = str(meta.get("chrom", ""))
        pos = int(meta["pos"]) if "pos" in meta and pd.notna(meta["pos"]) else -1
        junction = str(meta.get("junction", ""))

        for g in t_groups:
            g_sub = p_df[p_df["group"] == g]
            if g_sub.empty:
                continue
            gs = _stats_frame(g_sub)
            if gs["n_all"] < min_group_molecules:
                continue
            p_imb = float(binomtest(round(gs["n_alt"]), round(gs["n_all"]), rs["f_alt"]).pvalue)
            dev = abs(gs["f_alt"] - 0.5)
            if p_imb < 0.01 and dev >= loh_threshold:
                state = "loh"
            elif p_imb < 0.01 and dev >= imbalance_threshold:
                state = "imbalanced"
            elif dev < imbalance_threshold:
                state = "balanced"
            else:
                state = "undetermined"

            s_pred = gs["f_alt"] * rs["s_alt"] + (1.0 - gs["f_alt"]) * rs["s_ref"]
            d_obs = gs["s_all"] - rs["s_all"]
            d_pred = s_pred - rs["s_all"]

            retained = "alt" if gs["f_alt"] >= 0.5 else "ref"
            if retained == "alt":
                t_res = gs["s_alt"] - rs["s_alt"]
                t_se = float(np.hypot(gs["se_alt"], rs["se_alt"]))
            else:
                t_res = gs["s_ref"] - rs["s_ref"]
                t_se = float(np.hypot(gs["se_ref"], rs["se_ref"]))
            t_z = float(t_res / t_se) if np.isfinite(t_se) and t_se > 0 else float("nan")

            rows.append(
                {
                    "pair_id": str(pid),
                    "gene_id": gene_id,
                    "chrom": chrom,
                    "pos": pos,
                    "junction": junction,
                    "group": g,
                    "allelic_state": state,
                    "p_imbalance": p_imb,
                    "n_ref_group": round(rs["n_all"]),
                    "f_alt_ref": rs["f_alt"],
                    "s_all_ref": rs["s_all"],
                    "s_ref_ref": rs["s_ref"],
                    "s_alt_ref": rs["s_alt"],
                    "n_group": round(gs["n_all"]),
                    "f_alt": gs["f_alt"],
                    "s_obs": gs["s_all"],
                    "se_obs": gs["se_all"],
                    "s_pred": s_pred,
                    "d_obs": d_obs,
                    "d_pred": d_pred,
                    "retained_allele": retained,
                    "trans_residual": t_res,
                    "trans_se": t_se,
                    "trans_z": t_z,
                }
            )

    res_cols = [
        "pair_id", "gene_id", "chrom", "pos", "junction", "group", "allelic_state", "p_imbalance",
        "n_ref_group", "f_alt_ref", "s_all_ref", "s_ref_ref", "s_alt_ref",
        "n_group", "f_alt", "s_obs", "se_obs", "s_pred", "d_obs", "d_pred",
        "retained_allele", "trans_residual", "trans_se", "trans_z",
    ]
    res_df = pd.DataFrame(rows, columns=res_cols)
    for col in ("pair_id", "gene_id", "chrom", "junction", "group", "allelic_state", "retained_allele"):
        res_df[col] = res_df[col].astype(pd.StringDtype())

    def _uncentered_r2(sub: pd.DataFrame) -> tuple[float, int]:
        if sub.empty:
            return float("nan"), 0
        key_col = "gene_id" if (sub["gene_id"] != "").any() else "pair_id"
        best = sub.sort_values("n_group", ascending=False).drop_duplicates([key_col, "group"])
        obs_v = best["d_obs"].to_numpy(dtype=np.float64)
        pred_v = best["d_pred"].to_numpy(dtype=np.float64)
        denom = float(np.sum(obs_v * obs_v))
        if denom <= 0.0:
            return float("nan"), len(best)
        return float(1.0 - np.sum((obs_v - pred_v) ** 2) / denom), len(best)

    r2_loh, n_loh_genes = _uncentered_r2(res_df[res_df["allelic_state"] == "loh"])
    r2_all, n_all_genes = _uncentered_r2(res_df)

    write_uns_payload(
        target_ld,
        key_added,
        params={
            "groupby": groupby,
            "reference_group": list(ref_groups),
            "target_groups": list(t_groups),
            "counts_key": counts_key,
            "min_ref_molecules": int(min_ref_molecules),
            "ref_baf_range": [float(ref_baf_range[0]), float(ref_baf_range[1])],
            "min_group_molecules": int(min_group_molecules),
            "loh_threshold": float(loh_threshold),
            "imbalance_threshold": float(imbalance_threshold),
        },
        tables={"results": res_df},
        summary={
            "n_rows": len(res_df),
            "n_loh_rows": int((res_df["allelic_state"] == "loh").sum()) if len(res_df) else 0,
            "n_loh_gene_groups": int(n_loh_genes),
            "r2_loh": r2_loh,
            "n_all_gene_groups": int(n_all_genes),
            "r2_all": r2_all,
        },
    )
    return target_ld if copy else None
