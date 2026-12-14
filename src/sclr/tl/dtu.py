"""Differential transcript usage across cell groups.

Four statistical models share one interface (:func:`dtu`):

- ``"chi2"`` — Pearson χ² on the group-pooled count table (fast, no
  cell-level over-dispersion). With ``strata=`` it switches to the
  within-stratum (Mantel–Haenszel / CMH) χ² calibrated by within-stratum
  label permutation, separating clone- or donor-driven usage from
  condition-driven usage.
- ``"beta_binomial"`` — per-transcript Beta-Binomial likelihood ratio
  test (2 df each), combined per gene via the Cauchy combination test
  (ACAT) for ``K ≥ 3`` active isoforms and tested once for ``K = 2``.
- ``"dirichlet_multinomial"`` — joint Dirichlet-Multinomial LRT (SCOTCH,
  2024) modelling cell-to-cell over-dispersion directly across all
  isoforms of a gene.
- ``"pseudobulk_glm"`` — per-sample pseudobulk Quasi-Binomial deviance
  F-test, estimating biological replicate over-dispersion directly
  without Hauck–Donner separation collapse.
"""

from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData
from scipy.stats import chi2, chi2_contingency
from scipy.stats import f as f_dist

from sclr._resolvers import (
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    resolve_group_pairs,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._models import bb_lrt_pooled_vs_split, dm_lrt_pooled_vs_split
from sclr._stats._testing import (
    apply_bh_per_pair,
    cauchy_combine_p,
    run_chunks,
    stratified_chi2,
    stratified_delta,
    stratified_design,
    stratified_permutation_p,
)
from sclr._stats._usage import group_sum_matrix
from sclr.pp._mudata_utils import safe_copy

__all__ = ["dtu"]

DTUMethod = Literal[
    "chi2", "beta_binomial", "dirichlet_multinomial", "pseudobulk_glm"
]
_METHODS: tuple[DTUMethod, ...] = (
    "chi2", "beta_binomial", "dirichlet_multinomial", "pseudobulk_glm",
)
# Models whose likelihood assumes integer read counts.
_COUNT_METHODS = frozenset({"beta_binomial", "dirichlet_multinomial", "pseudobulk_glm"})

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_BASE_COLS = ["statistic", "p_value", "p_adj", "effect_size", "n_transcripts"]
_DM_EXTRA_COLS = ["p_transcript_min", "n_active_isoforms"]
_COUNT_EXTRA_COLS = ["n_transcripts_tested"]
_STRATA_EXTRA_COLS = ["n_strata", "n_cells"]

_RESULT_DTYPES: dict[str, str] = {
    "statistic": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "effect_size": "float64",
    "n_transcripts": "int64",
    "p_transcript_min": "float64",
    "n_active_isoforms": "int64",
    "n_transcripts_tested": "int64",
    "n_strata": "int64",
    "n_cells": "int64",
}

_RARE_ISOFORM_SHARE = 0.05
_MIN_READS_PER_GROUP = 20


def _empty_dtu_frame(cols: list[str]) -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in cols}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[cols]


def _dtu_csc_worker(
    items: list[tuple[str, np.ndarray]],
    X_sub: sp.csc_matrix,
    method: str,
    pairs: list[tuple[str, str]],
    masks: dict[str, np.ndarray],
) -> list[dict]:
    """Run BB or DM DTU on one chunk of genes using a compact column-local CSC."""
    out: list[dict] = []
    for gene, local_idx in items:
        sub = X_sub[:, local_idx]
        nz_rows = np.unique(sub.indices)
        if nz_rows.size == 0:
            continue
        gene_counts = sub[nz_rows].toarray().astype(np.float64, copy=False)
        for g_a, g_b in pairs:
            ma = masks[g_a][nz_rows]
            mb = masks[g_b][nz_rows]
            if not ma.any() or not mb.any():
                continue
            if method == "beta_binomial":
                row = _dtu_beta_binomial(gene_counts, ma, mb)
            else:
                row = _dtu_dirichlet_multinomial(gene_counts, ma, mb)
            if row is None:
                continue
            row.update(
                gene_id=gene, group_a=g_a, group_b=g_b,
                n_transcripts=len(local_idx),
            )
            out.append(row)
    return out


def dtu(  # noqa: PLR0913
    ldata: LongData,
    groupby: str,
    *,
    method: DTUMethod = "chi2",
    reference: str | None = None,
    sample: str | None = None,
    strata: str | None = None,
    layer: str | None = None,
    min_gene_total: int = 20,
    min_isoforms_per_gene: int = 2,
    allow_fractional_counts: bool = False,
    n_permutations: int = 1000,
    random_state: int | np.random.Generator | None = 0,
    n_jobs: int = 1,
    key_added: str = "dtu",
    copy: bool = False,
) -> LongData | None:
    """Test each gene for differential transcript usage between groups.

    Parameters
    ----------
    ldata
        Container with ``mod['transcript']`` (bearing ``var['gene_id']``)
        and ``mod['gene']``.
    groupby
        Column of ``ldata.mod['gene'].obs`` with the cell group labels.
    method
        ``"chi2"``, ``"beta_binomial"``, ``"dirichlet_multinomial"`` or
        ``"pseudobulk_glm"``.
    reference
        When given, test ``(reference, g)`` for every other group ``g``;
        otherwise every unordered pair ``(g_a, g_b)``.
    sample
        Column of ``ldata.mod['gene'].obs`` naming biological replicates,
        required by ``method="pseudobulk_glm"``.
    strata
        Column of ``ldata.mod['gene'].obs`` naming strata to condition on
        (clones, donors, batches). Requires ``method="chi2"``. Each gene
        is scored by the Mantel–Haenszel χ² across strata and calibrated by
        permuting ``groupby`` within every stratum ``n_permutations`` times;
        cells with a missing stratum label are dropped.
    layer
        Transcript count layer; ``None`` reads ``.X``.
    min_gene_total
        Minimum total reads across the gene (across all cells, or across
        cells in the pair when ``strata`` is set) for it to be tested.
    min_isoforms_per_gene
        Minimum annotated transcripts a gene needs to be tested (``>= 2``).
    allow_fractional_counts
        Count models (``beta_binomial``, ``dirichlet_multinomial``,
        ``pseudobulk_glm``) reject non-integer layers by default so
        normalised/proportion matrices cannot slip in silently; set
        ``True`` for fractional EM counts (oarfish, lr_kallisto).
        ``"chi2"`` still rejects negative, NaN, and infinite entries.
    n_permutations
        Within-stratum label permutations when ``strata`` is set.
    random_state
        Seed or ``numpy.random.Generator`` for the permutation null.
    n_jobs
        Parallel workers (joblib processes) across genes for the heavy
        methods, or across permutations when ``strata`` is set. Must be
        non-zero; negative values follow joblib conventions (``-1`` uses
        all CPUs).
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH per pair), ``effect_size``
    (largest signed Δπ = π_b − π_a; ties break toward the first
    transcript) and ``n_transcripts``. ``dirichlet_multinomial`` adds
    ``p_transcript_min`` and ``n_active_isoforms``; ``beta_binomial``
    and ``pseudobulk_glm`` add ``n_transcripts_tested``. With ``strata``,
    ``effect_size`` is the within-stratum weighted Δπ (stratum weight
    n_a·n_b / n, Mantel–Haenszel) and ``n_strata`` / ``n_cells`` count the
    strata where both groups carry the gene and their cells with molecules;
    a gene no stratum carries in both groups has ``n_strata`` 0, statistic
    0, P 1 and no ``effect_size``.
    """
    if method not in _METHODS:
        msg = f"method={method!r}; expected one of {list(_METHODS)}"
        raise ValueError(msg)
    if method == "pseudobulk_glm" and sample is None:
        msg = (
            "method='pseudobulk_glm' needs sample= naming biological "
            "replicates; one pseudobulk per group is a saturated model"
        )
        raise ValueError(msg)
    if strata is not None and method != "chi2":
        msg = (
            "strata= needs method='chi2': the within-stratum permutation calibrates the test, "
            "and χ² is the statistic cheap enough to recompute for every permutation"
        )
        raise ValueError(msg)
    if min_gene_total < 0:
        msg = f"min_gene_total must be >= 0; got {min_gene_total!r}"
        raise ValueError(msg)
    if min_isoforms_per_gene < 2:
        msg = f"min_isoforms_per_gene must be >= 2; got {min_isoforms_per_gene!r}"
        raise ValueError(msg)
    if n_permutations < 0:
        msg = f"n_permutations must be >= 0; got {n_permutations!r}"
        raise ValueError(msg)
    if n_jobs == 0:
        msg = "n_jobs must be non-zero."
        raise ValueError(msg)

    gene_modality(ldata)
    tx_ad = ldata.require("transcript")
    groups = resolve_group_labels(ldata, groupby, modality="transcript")
    group_labels = sorted(pd.unique(groups).tolist())
    pairs = resolve_group_pairs(group_labels, reference=reference)
    sample_labels = (
        resolve_group_labels(ldata, sample, modality="transcript")
        if method == "pseudobulk_glm" else None
    )
    strata_series = (
        resolve_obs_groups(ldata, strata, modality="transcript")
        if strata is not None else None
    )
    gene_to_idx = resolve_gene_groups(tx_ad)

    X = resolve_counts_matrix(
        tx_ad, layer,
        require_nonnegative_int=method in _COUNT_METHODS or strata is not None,
        allow_fractional=allow_fractional_counts or strata is not None,
        sparse=True,
    )
    col_total = np.asarray(X.sum(axis=0)).ravel()
    gene_items = [
        (gene, idx) for gene, idx in gene_to_idx.items()
        if len(idx) >= min_isoforms_per_gene
        and col_total[idx].sum() >= min_gene_total
    ]

    if strata is not None:
        rows = _dtu_stratified(
            X, gene_items, pairs, groups, strata_series,
            min_gene_total, n_permutations, np.random.default_rng(random_state), n_jobs,
        )
    elif method == "chi2":
        group_sums = group_sum_matrix(X, groups, group_labels)
        g_pos = {g: i for i, g in enumerate(group_labels)}
        chi2_df = _chi2_vectorized_pairs(group_sums, g_pos, gene_items, pairs, min_reads=0.0)
        rows = None
    elif method == "pseudobulk_glm":
        rows = _run_pseudobulk_glm(X, gene_items, pairs, groups, sample_labels)
    else:
        masks = {g: groups == g for g in group_labels}
        X_csc = X.tocsc()
        if n_jobs != 1 and len(gene_items) > 1:
            import os

            n_workers = n_jobs if n_jobs > 0 else max(1, (os.cpu_count() or 1) + 1 + n_jobs)
            n_chunks = min(n_workers * 4, len(gene_items))
            bounds = np.linspace(0, len(gene_items), n_chunks + 1).astype(int)
            tasks = []
            for a, b in itertools.pairwise(bounds):
                if b <= a:
                    continue
                chunk = gene_items[a:b]
                chunk_cols = np.concatenate([idx for _, idx in chunk])
                local_items: list[tuple[str, np.ndarray]] = []
                off = 0
                for gene, idx in chunk:
                    k = len(idx)
                    local_items.append((gene, np.arange(off, off + k, dtype=np.int64)))
                    off += k
                tasks.append((local_items, X_csc[:, chunk_cols]))
            parts = run_chunks(_dtu_csc_worker, tasks, n_jobs, method, pairs, masks)
            rows = [row for part in parts for row in part]
        else:
            rows = _dtu_csc_worker(gene_items, X_csc, method, pairs, masks)

    cols = list(_BASE_COLS)
    if strata is not None:
        cols += _STRATA_EXTRA_COLS
    elif method == "dirichlet_multinomial":
        cols += _DM_EXTRA_COLS
    elif method in ("beta_binomial", "pseudobulk_glm"):
        cols += _COUNT_EXTRA_COLS

    if method == "chi2" and strata is None:
        if not chi2_df.empty:
            df = apply_bh_per_pair(chi2_df, p_col="p_value").set_index(_INDEX_COLS)[cols]
        else:
            df = _empty_dtu_frame(cols)
    elif rows:
        df = pd.DataFrame(rows)
        df = apply_bh_per_pair(df, p_col="p_value").set_index(_INDEX_COLS)[cols]
    else:
        df = _empty_dtu_frame(cols)

    if copy:
        ldata = safe_copy(ldata)
    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "sample": sample,
            "strata": strata,
            "layer": layer,
            "min_gene_total": min_gene_total,
            "min_isoforms_per_gene": min_isoforms_per_gene,
            "allow_fractional_counts": allow_fractional_counts,
            **({"n_permutations": n_permutations} if strata is not None else {}),
        },
        tables={"results": df},
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# method: chi2 (pooled counts)
# ---------------------------------------------------------------------------


def _most_shifted(delta: np.ndarray) -> int:
    """Index of the transcript with the largest |Δπ| (ties break to the lowest index).

    Two-isoform genes have Δπ = [−d, +d] up to float64 rounding, so a tiny
    tolerance keeps the sign consistent instead of letting 1 ULP flip it.
    """
    mag = np.abs(delta)
    return int(np.flatnonzero(mag >= mag.max() - 1e-12)[0])


def _chi2_from_totals(counts_a: np.ndarray, counts_b: np.ndarray) -> dict | None:
    """Pearson χ² on the 2 × K_active pooled count table for one gene pair."""
    counts_a = np.asarray(counts_a, dtype=np.float64)
    counts_b = np.asarray(counts_b, dtype=np.float64)
    row = np.array([counts_a.sum(), counts_b.sum()], dtype=np.float64)
    if (row <= 0.0).any():
        return None
    col = counts_a + counts_b
    nz = col > 0.0
    n_active = int(nz.sum())
    if n_active < 2:
        return None
    table = np.vstack([counts_a[nz], counts_b[nz]])
    stat, pval, _, _ = chi2_contingency(table, correction=False)
    delta = counts_b / row[1] - counts_a / row[0]
    top_idx = _most_shifted(delta)
    return {
        "statistic": float(stat),
        "p_value": float(pval),
        "effect_size": float(delta[top_idx]),
        "top_idx": top_idx,
        "n_active": n_active,
    }


def _chi2_vectorized_pairs(
    group_sums: np.ndarray,
    g_pos: dict[str, int],
    gene_items: list[tuple[str, np.ndarray]],
    pairs: list[tuple[str, str]],
    *,
    min_reads: float = 0.0,
) -> pd.DataFrame:
    """Vectorised 2 × K_active Pearson χ² across all genes for every ``(g_a, g_b)`` pair.

    Mathematically identical to calling :func:`_chi2_from_totals` on every
    ``(gene, pair)``, using ``numpy.add.reduceat`` over flat concatenated gene
    segments (~100× faster than per-gene ``chi2_contingency`` loops).
    """
    if not gene_items or not pairs:
        return pd.DataFrame()
    gene_names = np.array([g for g, _ in gene_items], dtype=object)
    sizes = np.array([len(idx) for _, idx in gene_items], dtype=np.intp)
    seg_start = np.zeros(sizes.size, dtype=np.intp)
    seg_start[1:] = np.cumsum(sizes[:-1])
    tx_cols = np.concatenate([idx for _, idx in gene_items]).astype(np.intp)

    frames: list[pd.DataFrame] = []
    for g_a, g_b in pairs:
        ba = group_sums[g_pos[g_a], tx_cols]
        bb = group_sums[g_pos[g_b], tx_cols]
        n_a = np.add.reduceat(ba, seg_start)
        n_b = np.add.reduceat(bb, seg_start)
        both_nz = (ba + bb) > 0.0
        k_nz = np.add.reduceat(both_nz.astype(np.intp), seg_start)
        ok = (n_a >= min_reads) & (n_b >= min_reads) & (n_a > 0.0) & (n_b > 0.0) & (k_nz >= 2)
        if not ok.any():
            continue

        col_ok = np.repeat(ok, sizes) & both_nz
        ba_k = ba[col_ok]
        bb_k = bb[col_ok]
        cols_k = tx_cols[col_ok]
        seg_len_k = k_nz[ok]
        seg_start_k = np.zeros(seg_len_k.size, dtype=np.intp)
        seg_start_k[1:] = np.cumsum(seg_len_k[:-1])
        n_a_k = n_a[ok]
        n_b_k = n_b[ok]

        col_sum = ba_k + bb_k
        na_rep = np.repeat(n_a_k, seg_len_k)
        nb_rep = np.repeat(n_b_k, seg_len_k)
        tot_rep = na_rep + nb_rep
        ea = col_sum * na_rep / tot_rep
        eb = col_sum * nb_rep / tot_rep
        stat = np.add.reduceat((ba_k - ea) ** 2 / ea + (bb_k - eb) ** 2 / eb, seg_start_k)
        pval = chi2.sf(stat, df=seg_len_k - 1)

        delta_k = bb_k / nb_rep - ba_k / na_rep
        mag = np.abs(delta_k)
        seg_max = np.maximum.reduceat(mag, seg_start_k)
        is_tie = mag >= np.repeat(seg_max, seg_len_k) - 1e-12
        pos_arr = np.where(is_tie, np.arange(delta_k.size, dtype=np.intp), delta_k.size)
        win_flat = np.minimum.reduceat(pos_arr, seg_start_k)

        frames.append(pd.DataFrame({
            "gene_id": gene_names[ok],
            "group_a": g_a,
            "group_b": g_b,
            "statistic": stat,
            "p_value": pval,
            "effect_size": delta_k[win_flat],
            "n_transcripts": sizes[ok].astype(np.int64),
            "n_active": seg_len_k.astype(np.int64),
            "top_col": cols_k[win_flat].astype(np.int64),
            "n_reads_a": n_a_k,
            "n_reads_b": n_b_k,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# method: chi2 with strata= (within-stratum CMH χ² + permutation null)
# ---------------------------------------------------------------------------


def _dtu_stratified(
    X: sp.csr_matrix,
    gene_items: list[tuple[str, np.ndarray]],
    pairs: list[tuple[str, str]],
    groups: np.ndarray,
    stratum_series: pd.Series,
    min_gene_total: int,
    n_permutations: int,
    rng: np.random.Generator,
    n_jobs: int,
) -> list[dict]:
    """Within-stratum CMH χ² with within-stratum permutation p-values, across pairs."""
    if not gene_items:
        return []
    genes = np.array([gene for gene, _ in gene_items])
    n_tx = np.array([len(idx) for _, idx in gene_items])
    gene_of_tx = np.repeat(np.arange(len(genes)), n_tx)
    counts = X[:, np.concatenate([idx for _, idx in gene_items])]
    has_stratum = stratum_series.notna().to_numpy()
    stratum = stratum_series.astype(str).to_numpy()
    frames: list[pd.DataFrame] = []

    for g_a, g_b in pairs:
        cells = np.flatnonzero(has_stratum & ((groups == g_a) | (groups == g_b)))
        if cells.size == 0:
            continue
        is_b = groups[cells] == g_b
        codes_all, n_str = pd.factorize(stratum[cells], sort=False)
        n_s = np.bincount(codes_all, minlength=len(n_str))
        b_s = np.bincount(codes_all, weights=is_b.astype(np.int64), minlength=len(n_str))
        mixed = (b_s > 0) & (b_s < n_s)
        keep_cells = mixed[codes_all]
        cells, is_b = cells[keep_cells], is_b[keep_cells]
        if cells.size == 0:
            continue
        codes = pd.factorize(stratum[cells])[0]
        in_pair = counts[cells]
        per_tx = np.asarray(in_pair.sum(axis=0)).ravel()
        tested = (
            (np.bincount(gene_of_tx, per_tx) >= min_gene_total)
            & (np.bincount(gene_of_tx, per_tx > 0) >= 2)
        )
        if not tested.any():
            continue
        design = stratified_design(
            in_pair[:, tested[gene_of_tx]],
            np.repeat(np.arange(int(tested.sum())), n_tx[tested]),
            codes,
        )
        stat = stratified_chi2(is_b[None, :], design)[:, 0]
        delta, n_strata, n_cells = stratified_delta(is_b, design)
        effect = [
            float(d[_most_shifted(d)]) if n > 0 else np.nan
            for d, n in zip(np.split(delta, design.tx_starts[1:]), n_strata, strict=True)
        ]
        p = stratified_permutation_p(
            stratified_chi2, design, stat, codes, is_b,
            n_perms=n_permutations, rng=rng, n_jobs=n_jobs,
        )
        frames.append(pd.DataFrame({
            "gene_id": genes[tested], "group_a": g_a, "group_b": g_b,
            "statistic": stat, "p_value": p, "effect_size": effect,
            "n_transcripts": n_tx[tested], "n_strata": n_strata, "n_cells": n_cells,
        }))
    if not frames:
        return []
    return pd.concat(frames, ignore_index=True).to_dict("records")


# ---------------------------------------------------------------------------
# method: beta_binomial (per-transcript 2-df LRT, ACAT combined for K >= 3)
# ---------------------------------------------------------------------------


def _dtu_beta_binomial(
    gene_counts: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> dict | None:
    """Beta-Binomial LRT per active non-constitutive transcript.

    For ``K_active == 2`` transcripts the two 1-vs-rest tests are symmetric,
    so only the first is fitted (exact 2-df χ²). For ``K_active >= 3``,
    correlated per-transcript p-values are combined via the Cauchy
    combination test (ACAT).
    """
    counts_a = gene_counts[mask_a]
    counts_b = gene_counts[mask_b]
    totals_a = counts_a.sum(axis=1)
    totals_b = counts_b.sum(axis=1)
    sum_a = counts_a.sum(axis=0)
    sum_b = counts_b.sum(axis=0)
    tot_a, tot_b = float(sum_a.sum()), float(sum_b.sum())
    if tot_a <= 0.0 or tot_b <= 0.0:
        return None
    col_sum = sum_a + sum_b
    active = np.flatnonzero((col_sum > 0.0) & (col_sum < tot_a + tot_b))
    if active.size < 2:
        return None

    to_test = active[:1] if active.size == 2 else active
    stats: list[float] = []
    pvals: list[float] = []
    for j in to_test:
        stat = bb_lrt_pooled_vs_split(
            counts_a[:, j], totals_a, counts_b[:, j], totals_b,
        )
        if stat is not None:
            stats.append(float(stat))
            pvals.append(float(chi2.sf(stat, df=2)))

    if not stats:
        return None

    p_gene = pvals[0] if len(pvals) == 1 else cauchy_combine_p(pvals)
    stat_out = stats[0] if len(stats) == 1 else max(stats)
    delta = sum_b / tot_b - sum_a / tot_a
    return {
        "statistic": float(stat_out),
        "p_value": float(p_gene),
        "effect_size": float(delta[_most_shifted(delta)]),
        "n_transcripts_tested": len(stats),
    }


# ---------------------------------------------------------------------------
# method: dirichlet_multinomial (SCOTCH joint DM LRT)
# ---------------------------------------------------------------------------


def _dtu_dirichlet_multinomial(
    gene_counts: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    *,
    min_reads: float = _MIN_READS_PER_GROUP,
    compute_per_feature_p: bool = True,
) -> dict | None:
    """SCOTCH Dirichlet-Multinomial LRT on one gene pair.

    Pre-processing matches ``WGLab/SCOTCH/R/DTU.R`` (``LRT_test``):

    1. Drop cells with zero reads in the gene; require at least
       ``min_reads`` reads in each group.
    2. Keep transcripts with ≥ 5 % share in at least one group; pool the
       remaining non-zero transcripts into one ``other`` column. Need ≥ 2
       columns after pooling.
    3. Fit DM to A, B, and pooled A+B; ``2 (ll_a + ll_b − ll_0) ~ χ²(K_post)``.
    4. When ``compute_per_feature_p`` is True and ``K_post > 2``, run
       one-vs-rest 2-column DM LRTs (2 df) for each kept transcript,
       recording the Bonferroni-adjusted minimum as ``p_transcript_min``.
    """
    counts_a_full = np.asarray(gene_counts[mask_a], dtype=np.float64)
    counts_b_full = np.asarray(gene_counts[mask_b], dtype=np.float64)
    counts_a_full = counts_a_full[counts_a_full.sum(axis=1) > 0]
    counts_b_full = counts_b_full[counts_b_full.sum(axis=1) > 0]
    sum_a = counts_a_full.sum(axis=0)
    sum_b = counts_b_full.sum(axis=0)
    tot_a, tot_b = float(sum_a.sum()), float(sum_b.sum())
    if tot_a < min_reads or tot_b < min_reads:
        return None

    share_a = sum_a / tot_a
    share_b = sum_b / tot_b
    keep = (share_a >= _RARE_ISOFORM_SHARE) | (share_b >= _RARE_ISOFORM_SHARE)
    kept_cols = np.flatnonzero(keep)
    n_kept = int(kept_cols.size)
    has_other = bool((~keep).any() and (sum_a[~keep].sum() + sum_b[~keep].sum()) > 0.0)
    if n_kept + int(has_other) < 2:
        return None

    if has_other:
        counts_a = np.column_stack([counts_a_full[:, kept_cols], counts_a_full[:, ~keep].sum(axis=1)])
        counts_b = np.column_stack([counts_b_full[:, kept_cols], counts_b_full[:, ~keep].sum(axis=1)])
    else:
        counts_a = counts_a_full[:, kept_cols]
        counts_b = counts_b_full[:, kept_cols]
    K_post = counts_a.shape[1]

    res = dm_lrt_pooled_vs_split(counts_a, counts_b)
    if res is None:
        return None
    stat_gene = res["statistic"]
    p_gene = float(res["p_value"])

    delta = (res["pi_b"] - res["pi_a"])[:n_kept]
    win = _most_shifted(delta) if delta.size else 0
    effect = float(delta[win]) if delta.size else 0.0
    top_idx = int(kept_cols[win]) if delta.size else 0

    if not compute_per_feature_p:
        p_transcript_min = float("nan")
    else:
        p_transcript: list[float] = []
        if K_post > 2:
            for k in range(n_kept):
                others = np.ones(K_post, dtype=bool)
                others[k] = False
                res_k = dm_lrt_pooled_vs_split(
                    np.column_stack([counts_a[:, k], counts_a[:, others].sum(axis=1)]),
                    np.column_stack([counts_b[:, k], counts_b[:, others].sum(axis=1)]),
                )
                p_transcript.append(
                    float("nan") if res_k is None else float(res_k["p_value"])
                )
        else:
            p_transcript = [p_gene]

        finite_pt = [p for p in p_transcript if not np.isnan(p)]
        p_transcript_min = float(min(finite_pt)) if finite_pt else float("nan")
        n_tests = len(p_transcript)
        if n_tests > 1 and not np.isnan(p_transcript_min):
            p_transcript_min = min(p_transcript_min * n_tests, 1.0)

    return {
        "statistic": float(stat_gene),
        "p_value": p_gene,
        "effect_size": effect,
        "p_transcript_min": p_transcript_min,
        "n_active_isoforms": n_kept,
        "top_idx": top_idx,
        "n_active": int(K_post),
    }


# ---------------------------------------------------------------------------
# method: pseudobulk_glm (per-sample Quasi-Binomial deviance F-test)
# ---------------------------------------------------------------------------


def _run_pseudobulk_glm(
    X: sp.csr_matrix,
    gene_items: list[tuple[str, np.ndarray]],
    pairs: list[tuple[str, str]],
    groups: np.ndarray,
    sample_labels: np.ndarray,
) -> list[dict]:
    """Pre-aggregate all (group, sample) pseudobulks once in O(nnz), then test each gene pair."""
    n_obs = X.shape[0]
    gs_pairs = list(zip(groups.tolist(), sample_labels.tolist(), strict=True))
    unique_gs: dict[tuple[str, str], int] = {}
    codes = np.empty(n_obs, dtype=np.int64)
    for i, key in enumerate(gs_pairs):
        code = unique_gs.get(key)
        if code is None:
            code = len(unique_gs)
            unique_gs[key] = code
        codes[i] = code
    n_gs = len(unique_gs)
    ind = sp.csr_matrix(
        (np.ones(n_obs, dtype=np.float64), (codes, np.arange(n_obs))),
        shape=(n_gs, n_obs),
    )
    pb_all = (ind @ X).toarray().astype(np.float64, copy=False)
    rows_by_group: dict[str, np.ndarray] = {}
    for (g, _s), r in unique_gs.items():
        rows_by_group.setdefault(g, []).append(r)
    group_rows = {g: np.asarray(rs, dtype=np.int64) for g, rs in rows_by_group.items()}

    out: list[dict] = []
    for gene, idx in gene_items:
        for g_a, g_b in pairs:
            ra = group_rows.get(g_a)
            rb = group_rows.get(g_b)
            if ra is None or rb is None:
                continue
            pb_a = pb_all[np.ix_(ra, idx)]
            pb_b = pb_all[np.ix_(rb, idx)]
            row = _dtu_pseudobulk_qb(pb_a, pb_b)
            if row is None:
                continue
            row.update(gene_id=gene, group_a=g_a, group_b=g_b, n_transcripts=len(idx))
            out.append(row)
    return out


def _binom_deviance_drop(ya: float, na: float, yb: float, nb: float) -> float:
    """Exact 2 × (ll_split - ll_pooled) for a 2-group Binomial model (zero-safe)."""
    n0 = na + nb
    y0 = ya + yb
    p0 = y0 / n0
    if p0 <= 0.0 or p0 >= 1.0:
        return 0.0
    dev = 0.0
    for y, n in ((ya, na), (yb, nb)):
        p = y / n
        if y > 0.0:
            dev += y * np.log(p / p0)
        if n - y > 0.0:
            dev += (n - y) * np.log((1.0 - p) / (1.0 - p0))
    return max(0.0, 2.0 * dev)


def _dtu_pseudobulk_qb(pb_a: np.ndarray, pb_b: np.ndarray) -> dict | None:
    """Quasi-Binomial deviance F-test across biological replicate pseudobulks.

    Estimates replicate over-dispersion ``phi = max(1, pearson_chi2 / df_res)``
    per transcript and tests the exact Binomial deviance drop against
    ``F(1, n_a + n_b - 2)``. Immune to Hauck–Donner separation collapse and
    handles K = 2 without double-counting (ACAT for K >= 3).
    """
    totals_a = pb_a.sum(axis=1)
    totals_b = pb_b.sum(axis=1)
    pb_a, totals_a = pb_a[totals_a > 0.0], totals_a[totals_a > 0.0]
    pb_b, totals_b = pb_b[totals_b > 0.0], totals_b[totals_b > 0.0]
    n_a, n_b = totals_a.size, totals_b.size
    if n_a < 2 or n_b < 2:
        return None
    df_res = n_a + n_b - 2
    sum_a = pb_a.sum(axis=0)
    sum_b = pb_b.sum(axis=0)
    tot_a, tot_b = float(totals_a.sum()), float(totals_b.sum())
    col_sum = sum_a + sum_b
    active = np.flatnonzero((col_sum > 0.0) & (col_sum < tot_a + tot_b))
    if active.size < 2:
        return None

    to_test = active[:1] if active.size == 2 else active
    f_stats: list[float] = []
    pvals: list[float] = []
    for j in to_test:
        ya, yb = float(sum_a[j]), float(sum_b[j])
        dev_drop = _binom_deviance_drop(ya, tot_a, yb, tot_b)
        pa, pb = ya / tot_a, yb / tot_b
        pearson = 0.0
        if 0.0 < pa < 1.0:
            mu_a = totals_a * pa
            pearson += float(np.sum((pb_a[:, j] - mu_a) ** 2 / (mu_a * (1.0 - pa))))
        if 0.0 < pb < 1.0:
            mu_b = totals_b * pb
            pearson += float(np.sum((pb_b[:, j] - mu_b) ** 2 / (mu_b * (1.0 - pb))))
        phi = max(1.0, pearson / df_res)
        f_val = dev_drop / phi
        f_stats.append(float(f_val))
        pvals.append(float(f_dist.sf(f_val, 1, df_res)))

    if not f_stats:
        return None
    p_gene = pvals[0] if len(pvals) == 1 else cauchy_combine_p(pvals)
    stat_out = f_stats[0] if len(f_stats) == 1 else max(f_stats)
    delta = sum_b / tot_b - sum_a / tot_a
    return {
        "statistic": float(stat_out),
        "p_value": float(p_gene),
        "effect_size": float(delta[_most_shifted(delta)]),
        "n_transcripts_tested": len(f_stats),
    }
