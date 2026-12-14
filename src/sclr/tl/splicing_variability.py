"""Per-gene over-dispersion of isoform composition.

For every (gene, group) a likelihood-ratio test compares a Multinomial
composition against a Dirichlet-Multinomial one; the per-group calls
are then aggregated into one of four classes per gene.
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._association import label_order
from sclr._stats._models import dm_lrt_overdispersion
from sclr._stats._testing import bh_fdr, run_chunks
from sclr._stats._usage import gene_passes_coordination_filter
from sclr.pp._mudata_utils import safe_copy

__all__ = ["splicing_variability"]

CLASSES = ("overdispersed_global", "overdispersed_contextual", "sampling_like", "untestable")
_PER_COLS = [
    "feature_id", "group", "rho", "statistic", "p_value", "p_adj",
    "n_cells", "n_active_transcripts", "converged", "significant",
]
_PER_DTYPES = {
    "rho": float, "statistic": float, "p_value": float, "n_cells": int,
    "n_active_transcripts": int, "converged": bool,
}


def _sv_chunk_worker(
    items: list[tuple[str, np.ndarray]],
    X_sub: sp.csc_matrix,
    group_codes: np.ndarray,
    group_names: list[str],
    min_total_count: float,
    min_cells_per_group: int,
) -> list[tuple]:
    """Fit per-(gene, group) DM overdispersion on a compact column-local CSC chunk."""
    n_obs = X_sub.shape[0]
    out: list[tuple] = []
    for gene_id, local_idx in items:
        sub = X_sub[:, local_idx]
        if sub.nnz == 0:
            continue
        row_tot = np.bincount(sub.indices, weights=sub.data, minlength=n_obs)
        cov = np.flatnonzero((row_tot >= min_total_count) & (row_tot > 0.0) & (group_codes >= 0))
        if cov.size < min_cells_per_group:
            continue
        g_cov = group_codes[cov]
        counts_cov = sub[cov].toarray().astype(np.float64, copy=False)
        for g_code, g_name in enumerate(group_names):
            in_g = g_cov == g_code
            if int(in_g.sum()) < min_cells_per_group:
                continue
            res = dm_lrt_overdispersion(counts_cov[in_g], min_cells=min_cells_per_group)
            if res is not None:
                out.append((
                    gene_id, g_name, res["rho"], res["statistic"], res["p_value"],
                    res["n_cells"], res["n_active_transcripts"], res["converged"],
                ))
    return out


def splicing_variability(  # noqa: PLR0913
    ldata: LongData,
    groupby: str,
    *,
    counts_layer: str | None = None,
    allow_fractional_counts: bool = False,
    min_total_count: float = 3,
    min_cells_per_group: int = 10,
    fdr_threshold: float = 0.05,
    coordination_filter: bool = True,
    n_jobs: int = 1,
    key_added: str = "splicing_variability",
    copy: bool = False,
) -> LongData | None:
    """Test each gene for within-cluster splicing overdispersion.

    Parameters
    ----------
    ldata
        Container with ``mod['transcript']`` (bearing ``var['gene_id']``)
        and ``mod['gene']``.
    groupby
        Per-cell cluster column; each group is fitted independently.
    counts_layer
        Raw transcript count layer; ``None`` reads ``.X``.
    allow_fractional_counts
        Accept fractional EM counts (oarfish, lr_kallisto).
    min_total_count
        Minimum reads a cell needs in a gene to enter that gene's fit.
    min_cells_per_group
        Minimum covered cells in a group for the gene to be fitted (``>= 2``).
    fdr_threshold
        BH-adjusted p-value cutoff marking significant overdispersion.
    coordination_filter
        Restrict to genes passing :func:`gene_passes_coordination_filter`
        (≥ 2 isoforms, expressed in ≥ 50 cells, multi-isoform in ≥ 20).
    n_jobs
        Parallel workers (joblib processes) across gene chunks.
    key_added
        Key under ``mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the modified copy. Writes ``mod['gene'].uns[key_added]``
    with tables ``per_feature_group`` (one row per ``(feature_id, group)``)
    and ``feature_classification`` (indexed by ``feature_id`` with
    ``classification``, ``rho_mean``, ``rho_max``, ``n_sig_groups``,
    ``n_converged_groups``, ``score``).
    """
    if not np.isfinite(min_total_count) or min_total_count < 0.0:
        msg = f"min_total_count must be finite and >= 0; got {min_total_count!r}"
        raise ValueError(msg)
    if min_cells_per_group < 2:
        msg = f"min_cells_per_group must be >= 2; got {min_cells_per_group!r}"
        raise ValueError(msg)
    if not np.isfinite(fdr_threshold) or not (0.0 < fdr_threshold <= 1.0):
        msg = f"fdr_threshold must be in (0, 1]; got {fdr_threshold!r}"
        raise ValueError(msg)
    if n_jobs == 0:
        msg = "n_jobs must be non-zero."
        raise ValueError(msg)

    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_obs_groups(ldata, groupby, modality="transcript")
    groups = label_order(labels)
    if not groups:
        msg = f"no non-NaN labels in column {groupby!r}."
        raise ValueError(msg)

    valid_lab = labels.notna().to_numpy()
    group_codes = np.full(tx_ad.n_obs, -1, dtype=np.int64)
    vpos = np.flatnonzero(valid_lab)
    vals = labels.iloc[vpos].astype(str).to_numpy()
    g_to_code = {g: i for i, g in enumerate(groups)}
    group_codes[vpos] = np.fromiter(
        (g_to_code[v] for v in vals), dtype=np.int64, count=vpos.size,
    )

    counts = resolve_counts_matrix(
        tx_ad, counts_layer, allow_fractional=allow_fractional_counts, sparse=True,
    )
    counts_csc = counts.tocsc()
    tested = (
        gene_passes_coordination_filter(
            tx_ad, counts_layer=counts_layer, gene_groups=gene_groups, X=counts_csc,
        )[0]
        if coordination_filter else list(gene_groups)
    )
    gene_items = [(g, gene_groups[g]) for g in tested]

    if n_jobs != 1 and len(gene_items) > 1:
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
            for g, idx in chunk:
                k = len(idx)
                local_items.append((g, np.arange(off, off + k, dtype=np.int64)))
                off += k
            tasks.append((local_items, counts_csc[:, chunk_cols]))
        parts = run_chunks(
            _sv_chunk_worker, tasks, n_jobs,
            group_codes, groups, min_total_count, min_cells_per_group,
        )
        rows = [r for part in parts for r in part]
    elif gene_items:
        rows = _sv_chunk_worker(
            gene_items, counts_csc, group_codes, groups,
            min_total_count, min_cells_per_group,
        )
    else:
        rows = []

    per = pd.DataFrame(
        rows, columns=[c for c in _PER_COLS if c not in ("p_adj", "significant")],
    ).astype(_PER_DTYPES)
    per["p_adj"] = bh_fdr(per["p_value"].to_numpy(), mask=per["converged"].to_numpy())
    per["significant"] = per["converged"] & (per["p_adj"] < fdr_threshold)
    per = per[_PER_COLS]
    classification = _classify(per, tested)

    if copy:
        ldata = safe_copy(ldata)
        gene_ad = ldata.require("gene")
    write_uns_payload(
        gene_ad, key_added,
        params={
            "groupby": groupby, "counts_layer": counts_layer,
            "allow_fractional_counts": allow_fractional_counts,
            "min_total_count": min_total_count, "min_cells_per_group": min_cells_per_group,
            "fdr_threshold": fdr_threshold, "coordination_filter": coordination_filter,
        },
        tables={"per_feature_group": per, "feature_classification": classification},
        summary={
            "n_features_tested": len(tested),
            "n_feature_group_tests": len(per),
            "n_significant_feature_group_tests": int(per["significant"].sum()),
        },
    )
    return ldata if copy else None


def _classify(per: pd.DataFrame, tested: list[str]) -> pd.DataFrame:
    """Aggregate per-group fits to one row per tested gene."""
    idx = pd.Index(tested, name="feature_id")
    if not tested:
        return pd.DataFrame({
            "classification": pd.Categorical([], categories=list(CLASSES)),
            "rho_mean": pd.Series(dtype=float), "rho_max": pd.Series(dtype=float),
            "n_sig_groups": pd.Series(dtype=int), "n_converged_groups": pd.Series(dtype=int),
            "score": pd.Series(dtype=float),
        }, index=idx)
    conv = per[per["converged"].astype(bool)].groupby("feature_id", sort=False)
    n_conv = conv.size().reindex(idx, fill_value=0).to_numpy(dtype=np.float64)
    n_sig = conv["significant"].sum().reindex(idx, fill_value=0).to_numpy(dtype=np.int64)
    rho_mean = conv["rho"].mean().reindex(idx).to_numpy(dtype=np.float64)
    rho_max = conv["rho"].max().reindex(idx).to_numpy(dtype=np.float64)
    testable = n_conv > 0
    sig_frac = np.divide(n_sig, n_conv, out=np.zeros(len(idx)), where=testable)
    classification = np.select(
        [~testable, (n_sig >= 2) & (n_sig >= n_conv * 0.5), n_sig > 0],
        ["untestable", "overdispersed_global", "overdispersed_contextual"],
        default="sampling_like",
    )
    return pd.DataFrame({
        "classification": pd.Categorical(classification, categories=list(CLASSES)),
        "rho_mean": rho_mean,
        "rho_max": rho_max,
        "n_sig_groups": n_sig,
        "n_converged_groups": n_conv.astype(np.int64),
        "score": np.where(testable, rho_mean * sig_frac, 0.0),
    }, index=idx)
