"""Compare within-condition splicing dispersion ``ρ`` between two conditions.

Fits the Dirichlet-Multinomial dispersion ``ρ`` separately in ``group_a``
and ``group_b`` for each gene, then permutes condition labels across the
two groups' covered cells to test ``H₀: ρ_b = ρ_a``.
"""

from __future__ import annotations

import itertools
import os
import warnings
from functools import partial

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    write_uns_payload,
)
from sclr._stats._models import rho_only
from sclr._stats._testing import bh_fdr, label_permutation_delta, run_chunks
from sclr._stats._usage import gene_passes_coordination_filter
from sclr.pp._mudata_utils import safe_copy

__all__ = ["differential_variability"]

_COLS = [
    "rho_a", "rho_b", "delta_rho", "n_cells_a", "n_cells_b",
    "p_value", "p_adj", "n_null_valid", "significant", "direction",
]
_COL_DTYPES: dict[str, str] = {
    "rho_a": "float64",
    "rho_b": "float64",
    "delta_rho": "float64",
    "n_cells_a": "int64",
    "n_cells_b": "int64",
    "p_value": "float64",
    "p_adj": "float64",
    "n_null_valid": "int64",
    "significant": "bool",
    "direction": "object",
}


def _empty_dv_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_COL_DTYPES[c]) for c in _COLS}
    return pd.DataFrame(data, index=pd.Index([], dtype=object, name="feature_id"))[_COLS]


def _dv_chunk_worker(
    items: list[tuple[str, np.ndarray]],
    X_sub: sp.csc_matrix,
    seed_seq: np.random.SeedSequence | np.random.Generator,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    min_total_count: float,
    min_cells_per_group: int,
    n_perms: int,
) -> list[tuple]:
    """Run permutation differential-dispersion tests on a compact CSC gene chunk."""
    rng = (
        seed_seq if isinstance(seed_seq, np.random.Generator)
        else np.random.default_rng(seed_seq)
    )
    rho = partial(rho_only, min_cells=min_cells_per_group, max_iter=200)
    n_obs = X_sub.shape[0]
    out: list[tuple] = []
    for gene_id, local_idx in items:
        sub = X_sub[:, local_idx]
        if sub.nnz == 0:
            continue
        row_tot = np.bincount(sub.indices, weights=sub.data, minlength=n_obs)
        covered = (row_tot >= min_total_count) & (row_tot > 0.0)
        rows_a = np.flatnonzero(mask_a & covered)
        rows_b = np.flatnonzero(mask_b & covered)
        if rows_a.size < min_cells_per_group or rows_b.size < min_cells_per_group:
            continue
        ca = sub[rows_a].toarray().astype(np.float64, copy=False)
        cb = sub[rows_b].toarray().astype(np.float64, copy=False)
        # Drop isoforms with zero counts across both groups before permuting.
        nz_cols = (ca.sum(axis=0) + cb.sum(axis=0)) > 0.0
        if int(nz_cols.sum()) < 2:
            continue
        if not nz_cols.all():
            ca = ca[:, nz_cols]
            cb = cb[:, nz_cols]
        ra, rb = rho(ca), rho(cb)
        if ra is None or rb is None:
            continue
        null = label_permutation_delta(ca, cb, rho, n_perms=n_perms, rng=rng)
        if len(null) < 10:
            continue
        delta = rb - ra
        p = (np.sum(np.abs(null) >= abs(delta) - 1e-12) + 1.0) / (len(null) + 1.0)
        out.append((gene_id, ra, rb, delta, len(ca), len(cb), float(p), len(null)))
    return out


def differential_variability(  # noqa: PLR0913
    ldata: LongData,
    condition: str,
    group_a: str,
    group_b: str,
    *,
    counts_layer: str | None = None,
    allow_fractional_counts: bool = False,
    min_total_count: float = 3.0,
    min_cells_per_group: int = 20,
    n_perms: int = 200,
    fdr_threshold: float = 0.05,
    coordination_filter: bool = True,
    random_state: int | np.random.Generator = 0,
    n_jobs: int = 1,
    key_added: str = "differential_variability",
    copy: bool = False,
) -> LongData | None:
    """Test each gene for a change in splicing dispersion ``ρ`` between two conditions.

    Parameters
    ----------
    ldata
        Container with ``mod['transcript']`` (bearing ``var['gene_id']``)
        and ``mod['gene']``.
    condition
        Column of ``obs`` naming the two conditions.
    group_a, group_b
        Values in ``condition`` to compare (must be distinct).
    counts_layer
        Raw transcript count layer; ``None`` reads ``.X``.
    allow_fractional_counts
        Accept fractional EM counts (oarfish, lr_kallisto).
    min_total_count
        Minimum reads a cell needs in a gene to enter the fit.
    min_cells_per_group
        Minimum covered cells in each condition (``>= 2``).
    n_perms
        Condition-label permutations per gene (``>= 10``). Increase for
        large gene panels so the ``1 / (n_perms + 1)`` p-value floor can
        clear BH-FDR.
    fdr_threshold
        BH-adjusted p-value cutoff marking ``significant``.
    coordination_filter
        Restrict to genes passing :func:`gene_passes_coordination_filter`.
    random_state
        Seed or ``numpy.random.Generator``.
    n_jobs
        Parallel workers (joblib processes) across gene chunks.
    key_added
        Key under ``mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the modified copy. Writes ``mod['gene'].uns[key_added]``
    with table ``per_feature`` indexed by ``feature_id``: ``rho_a``,
    ``rho_b``, ``delta_rho`` (``rho_b − rho_a``), ``n_cells_a``,
    ``n_cells_b``, ``p_value``, ``p_adj``, ``n_null_valid``,
    ``significant`` and ``direction`` (``"ns"``, ``"<group_b>><group_a>"``
    or ``"<group_a>><group_b>"``).
    """
    if not np.isfinite(min_total_count) or min_total_count < 0.0:
        msg = f"min_total_count must be finite and >= 0; got {min_total_count!r}"
        raise ValueError(msg)
    if min_cells_per_group < 2:
        msg = f"min_cells_per_group must be >= 2; got {min_cells_per_group!r}"
        raise ValueError(msg)
    if n_perms < 10:
        msg = f"n_perms must be >= 10; got {n_perms!r}"
        raise ValueError(msg)
    if not np.isfinite(fdr_threshold) or not (0.0 < fdr_threshold <= 1.0):
        msg = f"fdr_threshold must be in (0, 1]; got {fdr_threshold!r}"
        raise ValueError(msg)
    if n_jobs == 0:
        msg = "n_jobs must be non-zero."
        raise ValueError(msg)
    ga, gb = str(group_a), str(group_b)
    if ga == gb:
        msg = f"group_a and group_b must be distinct; both are {ga!r}."
        raise ValueError(msg)

    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    gene_groups = resolve_gene_groups(tx_ad)
    labels = resolve_group_labels(ldata, condition, modality="transcript")
    mask_a, mask_b = labels == ga, labels == gb
    if not mask_a.any() or not mask_b.any():
        msg = (
            f"condition={condition!r} has {int(mask_a.sum())} cell(s) in group_a={group_a!r} "
            f"and {int(mask_b.sum())} in group_b={group_b!r}."
        )
        raise ValueError(msg)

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
    if tested and len(tested) / (n_perms + 1.0) >= fdr_threshold:
        warnings.warn(
            f"testing {len(tested)} gene(s) with n_perms={n_perms} sets a minimum raw "
            f"p-value of {1.0 / (n_perms + 1):.4g}; raise n_perms= (with n_jobs>1) "
            "if a sparse signal needs to clear BH-FDR.",
            UserWarning, stacklevel=2,
        )

    seed = (
        int(random_state)
        if isinstance(random_state, (int, np.integer)) and not isinstance(random_state, bool)
        else None
    )
    rng = (
        random_state if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    gene_items = [(g, gene_groups[g]) for g in tested]

    if n_jobs != 1 and len(gene_items) > 1:
        n_workers = n_jobs if n_jobs > 0 else max(1, (os.cpu_count() or 1) + 1 + n_jobs)
        n_chunks = min(n_workers * 4, len(gene_items))
        bounds = np.linspace(0, len(gene_items), n_chunks + 1).astype(int)
        raw_chunks = [gene_items[a:b] for a, b in itertools.pairwise(bounds) if b > a]
        child_seqs = np.random.SeedSequence(
            int(rng.integers(0, np.iinfo(np.int64).max))
        ).spawn(len(raw_chunks))
        tasks = []
        for chunk, ss in zip(raw_chunks, child_seqs, strict=True):
            chunk_cols = np.concatenate([idx for _, idx in chunk])
            local_items: list[tuple[str, np.ndarray]] = []
            off = 0
            for g, idx in chunk:
                k = len(idx)
                local_items.append((g, np.arange(off, off + k, dtype=np.int64)))
                off += k
            tasks.append((local_items, counts_csc[:, chunk_cols], ss))
        parts = run_chunks(
            _dv_chunk_worker, tasks, n_jobs,
            mask_a, mask_b, min_total_count, min_cells_per_group, n_perms,
        )
        rows = [r for part in parts for r in part]
    elif gene_items:
        rows = _dv_chunk_worker(
            gene_items, counts_csc, rng,
            mask_a, mask_b, min_total_count, min_cells_per_group, n_perms,
        )
    else:
        rows = []

    if rows:
        per = pd.DataFrame(
            rows, columns=["feature_id", *_COLS[:6], "n_null_valid"],
        ).set_index("feature_id").astype({"n_cells_a": int, "n_cells_b": int, "n_null_valid": int})
        per["p_adj"] = bh_fdr(per["p_value"].to_numpy(dtype=float))
        per["significant"] = per["p_adj"] < fdr_threshold
        per["direction"] = np.where(
            ~per["significant"], "ns",
            np.where(per["delta_rho"] > 0, f"{gb}>{ga}", f"{ga}>{gb}"),
        )
        per = per[_COLS]
    else:
        per = _empty_dv_frame()

    if copy:
        ldata = safe_copy(ldata)
        gene_ad = ldata.require("gene")
    write_uns_payload(
        gene_ad, key_added,
        params={
            "condition": condition, "group_a": ga, "group_b": gb,
            "counts_layer": counts_layer, "allow_fractional_counts": allow_fractional_counts,
            "min_total_count": min_total_count, "min_cells_per_group": min_cells_per_group,
            "n_perms": n_perms, "fdr_threshold": fdr_threshold,
            "coordination_filter": coordination_filter,
            "random_state": seed,
        },
        tables={"per_feature": per},
        summary={
            "n_features_tested": len(tested),
            "n_features_significant": int(per["significant"].sum()),
            "group_a": ga, "group_b": gb,
        },
    )
    return ldata if copy else None
