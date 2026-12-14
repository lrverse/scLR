"""Spatially variable isoform usage (Moran's I and SPLISOSM HSIC).

Two backends share :func:`spatial_isoform_test`:

- ``method="moran"`` — permutation Moran's I on per-gene dominant
  isoform fraction (``modality="transcript"``), per-event ψ
  (``modality="event"``), or a ratio layer of ``mod['junction']``.
  Uses either a valid-cell KNN graph per feature (``neighbors="valid"``,
  default — avoids edgeless induced subgraphs at single-cell sparsity)
  or one shared global KNN graph (``neighbors="global"``), with optional
  cluster-constrained permutations (``cluster_constrain``) to control
  for cell-type composition.
- ``method="hsic-ir"`` / ``"hsic-gc"`` / ``"hsic-ic"`` — multivariate
  kernel spatial association via ``splisosm`` (``sclr[spatial]``),
  testing isoform ratio, gene count, or combined spatial variability on
  raw transcript counts.
"""

from __future__ import annotations

import itertools
import os
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import (
    dense_matrix,
    require_layer,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_obs_groups,
    resolve_tx_gene_mapping,
    write_uns_payload,
)
from sclr._stats._spatial import knn_spatial_weights, morans_I_permutation_p
from sclr._stats._testing import bh_fdr, run_chunks
from sclr._stats._usage import dominant_tx_per_gene, gene_incidence
from sclr.pp._mudata_utils import safe_copy

__all__ = ["spatial_isoform_test"]

_HSIC_METHODS = ("hsic-ir", "hsic-gc", "hsic-ic")
_RESULT_MODALITY = {"transcript": "gene", "event": "event", "junction": "junction"}
_FEAT_CHUNK = 512


def _resolve_n_workers(n_jobs: int) -> int:
    if n_jobs == 0:
        msg = "n_jobs must be non-zero."
        raise ValueError(msg)
    if n_jobs > 0:
        return int(n_jobs)
    return max(1, (os.cpu_count() or 1) + 1 + int(n_jobs))


def spatial_isoform_test(  # noqa: PLR0913
    ldata: LongData,
    *,
    modality: Literal["transcript", "event", "junction"] = "transcript",
    method: Literal["moran", "hsic-ir", "hsic-gc", "hsic-ic"] = "moran",
    spatial_key: str = "spatial",
    layer: str | None = None,
    n_neighbors: int = 6,
    neighbors: Literal["valid", "global"] = "valid",
    min_valid_cells: int = 30,
    n_permutations: int = 1000,
    alternative: Literal["two-sided", "greater"] = "greater",
    cluster_constrain: str | None = None,
    min_total_count: float = 3.0,
    allow_fractional_counts: bool = False,
    random_state: int | np.random.Generator = 0,
    fdr_threshold: float = 0.05,
    n_jobs: int = 1,
    key_added: str = "spatial_isoform_test",
    copy: bool = False,
) -> LongData | None:
    """Test genes or splicing features for spatially variable isoform usage.

    Parameters
    ----------
    ldata
        Container with ``mod[modality]`` and spatial coordinates in
        ``obsm[spatial_key]``.
    modality
        ``"transcript"`` (dominant-isoform fraction per gene for
        ``moran``; raw counts for ``hsic-*``), ``"event"`` or
        ``"junction"`` (``moran`` only).
    method
        ``"moran"`` or a SPLISOSM kernel test (``"hsic-ir"``,
        ``"hsic-gc"``, ``"hsic-ic"``).
    spatial_key
        Key under ``obsm`` holding ``(n_cells, d)`` spatial coordinates.
    layer
        Layer of ``mod[modality]`` to test; ``None`` reads ``.X``.
    n_neighbors
        KNN neighbourhood size for the spatial weights / kernel (``>= 1``).
    neighbors
        ``"valid"`` builds a KNN graph on each feature's finite cells;
        ``"global"`` slices one shared KNN graph on all cells.
    min_valid_cells
        Minimum finite cells a feature needs to be tested (``moran``).
    n_permutations
        Spatial permutations per feature (``moran``).
    alternative
        ``"greater"`` (positive spatial autocorrelation) or ``"two-sided"``.
    cluster_constrain
        Optional cluster column; permutations then shuffle cells only
        within each cluster (``moran`` only; unlabelled NaN cells are
        excluded).
    min_total_count
        Minimum gene reads per cell for dominant-isoform fraction
        (``modality="transcript"``, ``method="moran"``).
    allow_fractional_counts
        Accept fractional EM counts when running ``method="hsic-*"``.
    random_state
        Seed or ``numpy.random.Generator``.
    fdr_threshold
        BH-adjusted p-value cutoff setting ``significant``.
    n_jobs
        Parallel workers (``-1`` uses all CPUs; ``0`` raises).
    key_added
        Key under ``mod[result_modality].uns`` (``gene`` for
        ``transcript``, else ``modality``).
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the modified copy. Writes
    ``uns[key_added]`` on the result modality with table ``per_feature``
    indexed by ``feature_id``: ``statistic``, ``p_value``, ``n_valid``
    (moran), ``p_adj`` and ``significant``.
    """
    if modality not in _RESULT_MODALITY:
        msg = f"modality={modality!r}; expected one of {tuple(_RESULT_MODALITY)}."
        raise ValueError(msg)
    if method != "moran" and method not in _HSIC_METHODS:
        msg = f"method={method!r}; expected 'moran' or one of {_HSIC_METHODS}."
        raise ValueError(msg)
    if neighbors not in ("valid", "global"):
        msg = f"neighbors={neighbors!r}; expected 'valid' or 'global'."
        raise ValueError(msg)
    if alternative not in ("two-sided", "greater"):
        msg = f"alternative={alternative!r}; expected 'two-sided' or 'greater'."
        raise ValueError(msg)
    if n_neighbors < 1:
        msg = f"n_neighbors must be >= 1; got {n_neighbors!r}"
        raise ValueError(msg)
    if min_valid_cells < 0:
        msg = f"min_valid_cells must be >= 0; got {min_valid_cells!r}"
        raise ValueError(msg)
    if n_permutations < 0:
        msg = f"n_permutations must be >= 0; got {n_permutations!r}"
        raise ValueError(msg)
    if not np.isfinite(min_total_count) or min_total_count < 0.0:
        msg = f"min_total_count must be finite and >= 0; got {min_total_count!r}"
        raise ValueError(msg)
    if not np.isfinite(fdr_threshold) or not (0.0 < fdr_threshold <= 1.0):
        msg = f"fdr_threshold must be in (0, 1]; got {fdr_threshold!r}"
        raise ValueError(msg)
    _resolve_n_workers(n_jobs)

    if method != "moran":
        if modality != "transcript":
            msg = (
                f"method={method!r} requires modality='transcript' (raw isoform counts); "
                "use method='moran' for event/junction modalities."
            )
            raise ValueError(msg)
        if cluster_constrain is not None:
            msg = "cluster_constrain is only supported for method='moran'."
            raise ValueError(msg)
    # Ensure both source and destination modalities exist before heavy work.
    target_mod = ldata.require(modality)
    ldata.require(_RESULT_MODALITY[modality])

    rng = (
        random_state if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    seed = (
        int(random_state)
        if isinstance(random_state, (int, np.integer)) and not isinstance(random_state, bool)
        else None
    )

    if method == "moran":
        coords = _spatial_coords(ldata, modality, spatial_key)
        if coords.shape[0] != target_mod.n_obs:
            msg = f"coords shape {coords.shape} does not match {target_mod.n_obs} cells."
            raise ValueError(msg)
        if neighbors == "global" and target_mod.n_obs > 0 and n_neighbors >= target_mod.n_obs:
            msg = f"n_neighbors={n_neighbors} must be < n_cells={target_mod.n_obs} for neighbors='global'."
            raise ValueError(msg)
        cluster_labels = None
        if cluster_constrain is not None:
            s = resolve_obs_groups(ldata, cluster_constrain, modality=modality)
            codes = pd.factorize(s, use_na_sentinel=True)[0]
            cluster_labels = np.where(codes >= 0, codes.astype(np.float64), np.nan)
        result = _run_moran_streaming(
            ldata, modality=modality, layer=layer, min_total_count=min_total_count,
            coords=coords, n_neighbors=n_neighbors, neighbors=neighbors,
            min_valid_cells=min_valid_cells, n_permutations=n_permutations,
            alternative=alternative, cluster_labels=cluster_labels, rng=rng, n_jobs=n_jobs,
        )
    else:
        if modality != "transcript":
            msg = (
                f"method={method!r} requires modality='transcript' (raw isoform counts); "
                "use method='moran' for event/junction modalities."
            )
            raise ValueError(msg)
        if cluster_constrain is not None:
            msg = "cluster_constrain is only supported for method='moran'."
            raise ValueError(msg)
        coords = _spatial_coords(ldata, modality, spatial_key)
        if coords.shape[0] != target_mod.n_obs:
            msg = f"coords shape {coords.shape} does not match {target_mod.n_obs} cells."
            raise ValueError(msg)
        if seed is None:
            seed = int(rng.integers(2**31 - 1))
        result = _run_splisosm(
            ldata,
            coords=coords,
            method=method,
            layer=layer,
            allow_fractional_counts=allow_fractional_counts,
            n_neighbors=n_neighbors,
            n_jobs=n_jobs,
            random_state=seed,
        )

    result = result.set_index("feature_id")
    result["p_adj"] = bh_fdr(result["p_value"].to_numpy(dtype=np.float64))
    result["significant"] = result["p_adj"] < fdr_threshold

    if copy:
        ldata = safe_copy(ldata)
    write_uns_payload(
        ldata.require(_RESULT_MODALITY[modality]), key_added,
        params={
            "modality": modality, "method": method, "spatial_key": spatial_key, "layer": layer,
            "n_neighbors": n_neighbors, "neighbors": neighbors, "min_valid_cells": min_valid_cells,
            "n_permutations": n_permutations, "alternative": alternative,
            "cluster_constrain": cluster_constrain, "min_total_count": min_total_count,
            "allow_fractional_counts": allow_fractional_counts,
            "random_state": seed, "fdr_threshold": fdr_threshold, "n_jobs": n_jobs,
        },
        tables={"per_feature": result},
        summary={
            "n_features_tested": int(result["p_value"].notna().sum()),
            "n_features_total": len(result),
            "n_significant": int(result["significant"].sum()),
        },
    )
    return ldata if copy else None


def _spatial_coords(ldata: LongData, modality: str, spatial_key: str) -> np.ndarray:
    """Resolve ``(n_cells, d)`` finite spatial coordinates aligned to ``mod[modality].obs_names``."""
    target = ldata.require(modality)
    sources = [(target, target.obsm), (ldata, ldata.obsm)]
    if "gene" in ldata.mod and modality != "gene":
        gene_ad = ldata.mod["gene"]
        sources.append((gene_ad, gene_ad.obsm))
    for src, obsm in sources:
        if spatial_key in obsm:
            coords = np.asarray(obsm[spatial_key], dtype=np.float64)
            if coords.ndim != 2 or coords.shape[1] < 1:
                msg = f"obsm[{spatial_key!r}] must be 2D; got shape {coords.shape}."
                raise ValueError(msg)
            if src is not target and not src.obs_names.equals(target.obs_names):
                idx = src.obs_names.get_indexer(target.obs_names)
                if (idx < 0).any():
                    n_miss = int((idx < 0).sum())
                    msg = (
                        f"{n_miss} cell(s) in mod[{modality!r}] are absent from spatial "
                        f"coordinate source obsm[{spatial_key!r}]."
                    )
                    raise ValueError(msg)
                coords = coords[idx]
            if not np.isfinite(coords).all():
                msg = f"obsm[{spatial_key!r}] contains NaN or infinite coordinates."
                raise ValueError(msg)
            return coords
    msg = f"spatial_key={spatial_key!r} not found in obsm."
    raise ValueError(msg)


def _moran_one(
    x: np.ndarray, *, coords: np.ndarray, n_neighbors: int, neighbors: str, W_global,
    min_valid_cells: int, n_permutations: int, alternative: str,
    cluster_labels: np.ndarray | None, seed: int,
) -> tuple[float, float, int]:
    """Observed Moran's I, permutation p-value and finite-cell count for one feature."""
    finite = np.isfinite(x)
    n_valid = int(finite.sum())
    if n_valid < min_valid_cells or n_valid <= n_neighbors:
        return np.nan, np.nan, n_valid
    xv = x[finite]
    if xv.min() == xv.max():
        return np.nan, np.nan, n_valid
    rng = np.random.default_rng(seed)
    if neighbors == "valid":
        if n_valid == x.size and W_global is not None:
            W = W_global
            x_in = x
            cl_in = cluster_labels
        else:
            W = knn_spatial_weights(coords[finite], k=n_neighbors)
            x_in = xv
            cl_in = None if cluster_labels is None else cluster_labels[finite]
        stat, p = morans_I_permutation_p(
            x_in, W=W, n_permutations=n_permutations, rng=rng,
            alternative=alternative, cluster_labels=cl_in,
        )
    else:
        stat, p = morans_I_permutation_p(
            x, W=W_global, n_permutations=n_permutations, rng=rng,
            alternative=alternative, cluster_labels=cluster_labels,
        )
    return stat, p, n_valid


def _moran_chunk(
    feature_ids: list[str], X_T: np.ndarray, seeds: np.ndarray, kw: dict,
) -> list[tuple]:
    """Evaluate a C-contiguous ``(n_features, n_cells)`` chunk of features."""
    return [
        (fid, *_moran_one(X_T[i], seed=int(seeds[i]), **kw))
        for i, fid in enumerate(feature_ids)
    ]


def _run_moran_streaming(  # noqa: PLR0913
    ldata: LongData,
    *,
    modality: str,
    layer: str | None,
    min_total_count: float,
    coords: np.ndarray,
    n_neighbors: int,
    neighbors: str,
    min_valid_cells: int,
    n_permutations: int,
    alternative: str,
    cluster_labels: np.ndarray | None,
    rng: np.random.Generator,
    n_jobs: int,
) -> pd.DataFrame:
    """Stream features in column chunks so Moran's I never densifies the full matrix."""
    n_obs = coords.shape[0]
    W_all = knn_spatial_weights(coords, k=n_neighbors) if n_obs > n_neighbors else None
    kw = {
        "coords": coords, "n_neighbors": n_neighbors, "neighbors": neighbors,
        "W_global": W_all, "min_valid_cells": min_valid_cells,
        "n_permutations": n_permutations, "alternative": alternative,
        "cluster_labels": cluster_labels,
    }
    n_workers = _resolve_n_workers(n_jobs)
    rows: list[tuple] = []

    if modality == "transcript":
        tx_ad = ldata.require("transcript")
        raw_X = require_layer(tx_ad, layer, modality="transcript")
        if hasattr(raw_X, "to_memory"):
            raw_X = raw_X.to_memory()
        gene_groups = resolve_gene_groups(tx_ad)
        dom = dominant_tx_per_gene(tx_ad, counts_layer=layer, gene_groups=gene_groups, X=raw_X)
        genes = list(dom.index)
        if not genes:
            return pd.DataFrame(columns=["feature_id", "statistic", "p_value", "n_valid"])
        X_src = raw_X.tocsc() if sp.issparse(raw_X) else np.asarray(raw_X, dtype=np.float64)
        seeds = rng.integers(0, 2**63 - 1, size=len(genes), dtype=np.int64)

        for start in range(0, len(genes), _FEAT_CHUNK):
            end = min(start + _FEAT_CHUNK, len(genes))
            g_chunk = genes[start:end]
            s_chunk = seeds[start:end]
            sub_groups = {g: gene_groups[g] for g in g_chunk}
            codes, _ = gene_incidence(sub_groups, X_src.shape[1])
            cols = np.flatnonzero(codes >= 0)
            sub_codes = codes[cols]
            X_sub = X_src[:, cols]
            sub_inc = sp.csr_matrix(
                (np.ones(cols.size, dtype=np.float64), (np.arange(cols.size), sub_codes)),
                shape=(cols.size, len(g_chunk)),
            )
            tot = dense_matrix(X_sub @ sub_inc, copy=False)
            col_pos = np.full(X_src.shape[1], -1, dtype=np.int64)
            col_pos[cols] = np.arange(cols.size, dtype=np.int64)
            dom_cols = np.array(
                [col_pos[gene_groups[g][int(dom.at[g, "dominant_tx_pos"])]] for g in g_chunk],
                dtype=np.int64,
            )
            dom_inc = sp.csr_matrix(
                (np.ones(len(g_chunk), dtype=np.float64), (dom_cols, np.arange(len(g_chunk)))),
                shape=(cols.size, len(g_chunk)),
            )
            num = dense_matrix(X_sub @ dom_inc, copy=False)
            valid = np.isfinite(tot) & np.isfinite(num) & (tot >= min_total_count) & (tot > 0.0)
            frac = np.divide(num, tot, out=np.full(tot.shape, np.nan, dtype=np.float64), where=valid)
            X_T = np.ascontiguousarray(frac.T, dtype=np.float64)
            rows.extend(_dispatch_moran_block(g_chunk, X_T, s_chunk, kw, n_jobs, n_workers))
    else:
        ad = ldata.require(modality)
        raw_X = require_layer(ad, layer, modality=modality)
        if hasattr(raw_X, "to_memory"):
            raw_X = raw_X.to_memory()
        feat_ids = list(ad.var_names.astype(str))
        if not feat_ids:
            return pd.DataFrame(columns=["feature_id", "statistic", "p_value", "n_valid"])
        X_src = raw_X.tocsc() if sp.issparse(raw_X) else np.asarray(raw_X, dtype=np.float64)
        seeds = rng.integers(0, 2**63 - 1, size=len(feat_ids), dtype=np.int64)

        for start in range(0, len(feat_ids), _FEAT_CHUNK):
            end = min(start + _FEAT_CHUNK, len(feat_ids))
            f_chunk = feat_ids[start:end]
            s_chunk = seeds[start:end]
            blk = X_src[:, start:end]
            arr = blk.toarray() if sp.issparse(blk) else np.asarray(blk)
            X_T = np.ascontiguousarray(arr.T, dtype=np.float64)
            rows.extend(_dispatch_moran_block(f_chunk, X_T, s_chunk, kw, n_jobs, n_workers))

    return pd.DataFrame(rows, columns=["feature_id", "statistic", "p_value", "n_valid"])


def _dispatch_moran_block(
    feat_ids: list[str],
    X_T: np.ndarray,
    seeds: np.ndarray,
    kw: dict,
    n_jobs: int,
    n_workers: int,
) -> list[tuple]:
    if n_workers == 1 or len(feat_ids) <= 1:
        return _moran_chunk(feat_ids, X_T, seeds, kw)
    n_sub = min(n_workers * 2, len(feat_ids))
    bounds = np.linspace(0, len(feat_ids), n_sub + 1).astype(int)
    tasks = [
        (feat_ids[a:b], X_T[a:b], seeds[a:b])
        for a, b in itertools.pairwise(bounds) if b > a
    ]
    parts = run_chunks(_moran_chunk, tasks, n_jobs, kw)
    return [row for part in parts for row in part]


def _run_splisosm(
    ldata: LongData, *, coords: np.ndarray, method: str, layer: str | None,
    allow_fractional_counts: bool, n_neighbors: int, n_jobs: int, random_state: int,
) -> pd.DataFrame:
    """Delegate HSIC spatial variability tests to ``sclr.ext.hsic_test``."""
    from anndata import AnnData

    from sclr.ext.splisosm import hsic_test

    tx_ad = ldata.require("transcript")
    X = resolve_counts_matrix(
        tx_ad, layer, require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts, sparse=True,
    )
    gene_ids = resolve_tx_gene_mapping(ldata, allow_missing=True)
    valid_tx = gene_ids.notna().to_numpy()
    if not valid_tx.any():
        return pd.DataFrame(columns=["feature_id", "statistic", "p_value"])
    if not valid_tx.all():
        X = X[:, valid_tx]
        gene_ids = gene_ids.iloc[np.flatnonzero(valid_tx)]
    work = AnnData(
        X=X,
        obs=pd.DataFrame(index=tx_ad.obs_names.copy()),
        var=pd.DataFrame({"gene_id": gene_ids.astype(str).to_numpy()}, index=gene_ids.index.copy()),
    )
    raw = hsic_test(
        work,
        method=method,
        coords=coords,
        layer=None,
        group_iso_by="gene_id",
        k_neighbors=n_neighbors,
        null_configs={"rng_seed": random_state},
        n_jobs=n_jobs,
        print_progress=False,
    )
    return raw.rename(columns={"gene": "feature_id", "pvalue": "p_value"})[
        ["feature_id", "statistic", "p_value"]
    ]
