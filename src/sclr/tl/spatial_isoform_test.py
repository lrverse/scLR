"""Spatial autocorrelation of isoform / event / junction usage.

Tests whether per-feature splicing values vary in a **spatially
non-random** way across a tissue, given coordinates in
``mod[modality].obsm[spatial_key]``. Two implementation paths:

- ``method='moran'`` (default, native) — Moran's I with permutation
  null on a K-nearest-neighbour spatial weight matrix. NaN-tolerant.
  Optional cluster-aware permutation constrains the shuffle to
  within-cell-type, stripping global cell-type spatial patterns from
  the p-value.
- ``method='hsic-ir' / 'hsic-ic' / 'hsic-gc'`` — delegated to
  :mod:`sclr.ext.splisosm` (the published SPLISOSM implementation,
  Su et al. Nat Biotech 2026). Requires the optional ``[spatial]``
  extras; raises ``ImportError`` with install hint if missing — no
  silent fallback.
- ``method='glmm'`` — accepted by the argument validator but not
  implemented: SPLISOSM's GLMM path is upstream-only, so the call
  raises :class:`NotImplementedError` (installing ``[spatial]`` does
  not enable it).

Storage: results land on the **feature-axis** modality (``gene`` for
transcript-level tests grouped by gene; ``event`` for event-level
tests; ``junction`` for junction-level tests).
"""

from __future__ import annotations

import os
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_modality,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._testing import bh_fdr
from sclr._stats._spatial import (
    knn_spatial_weights,
    morans_I_permutation_p,
)
from sclr._stats._usage import (
    dominant_fraction_matrix,
    dominant_tx_per_gene,
)
from lrdata import LongData


__all__ = ["spatial_isoform_test"]


_MORAN = "moran"
_HSIC_METHODS = ("hsic-ir", "hsic-ic", "hsic-gc")
_VALID_METHODS = (_MORAN, *_HSIC_METHODS, "glmm")

# tested modality -> modality the results are stored on
_FEATURE_AXIS = {"transcript": "gene", "event": "event", "junction": "junction"}


def _build_feature_matrix(
    ldata: LongData, *, modality: str, layer: Optional[str],
    min_total_count: int,
) -> pd.DataFrame:
    """Build the (cells × features) matrix appropriate for spatial Moran.

    For ``modality="transcript"`` this is the per-gene dominant-isoform
    fraction (feature axis = gene); for ``event`` / ``junction`` it is
    the modality's own matrix taken as-is.
    """
    if modality == "transcript":
        tx_ad = resolve_modality(ldata, "transcript")
        gene_groups = resolve_gene_groups(tx_ad)
        gene_ad = resolve_modality(ldata, "gene")
        dom = dominant_tx_per_gene(
            tx_ad, counts_layer=layer, gene_groups=gene_groups,
        )
        return dominant_fraction_matrix(
            tx_ad, counts_layer=layer, gene_groups=gene_groups,
            dominant_tx=dom, min_total_count=min_total_count,
            genes=list(gene_ad.var_names),
        )
    if modality in ("event", "junction"):
        ad = resolve_modality(ldata, modality)
        X = ad.X if layer is None else ad.layers[layer]
        arr = X.toarray() if sp.issparse(X) else np.asarray(X)
        return pd.DataFrame(
            np.asarray(arr, dtype=np.float64),
            index=ad.obs_names, columns=ad.var_names,
        )
    raise ValueError(
        f"spatial_isoform_test: unsupported modality={modality!r}."
    )


def _resolve_spatial_coords(
    ldata: LongData, *, modality: str, spatial_key: str,
) -> np.ndarray:
    """Extract a (n_cells, 2) coordinate matrix from the obsm slot.

    Never fabricates coordinates; if ``spatial_key`` is absent in the
    modality, the top-level LongData and the gene modality alike, it
    raises with a precise error.
    """
    ad = resolve_modality(ldata, modality)
    if spatial_key in ad.obsm:
        coords = ad.obsm[spatial_key]
    elif spatial_key in ldata.obsm:
        coords = ldata.obsm[spatial_key]
    elif spatial_key in resolve_modality(ldata, "gene").obsm:
        coords = resolve_modality(ldata, "gene").obsm[spatial_key]
    else:
        raise ValueError(
            f"spatial_isoform_test: spatial_key={spatial_key!r} not found in "
            f"{modality}.obsm, ldata.obsm, or gene.obsm. "
            "Populate with `pp.mirror_obsm(ldata, 'spatial')` or attach a "
            "reader-set obsm['spatial']."
        )
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(
            f"spatial_isoform_test: obsm[{spatial_key!r}] must be (n_cells, ≥2), "
            f"got shape {coords.shape}."
        )
    return coords[:, :2]


def _moran_one_feature(
    feature_id: str,
    x: np.ndarray,
    *,
    seed: int,
    coords: np.ndarray,
    W_global: Optional[sp.csr_matrix],
    n_neighbors: int,
    neighbors: str,
    min_valid_cells: int,
    n_permutations: int,
    alternative: str,
    cluster_labels: Optional[np.ndarray],
) -> dict:
    """One feature's Moran's I + permutation p (module-level so joblib
    can ship it to worker processes)."""
    finite = ~np.isnan(x)
    n_valid = int(finite.sum())
    rng = np.random.default_rng(seed)
    if n_valid < max(min_valid_cells, 3) or (
        neighbors == "valid" and n_valid <= n_neighbors
    ):
        I_obs, p = float("nan"), float("nan")
    elif neighbors == "global":
        I_obs, p = morans_I_permutation_p(
            x, W=W_global, n_permutations=n_permutations,
            rng=rng, cluster_labels=cluster_labels, alternative=alternative,
        )
    else:
        W_f = knn_spatial_weights(
            coords[finite], k=n_neighbors, row_normalize=True,
        )
        I_obs, p = morans_I_permutation_p(
            x[finite], W=W_f, n_permutations=n_permutations, rng=rng,
            cluster_labels=(
                None if cluster_labels is None
                else np.asarray(cluster_labels)[finite]
            ),
            alternative=alternative,
        )
    return {
        "feature_id": str(feature_id),
        "method": "moran",
        "statistic": float(I_obs),
        "p_value": float(p),
        "n_valid": n_valid,
    }


def _moran_chunk(feature_ids, X, seeds, **kw) -> list[dict]:
    return [
        _moran_one_feature(fid, X[:, j], seed=int(seeds[j]), **kw)
        for j, fid in enumerate(feature_ids)
    ]


def _run_native_moran(
    feature_matrix: pd.DataFrame,
    *,
    coords: np.ndarray,
    n_neighbors: int,
    neighbors: str = "global",
    min_valid_cells: int = 0,
    n_permutations: int,
    alternative: str = "two-sided",
    cluster_labels: Optional[np.ndarray],
    rng: np.random.Generator,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Per-feature Moran's I + permutation p-value.

    ``neighbors="global"`` shares one KNN graph over every cell and lets
    :func:`morans_I` evaluate each feature on the sub-graph of its non-NaN
    cells; ``neighbors="valid"`` rebuilds the KNN graph per feature over
    the non-NaN cells, so every cell keeps ``k`` informative neighbours
    however sparse the feature is. Features are independent, so with
    ``n_jobs != 1`` they are split into chunks over joblib worker
    processes; every feature gets its own seed drawn from ``rng`` first,
    which makes the result identical at any ``n_jobs``.
    """
    W_global = (
        knn_spatial_weights(coords, k=n_neighbors, row_normalize=True)
        if neighbors == "global" else None
    )
    feature_ids = [str(c) for c in feature_matrix.columns]
    X = np.ascontiguousarray(feature_matrix.to_numpy(dtype=np.float64))
    seeds = rng.integers(0, 2**32 - 1, size=len(feature_ids))
    kw = dict(
        coords=coords, W_global=W_global, n_neighbors=n_neighbors,
        neighbors=neighbors, min_valid_cells=min_valid_cells,
        n_permutations=n_permutations, alternative=alternative,
        cluster_labels=cluster_labels,
    )
    if n_jobs == 1 or len(feature_ids) < 2:
        rows = _moran_chunk(feature_ids, X, seeds, **kw)
    else:
        from joblib import Parallel, delayed

        n_workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
        n_chunks = min(len(feature_ids), max(n_workers * 4, 1))
        bounds = np.linspace(0, len(feature_ids), n_chunks + 1).astype(int)
        chunks = [
            (feature_ids[a:b], X[:, a:b], seeds[a:b])
            for a, b in zip(bounds[:-1], bounds[1:]) if b > a
        ]
        parts = Parallel(n_jobs=n_workers, prefer="processes")(
            delayed(_moran_chunk)(ids, Xc, sc, **kw) for ids, Xc, sc in chunks
        )
        rows = [r for part in parts for r in part]
    return pd.DataFrame(rows)


def _run_splisosm(
    *,
    coords: np.ndarray,
    method: str,
    isoform_count: Optional[np.ndarray],
    isoform_ratio: Optional[np.ndarray],
    gene_count: Optional[np.ndarray],
    bandwidth: Optional[float],
    random_state: int,
) -> pd.DataFrame:
    """Pass-through to ``sclr.ext.splisosm`` for the HSIC kernels.

    SPLISOSM owns the kernel arithmetic; this only adapts the returned
    table to the scLR canonical column shape (``feature_id`` /
    ``method`` / ``statistic`` / ``p_value``) and raises when the
    installed version emits something that cannot be matched back to
    features.
    """
    from sclr.ext.splisosm import hsic_test
    raw = hsic_test(
        coords,
        isoform_ratio=isoform_ratio,
        isoform_count=isoform_count,
        gene_count=gene_count,
        kernel=method,
        bandwidth=bandwidth,
        random_state=random_state,
    )
    if "feature_id" not in raw.columns:
        idx_name = raw.index.name
        if idx_name in ("feature_id", "gene_id", "event_id"):
            raw = raw.reset_index().rename(columns={idx_name: "feature_id"})
        else:
            raise ValueError(
                "spatial_isoform_test: splisosm output must carry a "
                "'feature_id' column or declare the feature id in its "
                "index name ('feature_id' / 'gene_id' / 'event_id') "
                "so that results can be correctly matched to features. "
                "Got columns: " + ", ".join(str(c) for c in raw.columns)
            )
    rename = {"pvalue": "p_value", "stat": "statistic"}
    raw = raw.rename(columns={k: v for k, v in rename.items() if k in raw.columns})
    if "p_value" not in raw.columns:
        raise ValueError(
            "spatial_isoform_test: splisosm output lacks a 'p_value' / 'pvalue' "
            "column. The installed splisosm version may be incompatible."
        )
    raw["method"] = method
    keep = ["feature_id", "method", "statistic", "p_value"]
    return raw[[c for c in keep if c in raw.columns]]


def spatial_isoform_test(
    ldata: LongData,
    *,
    modality: Literal["transcript", "event", "junction"] = "transcript",
    method: Literal[
        "moran", "hsic-ir", "hsic-ic", "hsic-gc", "glmm"
    ] = "moran",
    spatial_key: str = "spatial",
    layer: Optional[str] = None,
    n_neighbors: int = 10,
    neighbors: Literal["global", "valid"] = "global",
    min_valid_cells: int = 0,
    n_permutations: int = 1000,
    alternative: Literal["two-sided", "greater"] = "two-sided",
    cluster_constrain: Optional[str] = None,
    min_total_count: int = 3,
    bandwidth: Optional[float] = None,
    random_state: Union[int, np.random.Generator] = 0,
    fdr_threshold: float = 0.05,
    n_jobs: int = 1,
    key_added: str = "spatial_isoform_test",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-feature spatial autocorrelation of isoform / event / junction usage.

    Parameters
    ----------
    ldata
        Target container with spatial coordinates in
        ``mod[modality].obsm[spatial_key]``.
    modality
        ``"transcript"`` (default) — aggregate per-gene dominant-tx
        fraction, test per gene (feature axis = gene). ``"event"`` —
        PSI per event (feature axis = event). ``"junction"`` —
        per-junction proportion / CLR (feature axis = junction).
    method
        ``"moran"`` (default) — native Moran's-I with KNN weights.
        ``"hsic-ir"`` / ``"hsic-ic"`` / ``"hsic-gc"`` — delegated to
        SPLISOSM via :mod:`sclr.ext.splisosm`; requires the
        ``[spatial]`` extras. ``"glmm"`` is reserved but unimplemented
        and always raises :class:`NotImplementedError`.
    spatial_key
        ``obsm`` key for coordinates. Looked up in the target modality
        first, then ``ldata.obsm``, then ``gene.obsm``.
    layer
        For ``modality='transcript'``: counts layer (None ⇒ ``.X``).
        For ``modality='event'``: PSI layer (None ⇒ ``.X``).
        For ``modality='junction'``: ``"clr"`` / ``"proportion"`` /
        ``"counts"`` (None ⇒ ``.X``).
    n_neighbors
        ``k`` for the KNN spatial weight matrix (moran only).
    neighbors
        Which cells the KNN graph is built over (moran only).
        ``"global"`` (default) builds one graph over every cell and
        evaluates each feature on the sub-graph of its non-NaN cells;
        ``"valid"`` rebuilds the graph per feature over that feature's
        non-NaN cells only — the Spl-IsoFind convention ("cells that
        express the corresponding gene"). Prefer ``"valid"`` when a
        feature is measured in a small fraction of cells (single-cell
        long-read isoform usage): on the global graph most of a valid
        cell's ``k`` neighbours are NaN and the sub-graph is nearly
        edgeless.
    min_valid_cells
        Features with fewer non-NaN cells are not tested (moran only):
        statistic and p-value are NaN and they do not enter BH. ``0``
        tests everything (``morans_I`` itself needs ≥ 3 cells).
    n_permutations
        Permutations for the moran null distribution. SPLISOSM has its
        own analytical null.
    alternative
        Moran only. ``"two-sided"`` (default) flags any autocorrelation;
        ``"greater"`` tests positive autocorrelation only — the
        spatially-variable-feature question and the Spl-IsoFind
        convention (features with I ≤ 0 get p = 1).
    cluster_constrain
        Optional ``obs`` column whose labels constrain the moran
        permutation to a within-cluster shuffle, so cluster-driven
        spatial structure does not by itself produce significance.
    min_total_count
        Per-(cell, gene) total threshold below which the dominant-tx
        fraction is NaN (transcript mode only).
    bandwidth
        SPLISOSM kernel bandwidth; ``None`` uses the package default.
    random_state
        Seed (int) or pre-built generator; ``params['random_state']``
        echoes the int seed, or ``None`` when a generator was supplied.
        SPLISOSM only accepts an int seed, so on the HSIC paths a seed is
        drawn from the generator and that drawn value is recorded.
    fdr_threshold
        BH-FDR threshold for the ``significant`` column.
    n_jobs
        Worker processes over features (moran only; joblib). ``1`` runs
        in-process; ``-1`` uses every CPU available. Results are
        reproducible for a given ``random_state`` at any ``n_jobs``:
        each feature draws its own seed from the generator up front.
    key_added
        Result key under the feature-axis modality's ``uns``. Holds the
        single table ``tables['per_feature']``, indexed by
        ``feature_id`` with columns ``method`` / ``statistic`` /
        ``p_value`` / ``p_adj`` / ``significant`` (moran also adds
        ``n_valid``).
    copy
        Standard scLR semantics.
    """
    if copy:
        ldata = ldata.copy()
    if method not in _VALID_METHODS:
        raise ValueError(
            f"spatial_isoform_test: unknown method={method!r} "
            f"(expected one of {_VALID_METHODS})."
        )
    if method == "glmm":
        raise NotImplementedError(
            "spatial_isoform_test: method='glmm' requires the SPLISOSM "
            "GLMM path, which is upstream-only at present. Use "
            "method='moran' (native) or 'hsic-ir' / 'hsic-ic' / 'hsic-gc' "
            "(splisosm)."
        )
    if neighbors not in ("global", "valid"):
        raise ValueError(
            f"spatial_isoform_test: neighbors={neighbors!r}; expected "
            "'global' or 'valid'."
        )
    if alternative not in ("two-sided", "greater"):
        raise ValueError(
            f"spatial_isoform_test: alternative={alternative!r}; expected "
            "'two-sided' or 'greater'."
        )
    if min_valid_cells < 0:
        raise ValueError(
            f"spatial_isoform_test: min_valid_cells={min_valid_cells}; "
            "must be >= 0."
        )
    feature_matrix = _build_feature_matrix(
        ldata, modality=modality, layer=layer, min_total_count=min_total_count,
    )
    feature_axis = _FEATURE_AXIS[modality]
    coords = _resolve_spatial_coords(
        ldata, modality=modality, spatial_key=spatial_key,
    )
    target_ad = resolve_modality(ldata, modality)
    if not feature_matrix.index.equals(target_ad.obs_names):
        raise ValueError(
            "spatial_isoform_test: feature matrix index is not aligned "
            f"with {modality}.obs_names."
        )
    if coords.shape[0] != feature_matrix.shape[0]:
        raise ValueError(
            f"spatial_isoform_test: coords shape {coords.shape} "
            f"≠ feature matrix cells {feature_matrix.shape[0]}."
        )

    rng = (
        random_state if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    seed = (
        int(random_state) if isinstance(random_state, (int, np.integer)) else None
    )

    cluster_labels = None
    if cluster_constrain is not None:
        s = resolve_obs_groups(ldata, cluster_constrain, modality=modality)
        cluster_labels = pd.Categorical(s.astype(str)).codes

    if method == _MORAN:
        result = _run_native_moran(
            feature_matrix,
            coords=coords,
            n_neighbors=n_neighbors,
            neighbors=neighbors,
            min_valid_cells=min_valid_cells,
            n_permutations=n_permutations,
            alternative=alternative,
            cluster_labels=cluster_labels,
            rng=rng,
            n_jobs=n_jobs,
        )
    else:
        # SPLISOSM takes an int seed only; draw one when the caller handed us
        # a generator, and record whatever we actually pass on.
        if seed is None:
            seed = int(rng.integers(2**31 - 1))
        # Each HSIC kernel consumes a different tensor: IR per-gene isoform
        # ratios, IC per-transcript counts, GC per-gene totals.
        arrays: dict[str, Optional[np.ndarray]] = {
            "isoform_ratio": None, "isoform_count": None, "gene_count": None,
        }
        if method == "hsic-ic":
            arrays["isoform_count"] = resolve_counts_matrix(
                resolve_modality(ldata, "transcript"), layer,
                caller="spatial_isoform_test(hsic-ic)",
                require_nonnegative_int=True,
            )
        elif method == "hsic-gc":
            arrays["gene_count"] = resolve_counts_matrix(
                resolve_modality(ldata, "gene"), layer,
                caller="spatial_isoform_test(hsic-gc)",
                require_nonnegative_int=True,
            )
        else:
            arrays["isoform_ratio"] = _build_isoform_ratio_tensor(
                ldata, layer=layer,
            )
        result = _run_splisosm(
            coords=coords, method=method, bandwidth=bandwidth,
            random_state=seed, **arrays,
        )

    if not result.empty:
        # untested features (NaN p) pass through BH unchanged and are not
        # significant
        result["p_adj"] = bh_fdr(result["p_value"].to_numpy(dtype=np.float64))
        result["significant"] = result["p_adj"] < fdr_threshold
        result = result.set_index("feature_id")
    else:
        result = pd.DataFrame(columns=[
            "method", "statistic", "p_value", "p_adj", "significant",
        ], index=pd.Index([], name="feature_id"))

    write_uns_payload(
        resolve_modality(ldata, feature_axis),
        key_added,
        params={
            "modality": modality,
            "method": method,
            "spatial_key": spatial_key,
            "layer": layer,
            "n_neighbors": n_neighbors,
            "neighbors": neighbors,
            "min_valid_cells": min_valid_cells,
            "n_permutations": n_permutations,
            "alternative": alternative,
            "cluster_constrain": cluster_constrain,
            "min_total_count": min_total_count,
            "bandwidth": bandwidth,
            "random_state": seed,
            "fdr_threshold": fdr_threshold,
            "n_jobs": n_jobs,
        },
        tables={"per_feature": result},
        source_modality=modality,
        feature_axis=feature_axis,
        summary={
            "n_features_tested": int(len(result)),
            "n_significant": int(result["significant"].sum()) if len(result) else 0,
            "method": str(method),
        },
    )
    return ldata if copy else None


def _build_isoform_ratio_tensor(
    ldata: LongData, *, layer: Optional[str],
) -> np.ndarray:
    """``(n_cells, n_genes, K_max)`` ratio tensor for HSIC-IR.

    K_max is the maximum isoforms-per-gene in the catalog; genes with
    fewer isoforms are right-padded with NaN. Cells with insufficient
    coverage on a gene get an all-NaN row for that gene.
    """
    tx_ad = resolve_modality(ldata, "transcript")
    gene_ad = resolve_modality(ldata, "gene")
    gene_groups = resolve_gene_groups(tx_ad)
    X = resolve_counts_matrix(
        tx_ad, layer, caller="spatial_isoform_test(hsic-ir)",
        require_nonnegative_int=True,
    )
    n_cells = X.shape[0]
    gene_order = list(gene_ad.var_names.astype(str))
    K_max = max(int(idx.size) for idx in gene_groups.values())
    tensor = np.full((n_cells, len(gene_order), K_max), np.nan, dtype=np.float64)
    for j, gene_id in enumerate(gene_order):
        if gene_id not in gene_groups:
            continue
        cols = gene_groups[gene_id]
        sub = X[:, cols]
        totals = sub.sum(axis=1)
        mask = totals > 0
        tensor[mask, j, :cols.size] = sub[mask] / totals[mask, None]
    return tensor
