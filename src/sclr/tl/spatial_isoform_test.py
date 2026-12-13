"""Spatial autocorrelation of isoform, event or junction usage.

``method='moran'`` is Moran's I on a K-nearest-neighbour graph with a
permutation null, NaN-tolerant and optionally constrained to shuffle
within clusters; the ``hsic-*`` methods are the SPLISOSM kernels via
:mod:`sclr.ext.splisosm` (needs the ``[spatial]`` extra).
"""

from __future__ import annotations

import itertools
import os
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import (
    dense_subframe,
    require_layer,
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._spatial import knn_spatial_weights, morans_I_permutation_p
from sclr._stats._testing import _run_chunks, bh_fdr
from sclr._stats._usage import dominant_fraction

__all__ = ["spatial_isoform_test"]

_HSIC_METHODS = ("hsic-ir", "hsic-ic", "hsic-gc")
#: tested modality → modality the result is stored on
_RESULT_MODALITY = {"transcript": "gene", "event": "event", "junction": "junction"}
_COLS = ["feature_id", "statistic", "p_value", "n_valid"]


def spatial_isoform_test(  # noqa: PLR0913
    ldata: LongData,
    *,
    modality: Literal["transcript", "event", "junction"] = "transcript",
    method: Literal["moran", "hsic-ir", "hsic-ic", "hsic-gc"] = "moran",
    spatial_key: str = "spatial",
    layer: str | None = None,
    n_neighbors: int = 10,
    neighbors: Literal["valid", "global"] = "valid",
    min_valid_cells: int = 0,
    n_permutations: int = 1000,
    alternative: Literal["two-sided", "greater"] = "two-sided",
    cluster_constrain: str | None = None,
    min_total_count: int = 3,
    random_state: int | np.random.Generator = 0,
    fdr_threshold: float = 0.05,
    n_jobs: int = 1,
    key_added: str = "spatial_isoform_test",
    copy: bool = False,
) -> LongData | None:
    """Per-feature spatial autocorrelation of isoform / event / junction usage.

    Parameters
    ----------
    ldata
        Container with coordinates in ``obsm[spatial_key]`` of the tested
        modality, ``ldata`` itself or ``mod['gene']``.
    modality
        ``"transcript"`` tests each gene's dominant-transcript fraction
        (result on ``mod['gene']``); ``"event"`` tests ψ and
        ``"junction"`` the chosen layer (result on that modality).
    method
        ``"moran"``, or one of the SPLISOSM kernels ``"hsic-ir"`` /
        ``"hsic-ic"`` / ``"hsic-gc"``.
    spatial_key
        ``obsm`` key of the coordinates.
    layer
        Transcript count layer, event ψ layer or junction ratio layer;
        ``None`` reads ``.X``.
    n_neighbors
        ``k`` of the KNN graph (moran).
    neighbors
        ``"valid"`` builds the graph per feature over its non-NaN cells,
        which keeps ``k`` informative neighbours when a feature is
        measured in few cells, and gives NaN to a feature measured in
        ``n_neighbors`` cells or fewer (it does not enter BH); ``"global"``
        builds one graph over every cell and evaluates each feature on the
        sub-graph of its non-NaN cells. The two agree when every cell
        measures the feature (moran).
    min_valid_cells
        Features with fewer non-NaN cells get NaN and do not enter BH (moran).
    n_permutations
        Permutations of the moran null.
    alternative
        ``"two-sided"``, or ``"greater"`` for positive autocorrelation
        only (``I ≤ 0`` gives ``p = 1``) (moran).
    cluster_constrain
        ``obs`` column whose labels confine the permutation to a
        within-cluster shuffle (moran).
    min_total_count
        Per-(cell, gene) count floor below which the dominant fraction is NaN.
    random_state
        Seed or :class:`numpy.random.Generator`; results are identical
        for any ``n_jobs``.
    fdr_threshold
        BH threshold of ``significant``.
    n_jobs
        Worker processes over features (moran); ``-1`` uses every CPU.
    key_added, copy
        ``uns`` key of the result; return a modified copy.

    Returns
    -------
    ``None``, or the modified copy when ``copy=True``. Writes
    ``uns[key_added]`` on the result modality with table ``per_feature``
    indexed by ``feature_id``: ``statistic``, ``p_value``, ``n_valid``
    (moran), ``p_adj`` and ``significant``.
    """
    if copy:
        ldata = ldata.copy()
    if method != "moran" and method not in _HSIC_METHODS:
        msg = f"method={method!r}; expected 'moran' or one of {_HSIC_METHODS}."
        raise ValueError(msg)
    if neighbors not in ("valid", "global"):
        msg = f"neighbors={neighbors!r}; expected 'valid' or 'global'."
        raise ValueError(msg)
    if alternative not in ("two-sided", "greater"):
        msg = f"alternative={alternative!r}; expected 'two-sided' or 'greater'."
        raise ValueError(msg)
    feature_matrix = _feature_matrix(ldata, modality, layer, min_total_count)
    coords = _spatial_coords(ldata, modality, spatial_key)
    if coords.shape[0] != feature_matrix.shape[0]:
        msg = f"coords shape {coords.shape} does not match {feature_matrix.shape[0]} cells."
        raise ValueError(msg)
    rng = (
        random_state if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    seed = int(random_state) if isinstance(random_state, (int, np.integer)) else None
    cluster_labels = None
    if cluster_constrain is not None:
        s = resolve_obs_groups(ldata, cluster_constrain, modality=modality)
        cluster_labels = pd.Categorical(s.astype(str)).codes

    if method == "moran":
        result = _run_moran(
            feature_matrix, coords=coords, n_neighbors=n_neighbors, neighbors=neighbors,
            min_valid_cells=min_valid_cells, n_permutations=n_permutations,
            alternative=alternative, cluster_labels=cluster_labels, rng=rng, n_jobs=n_jobs,
        )
    else:
        if seed is None:
            seed = int(rng.integers(2**31 - 1))
        result = _run_splisosm(ldata, coords=coords, method=method, layer=layer, random_state=seed)
    result = result.set_index("feature_id")
    result["p_adj"] = bh_fdr(result["p_value"].to_numpy(dtype=np.float64))
    result["significant"] = result["p_adj"] < fdr_threshold
    write_uns_payload(
        ldata.require(_RESULT_MODALITY[modality]), key_added,
        params={
            "modality": modality, "method": method, "spatial_key": spatial_key, "layer": layer,
            "n_neighbors": n_neighbors, "neighbors": neighbors, "min_valid_cells": min_valid_cells,
            "n_permutations": n_permutations, "alternative": alternative,
            "cluster_constrain": cluster_constrain, "min_total_count": min_total_count,
            "random_state": seed, "fdr_threshold": fdr_threshold, "n_jobs": n_jobs,
        },
        tables={"per_feature": result},
        summary={"n_features_tested": len(result), "n_significant": int(result["significant"].sum())},
    )
    return ldata if copy else None


def _feature_matrix(ldata, modality, layer, min_total_count) -> pd.DataFrame:
    """Cells × features: per-gene dominant fraction for ``transcript``, the modality's own matrix otherwise."""
    if modality == "transcript":
        tx_ad = ldata.require("transcript")
        _, frac = dominant_fraction(
            tx_ad, counts_layer=layer, gene_groups=resolve_gene_groups(tx_ad),
            min_total_count=min_total_count, genes=list(ldata.require("gene").var_names),
        )
        return frac
    if modality in ("event", "junction"):
        ad = ldata.require(modality)
        return dense_subframe(ad, require_layer(ad, layer, modality=modality), ad.var_names)
    msg = f"modality={modality!r}; expected 'transcript', 'event' or 'junction'."
    raise ValueError(msg)


def _spatial_coords(ldata, modality, spatial_key) -> np.ndarray:
    """``(n_cells, 2)`` coordinates from the modality, the container or ``mod['gene']``."""
    for obsm in (ldata.require(modality).obsm, ldata.obsm, ldata.require("gene").obsm):
        if spatial_key in obsm:
            coords = np.asarray(obsm[spatial_key], dtype=np.float64)
            if coords.ndim != 2 or coords.shape[1] < 2:
                msg = f"obsm[{spatial_key!r}] must be (n_cells, >= 2); got {coords.shape}."
                raise ValueError(msg)
            return coords[:, :2]
    msg = (
        f"spatial_key={spatial_key!r} not found in {modality}.obsm, ldata.obsm or gene.obsm; "
        "attach coordinates or run pp.mirror_obsm."
    )
    raise ValueError(msg)


def _moran_one(  # noqa: PLR0913
    feature_id: str, x: np.ndarray, *, seed: int, coords, W_global, n_neighbors, neighbors,
    min_valid_cells, n_permutations, alternative, cluster_labels,
) -> tuple:
    finite = ~np.isnan(x)
    n_valid = int(finite.sum())
    rng = np.random.default_rng(seed)
    if n_valid < max(min_valid_cells, 3) or (neighbors == "valid" and n_valid <= n_neighbors):
        I_obs, p = float("nan"), float("nan")
    elif neighbors == "global":
        I_obs, p = morans_I_permutation_p(
            x, W=W_global, n_permutations=n_permutations, rng=rng,
            cluster_labels=cluster_labels, alternative=alternative,
        )
    else:
        I_obs, p = morans_I_permutation_p(
            x[finite], W=knn_spatial_weights(coords[finite], k=n_neighbors),
            n_permutations=n_permutations, rng=rng,
            cluster_labels=None if cluster_labels is None else np.asarray(cluster_labels)[finite],
            alternative=alternative,
        )
    return str(feature_id), float(I_obs), float(p), n_valid


def _moran_chunk(feature_ids, X, seeds, kw) -> list[tuple]:
    return [_moran_one(fid, X[:, j], seed=int(seeds[j]), **kw) for j, fid in enumerate(feature_ids)]


def _run_moran(
    feature_matrix: pd.DataFrame, *, coords, n_neighbors, neighbors, min_valid_cells,
    n_permutations, alternative, cluster_labels, rng, n_jobs,
) -> pd.DataFrame:
    """Moran's I and permutation p per feature; every feature draws its own seed up front."""
    W_global = knn_spatial_weights(coords, k=n_neighbors) if neighbors == "global" else None
    ids = [str(c) for c in feature_matrix.columns]
    X = np.ascontiguousarray(feature_matrix.to_numpy(dtype=np.float64))
    seeds = rng.integers(0, 2**32 - 1, size=len(ids))
    kw = {
        "coords": coords, "W_global": W_global, "n_neighbors": n_neighbors, "neighbors": neighbors,
        "min_valid_cells": min_valid_cells, "n_permutations": n_permutations,
        "alternative": alternative, "cluster_labels": cluster_labels,
    }
    n_workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    n_chunks = 1 if n_workers == 1 else max(1, min(len(ids), n_workers * 4))
    bounds = np.linspace(0, len(ids), n_chunks + 1).astype(int)
    tasks = [(ids[a:b], X[:, a:b], seeds[a:b]) for a, b in itertools.pairwise(bounds) if b > a]
    rows = [r for part in _run_chunks(_moran_chunk, tasks, n_workers, kw) for r in part]
    return pd.DataFrame(rows, columns=_COLS)


def _run_splisosm(ldata, *, coords, method, layer, random_state) -> pd.DataFrame:
    """SPLISOSM HSIC test via :func:`sclr.ext.splisosm.hsic_test`, reshaped to ``feature_id`` / ``statistic`` / ``p_value``."""
    from sclr.ext.splisosm import hsic_test

    tx_ad = ldata.require("transcript")
    arrays = {}
    if method == "hsic-ic":
        arrays["isoform_count"] = resolve_counts_matrix(tx_ad, layer)
    elif method == "hsic-gc":
        arrays["gene_count"] = resolve_counts_matrix(ldata.require("gene"), layer)
    else:
        arrays["isoform_ratio"] = _isoform_ratio_tensor(ldata, layer)
    raw = hsic_test(coords, kernel=method, random_state=random_state, **arrays)
    if "feature_id" not in raw.columns:
        if raw.index.name not in ("feature_id", "gene_id", "event_id"):
            msg = "splisosm output carries no feature id (column 'feature_id' or an index named feature_id / gene_id / event_id)."
            raise ValueError(msg)
        raw = raw.reset_index().rename(columns={raw.index.name: "feature_id"})
    raw = raw.rename(columns={"pvalue": "p_value", "stat": "statistic"})
    if "p_value" not in raw.columns:
        msg = "splisosm output lacks a 'p_value' / 'pvalue' column."
        raise ValueError(msg)
    return raw.reindex(columns=["feature_id", "statistic", "p_value"])


def _isoform_ratio_tensor(ldata, layer) -> np.ndarray:
    """``(n_cells, n_genes, K_max)`` within-gene ratios for HSIC-IR; NaN-padded, NaN where the gene total is 0."""
    tx_ad, gene_ad = ldata.require("transcript"), ldata.require("gene")
    gene_groups = resolve_gene_groups(tx_ad)
    X = resolve_counts_matrix(tx_ad, layer)
    genes = list(gene_ad.var_names.astype(str))
    K_max = max(int(idx.size) for idx in gene_groups.values())
    tensor = np.full((X.shape[0], len(genes), K_max), np.nan, dtype=np.float64)
    for j, gene_id in enumerate(genes):
        if gene_id in gene_groups:
            sub = X[:, gene_groups[gene_id]]
            totals = sub.sum(axis=1)
            mask = totals > 0
            tensor[mask, j, : sub.shape[1]] = sub[mask] / totals[mask, None]
    return tensor
