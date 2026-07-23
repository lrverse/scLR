"""Spatial autocorrelation of isoform / event / junction usage.

Tests whether per-feature splicing values vary in a **spatially
non-random** way across a tissue, given coordinates in
``mod[modality].obsm[spatial_key]``. Two implementation paths:

- ``method='moran'`` (default, native) — Moran's I with permutation
  null on a K-nearest-neighbour spatial weight matrix. NaN-tolerant.
  Optional cluster-aware permutation (per Slide-tags [49]) constrains
  the shuffle to within-cell-type, stripping global cell-type spatial
  patterns from the p-value.
- ``method='hsic-ir' / 'hsic-ic' / 'hsic-gc' / 'glmm'`` — delegated to
  :mod:`sclr.ext.splisosm` (the published SPLISOSM implementation,
  Su et al. Nat Biotech 2026). Requires the optional ``[spatial]``
  extras; raises ``ImportError`` with install hint if missing — no
  silent fallback.

Storage: results land on the **feature-axis** modality (``gene`` for
HSIC-IR on transcripts grouped by gene; ``event`` for event-level
tests; ``junction`` for junction-level tests).
"""

from __future__ import annotations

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
from sclr._stats._fdr import bh_fdr
from sclr._stats._spatial import (
    knn_spatial_weights,
    morans_I_permutation_p,
)
from sclr._stats._topology import (
    dominant_fraction_matrix,
    dominant_tx_per_gene,
)
from lrdata import LongData


__all__ = ["spatial_isoform_test"]


_MORAN = "moran"
_HSIC_METHODS = ("hsic-ir", "hsic-ic", "hsic-gc")
_VALID_METHODS = (_MORAN, *_HSIC_METHODS, "glmm")


def _build_feature_matrix(
    ldata: LongData, *, modality: str, group_iso_by: Optional[str],
    layer: Optional[str], min_total_count: int,
) -> tuple[pd.DataFrame, str]:
    """Build the (cells × features) matrix appropriate for spatial Moran.

    Returns
    -------
    (feature_matrix, feature_axis)
        ``feature_axis`` is the modality on which the result should
        be stored (gene for transcript-grouped tests; event / junction
        otherwise).
    """
    if modality == "transcript":
        tx_ad = resolve_modality(ldata, "transcript")
        gene_groups = resolve_gene_groups(tx_ad)
        gene_ad = resolve_modality(ldata, "gene")
        dom = dominant_tx_per_gene(
            tx_ad, counts_layer=layer, gene_groups=gene_groups,
        )
        fm = dominant_fraction_matrix(
            tx_ad, counts_layer=layer, gene_groups=gene_groups,
            dominant_tx=dom, min_total_count=min_total_count,
            genes=list(gene_ad.var_names),
        )
        return fm, "gene"
    if modality == "event":
        ad = resolve_modality(ldata, "event")
        X = ad.X if layer is None else ad.layers[layer]
        arr = X.toarray() if sp.issparse(X) else np.asarray(X)
        fm = pd.DataFrame(
            np.asarray(arr, dtype=np.float64),
            index=ad.obs_names, columns=ad.var_names,
        )
        return fm, "event"
    if modality == "junction":
        ad = resolve_modality(ldata, "junction")
        if layer is None:
            X = ad.X
        else:
            X = ad.layers[layer]
        arr = X.toarray() if sp.issparse(X) else np.asarray(X)
        fm = pd.DataFrame(
            np.asarray(arr, dtype=np.float64),
            index=ad.obs_names, columns=ad.var_names,
        )
        return fm, "junction"
    raise ValueError(
        f"spatial_isoform_test: unsupported modality={modality!r}."
    )


def _resolve_spatial_coords(
    ldata: LongData, *, modality: str, spatial_key: str,
) -> np.ndarray:
    """Extract a (n_cells, 2) coordinate matrix from the obsm slot.

    Per Principle 12 the function never fabricates coordinates; if
    ``spatial_key`` is absent in both the modality and the top-level
    LongData obsm, it raises with a precise error.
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


def _run_native_moran(
    feature_matrix: pd.DataFrame,
    *,
    coords: np.ndarray,
    n_neighbors: int,
    n_permutations: int,
    cluster_labels: Optional[np.ndarray],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Per-feature Moran's I + permutation p-value."""
    W = knn_spatial_weights(coords, k=n_neighbors, row_normalize=True)
    rows = []
    for feature_id in feature_matrix.columns:
        x = feature_matrix[feature_id].to_numpy(dtype=np.float64)
        I_obs, p = morans_I_permutation_p(
            x, W=W, n_permutations=n_permutations,
            rng=rng, cluster_labels=cluster_labels,
        )
        rows.append({
            "feature_id": str(feature_id),
            "method": "moran",
            "statistic": float(I_obs),
            "p_value": float(p),
            "n_valid": int((~np.isnan(x)).sum()),
        })
    return pd.DataFrame(rows)


def _run_splisosm(
    feature_matrix: pd.DataFrame,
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

    SPLISOSM owns the kernel arithmetic — we just adapt the result
    table to the scLR canonical column shape.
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
        if raw.index.name and raw.index.name in ("feature_id", "gene_id", "event_id"):
            raw = raw.reset_index().rename(columns={raw.index.name: "feature_id"})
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
    raw = raw[[c for c in keep if c in raw.columns]]
    return raw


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
    n_permutations: int = 1000,
    cluster_constrain: Optional[str] = None,
    min_total_count: int = 3,
    bandwidth: Optional[float] = None,
    random_state: Union[int, np.random.Generator] = 0,
    fdr_threshold: float = 0.05,
    key_added: str = "spatial_isoform_test",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-feature spatial autocorrelation of isoform / event / junction usage.

    Parameters
    ----------
    modality
        ``"transcript"`` (default) — aggregate per-gene dominant-tx
        fraction, test per gene (feature axis = gene). ``"event"`` —
        PSI per event (feature axis = event). ``"junction"`` —
        per-junction proportion / CLR (feature axis = junction).
    method
        ``"moran"`` (default) — native Moran's-I with KNN weights.
        ``"hsic-ir"`` / ``"hsic-ic"`` / ``"hsic-gc"`` / ``"glmm"`` —
        delegated to SPLISOSM via :mod:`sclr.ext.splisosm`. Requires
        the ``[spatial]`` extras.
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
    n_permutations
        Permutations for the moran null distribution. SPLISOSM has its
        own analytical null.
    cluster_constrain
        Optional ``obs`` column whose labels constrain the moran
        permutation (per-cluster shuffle, Slide-tags [49] style).
    min_total_count
        Per-(cell, gene) total threshold below which the dominant-tx
        fraction is NaN (transcript mode only).
    bandwidth
        SPLISOSM kernel bandwidth; ``None`` uses the package default.
    random_state
        Seed (int) or pre-built generator.
    fdr_threshold
        BH-FDR threshold for the ``significant`` column.
    key_added
        Result key under the feature-axis modality's ``uns``.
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
    feature_matrix, feature_axis = _build_feature_matrix(
        ldata, modality=modality, group_iso_by="gene",
        layer=layer, min_total_count=min_total_count,
    )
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
        np.random.default_rng(random_state)
        if not isinstance(random_state, np.random.Generator) else random_state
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
            n_permutations=n_permutations,
            cluster_labels=cluster_labels,
            rng=rng,
        )
    elif method in _HSIC_METHODS:
        # Build the right tensor depending on the kernel; HSIC-IR needs
        # per-gene isoform ratios, HSIC-IC needs per-transcript counts,
        # HSIC-GC needs per-gene totals.
        if method == "hsic-ic":
            tx_ad = resolve_modality(ldata, "transcript")
            isoform_count = resolve_counts_matrix(
                tx_ad, layer, caller="spatial_isoform_test(hsic-ic)",
                require_nonnegative_int=True,
            )
            result = _run_splisosm(
                feature_matrix, coords=coords, method=method,
                isoform_count=isoform_count, isoform_ratio=None,
                gene_count=None, bandwidth=bandwidth,
                random_state=int(random_state) if isinstance(random_state, int) else 0,
            )
        elif method == "hsic-gc":
            gene_ad = resolve_modality(ldata, "gene")
            gene_count = resolve_counts_matrix(
                gene_ad, layer, caller="spatial_isoform_test(hsic-gc)",
                require_nonnegative_int=True,
            )
            result = _run_splisosm(
                feature_matrix, coords=coords, method=method,
                isoform_count=None, isoform_ratio=None,
                gene_count=gene_count, bandwidth=bandwidth,
                random_state=int(random_state) if isinstance(random_state, int) else 0,
            )
        else:  # hsic-ir
            # SPLISOSM's HSIC-IR expects (n_cells, n_genes, K_max) ratio
            # tensor with NaN for missing slots — building this is the
            # caller's responsibility when not in transcript mode.
            isoform_ratio = _build_isoform_ratio_tensor(ldata, layer=layer)
            result = _run_splisosm(
                feature_matrix, coords=coords, method=method,
                isoform_count=None, isoform_ratio=isoform_ratio,
                gene_count=None, bandwidth=bandwidth,
                random_state=int(random_state) if isinstance(random_state, int) else 0,
            )
    else:  # glmm
        raise NotImplementedError(
            "spatial_isoform_test: method='glmm' requires the SPLISOSM "
            "GLMM path, which is upstream-only at present. Use "
            "method='moran' (native) or 'hsic-ir' / 'hsic-ic' / 'hsic-gc' "
            "(splisosm)."
        )

    if not result.empty:
        result["p_adj"] = bh_fdr(result["p_value"].to_numpy())
        result["significant"] = (
            (result["p_adj"] < fdr_threshold).fillna(False)
        )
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
            "n_permutations": n_permutations,
            "cluster_constrain": cluster_constrain,
            "min_total_count": min_total_count,
            "bandwidth": bandwidth,
            "random_state": (
                int(random_state) if isinstance(random_state, int) else None
            ),
            "fdr_threshold": fdr_threshold,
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
        # Ratios for cells with any coverage, NaN otherwise
        tensor[mask, j, :cols.size] = sub[mask] / totals[mask, None]
    return tensor
