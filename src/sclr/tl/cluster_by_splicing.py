"""Cell clustering driven by the splicing landscape (SCASL).

Faithful Python port of SCASL's clustering pipeline (Xiang & Yang,
*Nat Commun* 2024; ``github.com/xryanglab/SCASL/scasl/cluster.py``)
adapted to LongData. The pipeline:

1. **PSI imputation** — :func:`sclr.pp.knn_impute_psi` produces
   a dense imputed layer and a companion NaN-indicator layer.
   When ``use_indicator_features=True`` (default, matching SCASL),
   the imputed values and the indicator are *interleaved column-by-
   column* into the (cells × 2·n_sites) feature matrix that SCASL
   feeds to PCA — the missingness pattern is informative.
2. **PCA** of the (optionally interleaved) feature matrix into
   ``mod[on].obsm[pca_key]``. Default ``n_pca=20`` matches
   ``configs/srr_demo.yaml``.
3. **Clustering** via spectral / agglomerative / kmeans, exactly
   as in ``scasl/cluster.py::make_cluster_labels``:

   - ``spectral``: ``SpectralClustering(n_clusters=k,
     affinity='nearest_neighbors', random_state=7)`` — sklearn
     builds the KNN graph internally; we do NOT pass a precomputed
     one (the previous draft did, which changed cluster outputs).
   - ``agglomerative``: ``AgglomerativeClustering(n_clusters=k)``
     (default Ward linkage).
   - ``kmeans``: ``KMeans(n_clusters=k)`` — SCASL does not seed
     KMeans, so neither do we by default; pass an explicit
     ``random_state`` for reproducibility.

Labels land in ``mod[on].obs[key_added]`` (Categorical) plus a
companion ``mod[on].obs[key_added + '_colors']`` palette in scanpy
style.

Notes on deviations from SCASL
------------------------------
* SCASL's ``cluster`` function has an unused Calinski-Harabasz
  search over ``range(2, max_n_cluster+1)`` — the search runs but
  the final call always uses ``max_n_cluster`` (see
  ``scasl/cluster.py`` line 141). We expose ``k`` directly so users
  pick the cluster count explicitly; the CH search loop is omitted
  as dead code.
* SCASL also runs UMAP / TSNE for 2D visualisation coordinates.
  We separate concerns: clustering lives here, visualisation goes
  through ``sclr.pl.umap`` (which delegates to scanpy).
"""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._constants import EVENT, JUNCTION
from sclr._exceptions import ValidationError
from sclr._resolvers import resolve_modality
from sclr.core.longdata import LongData


__all__ = ["cluster_by_splicing"]


_PALETTE_FALLBACK = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
)


def _ensure_imputed(
    ldata: LongData,
    *,
    on: str,
    input_layer: str,
    indicator_layer: Optional[str],
    n_neighbors_impute: int,
    n_iter_impute: int,
    impute_random_state: Union[int, None],
) -> None:
    """If the requested imputed layer is missing, run
    :func:`sclr.pp.knn_impute_psi` with sensible defaults. Idempotent
    when the layer already exists."""
    ad = resolve_modality(ldata, on)
    if input_layer in ad.layers:
        return
    from sclr.pp.knn_impute_psi import knn_impute_psi
    knn_impute_psi(
        ldata, on=on, layer=None,
        layer_added=input_layer,
        indicator_layer_added=indicator_layer,
        n_neighbors=n_neighbors_impute,
        n_iter=n_iter_impute,
        random_state=impute_random_state if impute_random_state is not None else 0,
    )


def _interleave_value_and_indicator(
    values: np.ndarray, indicator: np.ndarray,
) -> np.ndarray:
    """Build SCASL's ``(n_cells, 2 · n_sites)`` interleaved matrix.

    Mirrors ``scasl/normalize.py`` lines 107-110::

        mat = np.zeros((m, n, 2))
        mat[:, :, 0] = df_fillna.values.T * 1
        mat[:, :, 1] = indicator.values.T * 1
        mat = mat.reshape((m, n * 2))

    Column layout: ``[value_0, indicator_0, value_1, indicator_1, ...]``.
    """
    if values.shape != indicator.shape:
        raise ValidationError(
            f"_interleave: shapes differ — values={values.shape}, "
            f"indicator={indicator.shape}."
        )
    m, n = values.shape
    stacked = np.zeros((m, n, 2), dtype=np.float64)
    stacked[:, :, 0] = values
    stacked[:, :, 1] = indicator
    return stacked.reshape(m, n * 2)


def _resolve_feature_matrix(
    ldata: LongData,
    *,
    on: str,
    input_layer: str,
    indicator_layer: Optional[str],
    use_indicator_features: bool,
) -> np.ndarray:
    """Pull the dense feature matrix that goes to PCA.

    With ``use_indicator_features=True`` (SCASL canonical), the
    indicator layer is required and is interleaved with the imputed
    values. Without it, only the imputed values are used (the
    previous scLR draft's behaviour).
    """
    ad = resolve_modality(ldata, on)
    if input_layer not in ad.layers:
        raise ValidationError(
            f"cluster_by_splicing: input_layer={input_layer!r} not in "
            f"{on}.layers. Run sclr.pp.knn_impute_psi first or set "
            "auto_impute=True."
        )
    imputed = np.asarray(ad.layers[input_layer], dtype=np.float64)
    if np.isnan(imputed).any():
        col_means = np.nanmean(imputed, axis=0)
        col_means = np.where(np.isnan(col_means), 0.5, col_means)
        idx = np.where(np.isnan(imputed))
        imputed = imputed.copy()
        imputed[idx] = col_means[idx[1]]
    if not use_indicator_features:
        return imputed
    if indicator_layer is None or indicator_layer not in ad.layers:
        raise ValidationError(
            "cluster_by_splicing: use_indicator_features=True but "
            f"indicator_layer={indicator_layer!r} is missing from "
            f"{on}.layers. Either re-run pp.knn_impute_psi with "
            "indicator_layer_added=..., or pass "
            "use_indicator_features=False."
        )
    indicator = np.asarray(ad.layers[indicator_layer], dtype=np.float64)
    return _interleave_value_and_indicator(imputed, indicator)


def _cluster_spectral_scasl(
    X_pca: np.ndarray, *, k: int, random_state: int,
) -> np.ndarray:
    """Spectral clustering with SCASL's exact constructor.

    ``SpectralClustering(n_clusters=k, affinity='nearest_neighbors',
    random_state=random_state)`` — sklearn builds its own KNN graph
    (default ``n_neighbors=10``). We do NOT pass a precomputed graph;
    matching SCASL ``cluster.py`` line 35.
    """
    from sklearn.cluster import SpectralClustering
    model = SpectralClustering(
        n_clusters=k,
        affinity="nearest_neighbors",
        random_state=random_state,
    )
    return model.fit_predict(X_pca)


def _cluster_agglomerative_scasl(
    X_pca: np.ndarray, *, k: int,
) -> np.ndarray:
    """Agglomerative clustering with SCASL's exact constructor
    (default Ward linkage)."""
    from sklearn.cluster import AgglomerativeClustering
    model = AgglomerativeClustering(n_clusters=k)
    return model.fit_predict(X_pca)


def _cluster_kmeans_scasl(
    X_pca: np.ndarray, *, k: int, random_state: Optional[int],
) -> np.ndarray:
    """K-Means clustering. SCASL passes no ``random_state`` — neither
    do we by default. Callers that need reproducible labels can pass
    an explicit ``random_state``."""
    from sklearn.cluster import KMeans
    if random_state is None:
        model = KMeans(n_clusters=k)
    else:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    return model.fit_predict(X_pca)


def cluster_by_splicing(
    ldata: LongData,
    *,
    on: Literal["event", "junction"] = "event",
    cluster: Literal["spectral", "agglomerative", "kmeans"] = "spectral",
    k: int = 5,
    n_pca: int = 20,
    input_layer: str = "psi_imputed",
    indicator_layer: Optional[str] = "psi_observed_mask",
    use_indicator_features: bool = True,
    auto_impute: bool = True,
    n_neighbors_impute: int = 5,
    n_iter_impute: int = 3,
    impute_random_state: Union[int, None] = 0,
    random_state: int = 7,
    kmeans_random_state: Optional[int] = None,
    key_added: str = "splicing_cluster",
    pca_key: str = "X_splicing_pca",
    copy: bool = False,
) -> Optional[LongData]:
    """Cluster cells by their splicing landscape (SCASL pipeline).

    Parameters
    ----------
    ldata
        Container with an ``event`` (preferred) or ``junction``
        modality.
    on
        Modality to cluster on. ``"event"`` uses PSI; ``"junction"``
        uses the configured proportion / CLR layer.
    cluster
        ``"spectral"`` (default; SCASL canonical) — sklearn's
        ``SpectralClustering(affinity='nearest_neighbors')``.
        ``"agglomerative"`` — Ward linkage on PCA coords.
        ``"kmeans"`` — KMeans on PCA coords; fastest but assumes
        roughly spherical clusters.
    k
        Number of clusters.
    n_pca
        PCA components retained. Default 20 matches SCASL
        ``configs/srr_demo.yaml`` (``cluster.pca_dimension``).
    input_layer
        Layer name read from ``mod[on].layers``. Default
        ``"psi_imputed"`` (the canonical SCASL output of
        :func:`sclr.pp.knn_impute_psi`).
    indicator_layer
        Layer name for the originally-NaN indicator. Required when
        ``use_indicator_features=True``. Default ``"psi_observed_mask"``
        matches :func:`sclr.pp.knn_impute_psi`.
    use_indicator_features
        When True (default, SCASL canonical), the indicator layer is
        interleaved column-by-column with the imputed layer before
        PCA — the missingness pattern is informative for splicing-
        landscape clustering. Pass False to PCA-reduce the imputed
        values alone (legacy behaviour; results will differ from
        SCASL).
    auto_impute
        When True (default), invoke :func:`sclr.pp.knn_impute_psi`
        if ``input_layer`` is missing. Set False to require the
        caller to pre-impute.
    n_neighbors_impute, n_iter_impute, impute_random_state
        Forwarded to the auto-impute step.
    random_state
        Seed for spectral clustering. Default 7 matches SCASL
        ``cluster.py`` line 35. Agglomerative is deterministic.
    kmeans_random_state
        Optional seed for KMeans. ``None`` (default) matches SCASL,
        which passes no seed and accepts different labellings across
        runs.
    key_added
        Column name to write into ``mod[on].obs``. A companion
        ``mod[on].obs[key_added + '_colors']`` list is written
        (scanpy convention).
    pca_key
        ``mod[on].obsm`` key for the PCA matrix.
    copy
        Standard scLR semantics.
    """
    if copy:
        ldata = ldata.copy()
    if on not in (EVENT, JUNCTION):
        raise ValidationError(
            f"tl.cluster_by_splicing: on={on!r} must be 'event' or 'junction'."
        )
    if cluster not in ("spectral", "agglomerative", "kmeans"):
        raise ValidationError(
            f"tl.cluster_by_splicing: cluster={cluster!r} must be "
            "'spectral', 'agglomerative', or 'kmeans'."
        )

    ad = resolve_modality(ldata, on)
    if input_layer not in ad.layers:
        if not auto_impute:
            raise ValidationError(
                f"tl.cluster_by_splicing: input_layer={input_layer!r} not in "
                f"{on}.layers and auto_impute=False. Run "
                "sclr.pp.knn_impute_psi(ldata, on=..., layer_added=...) first."
            )
        _ensure_imputed(
            ldata, on=on, input_layer=input_layer,
            indicator_layer=indicator_layer,
            n_neighbors_impute=n_neighbors_impute,
            n_iter_impute=n_iter_impute,
            impute_random_state=impute_random_state,
        )

    features = _resolve_feature_matrix(
        ldata, on=on, input_layer=input_layer,
        indicator_layer=indicator_layer,
        use_indicator_features=use_indicator_features,
    )

    from sklearn.decomposition import PCA
    # PCA dim ≤ min(n_samples-1, n_features-1) for sklearn to converge.
    max_dim = max(2, min(int(n_pca), features.shape[1] - 1, features.shape[0] - 1))
    pca = PCA(n_components=max_dim, random_state=random_state)
    X_pca = pca.fit_transform(features).astype(np.float32)
    ad.obsm[pca_key] = X_pca

    if cluster == "spectral":
        labels = _cluster_spectral_scasl(X_pca, k=k, random_state=random_state)
    elif cluster == "agglomerative":
        labels = _cluster_agglomerative_scasl(X_pca, k=k)
    else:
        labels = _cluster_kmeans_scasl(
            X_pca, k=k, random_state=kmeans_random_state,
        )

    cat = pd.Categorical(
        [f"sc{int(lab)}" for lab in labels],
        categories=[f"sc{i}" for i in range(int(labels.max()) + 1)],
        ordered=False,
    )
    ad.obs[key_added] = cat
    ad.obs[f"{key_added}_colors"] = list(
        _PALETTE_FALLBACK[i % len(_PALETTE_FALLBACK)]
        for i in cat.codes
    )

    ad.uns[f"{key_added}_params"] = {
        "on": str(on),
        "cluster": str(cluster),
        "k": int(k),
        "n_pca": int(max_dim),
        "input_layer": str(input_layer),
        "indicator_layer": (
            str(indicator_layer) if indicator_layer is not None else None
        ),
        "use_indicator_features": bool(use_indicator_features),
        "auto_impute": bool(auto_impute),
        "random_state": int(random_state),
        "kmeans_random_state": (
            int(kmeans_random_state) if kmeans_random_state is not None else None
        ),
        "pca_key": str(pca_key),
    }
    return ldata if copy else None
