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
     affinity='nearest_neighbors', random_state=…)`` — sklearn
     builds the KNN graph internally; no precomputed graph is passed.
   - ``agglomerative``: ``AgglomerativeClustering(n_clusters=k)``
     (default Ward linkage).
   - ``kmeans``: ``KMeans(n_clusters=k)`` — SCASL leaves KMeans
     unseeded, so ``kmeans_random_state`` defaults to ``None``; pass
     an int for reproducible labels.

Labels land in ``mod[on].obs[key_added]`` (Categorical), the
per-category colour palette in ``mod[on].uns[key_added + '_colors']``
(anndata/scanpy convention) and the call's parameters in
``mod[on].uns[key_added + '_params']``.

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

from typing import Literal, Optional

import numpy as np
import pandas as pd

from sclr._resolvers import resolve_modality
from lrdata import LongData


__all__ = ["cluster_by_splicing"]


_PALETTE = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
)


def _resolve_feature_matrix(
    ad,
    *,
    on: str,
    input_layer: str,
    indicator_layer: Optional[str],
    use_indicator_features: bool,
) -> np.ndarray:
    """Pull the dense feature matrix that goes to PCA.

    With ``use_indicator_features=True`` (SCASL canonical) the
    indicator layer is interleaved column-by-column with the imputed
    values into ``(n_cells, 2 · n_sites)``, mirroring
    ``scasl/normalize.py``'s ``mat[:, :, 0] = values;
    mat[:, :, 1] = indicator; mat.reshape(m, n * 2)``. Without it only
    the imputed values are used.

    Residual ``NaN`` in ``input_layer`` (possible only when the caller
    supplies a layer :func:`sclr.pp.knn_impute_psi` did not produce)
    is rejected rather than quietly filled — see the note in
    :func:`cluster_by_splicing`.
    """
    if input_layer not in ad.layers:
        raise ValueError(
            f"tl.cluster_by_splicing: input_layer={input_layer!r} not in "
            f"{on}.layers. Run sclr.pp.knn_impute_psi first or set "
            "auto_impute=True."
        )
    values = np.asarray(ad.layers[input_layer], dtype=np.float64)
    n_nan = int(np.isnan(values).sum())
    if n_nan:
        raise ValueError(
            f"tl.cluster_by_splicing: {on}.layers[{input_layer!r}] still "
            f"holds {n_nan} NaN value(s); PCA cannot consume them. Pass "
            "a layer produced by sclr.pp.knn_impute_psi (which fills "
            "every position), or impute them yourself — silently "
            "substituting a mean would change the clustering without "
            "telling you."
        )
    if not use_indicator_features:
        return values
    if indicator_layer is None or indicator_layer not in ad.layers:
        raise ValueError(
            "tl.cluster_by_splicing: use_indicator_features=True but "
            f"indicator_layer={indicator_layer!r} is missing from "
            f"{on}.layers. Either re-run pp.knn_impute_psi with "
            "indicator_layer_added=..., or pass "
            "use_indicator_features=False."
        )
    indicator = np.asarray(ad.layers[indicator_layer], dtype=np.float64)
    if indicator.shape != values.shape:
        raise ValueError(
            f"tl.cluster_by_splicing: layer shapes differ — "
            f"{input_layer!r}={values.shape}, "
            f"{indicator_layer!r}={indicator.shape}."
        )
    m, n = values.shape
    return np.stack([values, indicator], axis=2).reshape(m, n * 2)


def _fit_predict(
    X_pca: np.ndarray, *, cluster: str, k: int,
    random_state: int, kmeans_random_state: Optional[int],
) -> np.ndarray:
    """Run SCASL's clustering step. Imports are call-time so the
    sklearn dependency stays lazy."""
    if cluster == "spectral":
        from sklearn.cluster import SpectralClustering
        model = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            random_state=random_state,
        )
    elif cluster == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering
        model = AgglomerativeClustering(n_clusters=k)
    else:
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=k, n_init=10, random_state=kmeans_random_state)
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
    impute_random_state: Optional[int] = 0,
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
        values alone; results will differ from SCASL.
    auto_impute
        When True (default), invoke :func:`sclr.pp.knn_impute_psi`
        if ``input_layer`` is missing. Set False to require the
        caller to pre-impute.
    n_neighbors_impute, n_iter_impute, impute_random_state
        Forwarded to :func:`sclr.pp.knn_impute_psi` when the
        auto-impute step runs. ``impute_random_state=None`` leaves
        that step unseeded.
    random_state
        Seed for the PCA and for spectral clustering. Default 7
        matches SCASL ``cluster.py``. Agglomerative is deterministic;
        KMeans has its own seed below.
    kmeans_random_state
        Seed for KMeans. ``None`` (default) matches SCASL, which
        passes no seed and accepts different labellings across runs.
        ``n_init=10`` is always used, so seeding changes only the
        labelling, never the search effort.
    key_added
        ``mod[on].obs`` column for the labels (Categorical, levels
        ``sc0``…``sc{k-1}``). The matching per-category palette goes
        to ``mod[on].uns[key_added + '_colors']`` and the call's
        parameters to ``mod[on].uns[key_added + '_params']``.
    pca_key
        ``mod[on].obsm`` key for the PCA matrix.
    copy
        Standard scLR semantics.

    Raises
    ------
    ValueError
        ``on`` / ``cluster`` outside their allowed sets;
        ``input_layer`` missing with ``auto_impute=False``;
        ``input_layer`` still holding ``NaN`` (PCA has no missing-data
        model and this function will not guess a fill value);
        ``use_indicator_features=True`` with no usable
        ``indicator_layer``.
    """
    if copy:
        ldata = ldata.copy()
    if on not in ("event", "junction"):
        raise ValueError(
            f"tl.cluster_by_splicing: on={on!r} must be 'event' or 'junction'."
        )
    if cluster not in ("spectral", "agglomerative", "kmeans"):
        raise ValueError(
            f"tl.cluster_by_splicing: cluster={cluster!r} must be "
            "'spectral', 'agglomerative', or 'kmeans'."
        )

    ad = resolve_modality(ldata, on)
    if input_layer not in ad.layers:
        if not auto_impute:
            raise ValueError(
                f"tl.cluster_by_splicing: input_layer={input_layer!r} not in "
                f"{on}.layers and auto_impute=False. Run "
                "sclr.pp.knn_impute_psi(ldata, on=..., layer_added=...) first."
            )
        from sclr.pp.knn_impute_psi import knn_impute_psi
        knn_impute_psi(
            ldata, on=on, layer=None,
            layer_added=input_layer,
            indicator_layer_added=indicator_layer,
            n_neighbors=n_neighbors_impute,
            n_iter=n_iter_impute,
            random_state=impute_random_state,
        )

    features = _resolve_feature_matrix(
        ad, on=on, input_layer=input_layer,
        indicator_layer=indicator_layer,
        use_indicator_features=use_indicator_features,
    )

    from sklearn.decomposition import PCA
    # PCA dim ≤ min(n_samples-1, n_features-1) for sklearn to converge.
    max_dim = max(2, min(int(n_pca), features.shape[1] - 1, features.shape[0] - 1))
    pca = PCA(n_components=max_dim, random_state=random_state)
    X_pca = pca.fit_transform(features).astype(np.float32)
    ad.obsm[pca_key] = X_pca

    labels = _fit_predict(
        X_pca, cluster=cluster, k=k,
        random_state=random_state, kmeans_random_state=kmeans_random_state,
    )

    categories = [f"sc{i}" for i in range(int(labels.max()) + 1)]
    ad.obs[key_added] = pd.Categorical.from_codes(labels, categories=categories)
    ad.uns[f"{key_added}_colors"] = [
        _PALETTE[i % len(_PALETTE)] for i in range(len(categories))
    ]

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
