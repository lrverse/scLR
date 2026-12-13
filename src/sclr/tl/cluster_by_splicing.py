"""Cell clustering on the splicing landscape (SCASL; Xiang & Yang 2024)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
from sklearn import cluster as sk_cluster
from sklearn.decomposition import PCA

from sclr._resolvers import require_layer

__all__ = ["cluster_by_splicing"]


def cluster_by_splicing(  # noqa: PLR0913 -- retain existing API while exposing the spectral graph size
    ldata: LongData,
    *,
    on: Literal["event", "junction"] = "event",
    cluster: Literal["spectral", "agglomerative", "kmeans"] = "spectral",
    k: int = 5,
    n_pca: int = 20,
    n_neighbors: int = 10,
    layer: str = "psi_imputed",
    indicator_layer: str | None = "psi_observed_mask",
    random_state: int = 7,
    key_added: str = "splicing_cluster",
    copy: bool = False,
) -> LongData | None:
    """Cluster cells on imputed PSI (SCASL ``cluster.py``).

    PCA of the imputed layer, interleaved column by column with the
    missingness indicator, then spectral, agglomerative or k-means
    clustering. Run :func:`sclr.pp.knn_impute_psi` first.

    Parameters
    ----------
    ldata
        Container with the ``on`` modality.
    on
        ``"event"`` or ``"junction"``.
    cluster
        ``"spectral"`` (``SpectralClustering(affinity="nearest_neighbors")``),
        ``"agglomerative"`` (Ward) or ``"kmeans"``.
    k
        Number of clusters.
    n_pca
        PCA components (SCASL: 20).
    n_neighbors
        Neighbors in the spectral affinity graph, including the cell itself
        (SCASL default: 10). Only used for ``cluster="spectral"``; must be
        between 1 and the number of cells. A disconnected graph triggers
        scikit-learn's warning. Inspect whether its components reflect real
        groups or sparse sampling before changing this value; cells are not
        automatically linked across components.
    layer
        Imputed layer on ``mod[on]``.
    indicator_layer
        Layer marking originally missing entries; ``None`` clusters on the
        values alone.
    random_state
        Seeds the PCA and the clustering (SCASL: 7).
    key_added
        ``mod[on].obs`` column for the labels (categories ``sc0``, ``sc1``, ...).
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    Writes ``mod[on].obs[key_added]`` and ``mod[on].obsm["X_splicing_pca"]``.
    Returns the container when ``copy=True``.
    """
    if copy:
        ldata = ldata.copy()
    ad = ldata.require(on)
    X = np.asarray(
        require_layer(ad, layer, modality=on, producer="sclr.pp.knn_impute_psi"),
        dtype=np.float64,
    )
    if indicator_layer is not None:
        ind = np.asarray(
            require_layer(ad, indicator_layer, modality=on, producer="sclr.pp.knn_impute_psi"),
            dtype=np.float64,
        )
        X = np.stack([X, ind], axis=2).reshape(X.shape[0], -1)

    n_comp = max(2, min(int(n_pca), X.shape[1] - 1, X.shape[0] - 1))
    X_pca = PCA(n_components=n_comp, random_state=random_state).fit_transform(X)
    ad.obsm["X_splicing_pca"] = X_pca.astype(np.float32)

    if cluster == "spectral":
        model = sk_cluster.SpectralClustering(
            n_clusters=k, affinity="nearest_neighbors", n_neighbors=n_neighbors,
            random_state=random_state,
        )
    elif cluster == "agglomerative":
        model = sk_cluster.AgglomerativeClustering(n_clusters=k)
    elif cluster == "kmeans":
        model = sk_cluster.KMeans(n_clusters=k, n_init=10, random_state=random_state)
    else:
        msg = f"cluster={cluster!r}; expected 'spectral', 'agglomerative' or 'kmeans'"
        raise ValueError(msg)
    labels = model.fit_predict(ad.obsm["X_splicing_pca"])
    ad.obs[key_added] = pd.Categorical.from_codes(
        labels, categories=[f"sc{i}" for i in range(int(labels.max()) + 1)],
    )
    return ldata if copy else None
