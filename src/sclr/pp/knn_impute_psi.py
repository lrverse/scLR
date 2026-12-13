"""Iterative weighted-kNN imputation of NaN ψ (SCASL; Xiang & Yang, Nat Commun 2024)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from lrdata import LongData

from sclr._resolvers import dense_matrix, require_layer


def _row_mean_prefill(psi: np.ndarray, *, rng: np.random.Generator, noise_std: float = 0.01) -> np.ndarray:
    """Fill NaN with the per-site mean plus Gaussian noise, then clip to [0, 1].

    The mean is 0.5 for an all-NaN site; noise is added at the filled
    positions only.
    """
    out = psi.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        nan = np.isnan(col)
        if not nan.any():
            continue
        mean = float(np.nanmean(col)) if (~nan).any() else 0.5
        out[:, j] = np.where(nan, mean, col) + nan * rng.standard_normal(col.size) * noise_std
    return np.clip(out, 0.0, 1.0)


def _knn_impute_one_iter_scasl(
    psi_filled: np.ndarray, *, original_nan_mask: np.ndarray, k: int, max_cells: int = 15_000,
) -> np.ndarray:
    """Run one SCASL ``knn_impute`` pass.

    Euclidean kNN over all sites, weights ``exp(-2 d / std(all kNN distances))``,
    and a weighted mean of the neighbours written into the originally-NaN
    positions.
    """
    filled, nan_mask = psi_filled, original_nan_mask
    n_cells = filled.shape[0]
    if n_cells > max_cells:
        msg = (
            f"{n_cells} cells would materialise a {n_cells}×{n_cells} distance matrix "
            f"({n_cells * n_cells * 8 / 1e9:.1f} GB); subset the cells or raise max_cells"
        )
        raise MemoryError(msg)
    norms = (filled ** 2).sum(axis=1)
    d = filled @ filled.T
    d *= -2.0
    d += norms[:, None]
    d += norms[None, :]
    np.clip(d, 0.0, None, out=d)
    np.sqrt(d, out=d)
    np.fill_diagonal(d, np.inf)
    knn_idx = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
    knn_d = np.take_along_axis(d, knn_idx, axis=1)
    order = np.argsort(knn_d, axis=1)
    knn_idx = np.take_along_axis(knn_idx, order, axis=1)
    knn_d = np.take_along_axis(knn_d, order, axis=1)
    sd = float(knn_d.std())
    # The per-row shift by the nearest distance cancels in the normalisation
    # and keeps the weights from underflowing to 0 on wide matrices.
    w = np.ones_like(knn_d) if sd <= 0.0 else np.exp(-2.0 * (knn_d - knn_d.min(axis=1, keepdims=True)) / sd)
    w /= w.sum(axis=1, keepdims=True)
    acc = np.zeros_like(filled)
    for j in range(k):
        acc += filled[knn_idx[:, j]] * w[:, j, None]
    acc /= w.sum(axis=1)[:, None]
    out = filled.copy()
    out[nan_mask] = acc[nan_mask]
    return out


def knn_impute_psi(  # noqa: PLR0913
    ldata: LongData,
    *,
    on: Literal["event", "junction"] = "event",
    layer: str | None = None,
    layer_added: str = "psi_imputed",
    indicator_layer_added: str | None = "psi_observed_mask",
    init_fill: Literal["row_mean", "zero"] = "row_mean",
    n_neighbors: int = 5,
    n_iter: int = 3,
    noise_std: float = 0.01,
    random_state: int | np.random.Generator = 0,
    max_cells: int = 15_000,
    copy: bool = False,
) -> LongData | None:
    """Impute NaN ψ by iterative weighted kNN over cells (SCASL ``normalize``).

    NaN entries are prefilled, then ``n_iter`` rounds re-estimate the
    originally-NaN positions from each cell's ``n_neighbors`` nearest
    cells; observed entries are never changed.

    Parameters
    ----------
    ldata
        Container with the ``on`` modality.
    on
        ``"event"`` (ψ) or ``"junction"`` (a proportion layer).
    layer
        Source matrix; ``None`` reads ``.X``.
    layer_added
        Destination layer for the imputed matrix (dense float32, no NaN).
    indicator_layer_added
        Layer marking originally-NaN positions with 1.0; ``None`` skips it.
    init_fill
        ``"row_mean"``: per-site mean plus ``noise_std`` Gaussian noise;
        ``"zero"``: NaN → 0.
    n_neighbors, n_iter
        Neighbour count and number of refinement rounds.
    noise_std
        Standard deviation of the prefill noise.
    random_state
        Seed or generator for the prefill noise (the only randomness).
    max_cells
        Guard on the n × n distance matrix.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy). Also writes ``mod[on].uns["psi_imputation"]``
    with the parameters and ``n_originally_nan`` / ``n_remaining_nan``.
    """
    if copy:
        ldata = ldata.copy()
    if init_fill not in ("row_mean", "zero"):
        msg = f"init_fill={init_fill!r} must be 'row_mean' or 'zero'"
        raise ValueError(msg)
    ad = ldata.require(on)
    psi = dense_matrix(require_layer(ad, layer, modality=on))
    if np.isinf(psi).any():
        msg = f"source matrix of mod[{on!r}] holds infinite values; NaN marks missing coverage, ±inf is a data error"
        raise ValueError(msg)
    n_cells = psi.shape[0]
    if n_neighbors <= 0 or n_neighbors >= n_cells:
        msg = f"n_neighbors={n_neighbors} invalid for n_cells={n_cells}"
        raise ValueError(msg)
    if n_iter < 1:
        msg = f"n_iter={n_iter} must be >= 1"
        raise ValueError(msg)

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    nan_mask = np.isnan(psi)
    if init_fill == "row_mean":
        filled = _row_mean_prefill(psi, rng=rng, noise_std=noise_std)
    else:
        filled = np.where(nan_mask, 0.0, psi)
    for _ in range(n_iter):
        filled = _knn_impute_one_iter_scasl(
            filled, original_nan_mask=nan_mask, k=n_neighbors, max_cells=max_cells,
        )

    ad.layers[layer_added] = filled.astype(np.float32)
    if indicator_layer_added is not None:
        ad.layers[indicator_layer_added] = nan_mask.astype(np.float32)
    ad.uns["psi_imputation"] = {
        "init_fill": init_fill,
        "n_neighbors": int(n_neighbors),
        "n_iter": int(n_iter),
        "noise_std": float(noise_std),
        "source_layer": "X" if layer is None else str(layer),
        "layer_added": str(layer_added),
        "indicator_layer_added": None if indicator_layer_added is None else str(indicator_layer_added),
        "n_originally_nan": int(nan_mask.sum()),
        "n_remaining_nan": int(np.isnan(filled).sum()),
    }
    return ldata if copy else None
