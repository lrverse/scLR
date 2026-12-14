"""Iterative weighted-kNN imputation of NaN ψ (SCASL; Xiang & Yang, Nat Commun 2024)."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import dense_matrix, require_layer


def _row_mean_prefill(psi: np.ndarray, *, rng: np.random.Generator, noise_std: float = 0.01) -> np.ndarray:
    """Fill NaN with the per-site mean plus Gaussian noise, clipping filled entries to [0, 1].

    The mean is 0.5 for an all-NaN site; noise and clipping touch filled
    positions only so observed values are never altered.
    """
    out = np.array(psi, dtype=np.float64, copy=True)
    nan_mask = np.isnan(out)
    if not nan_mask.any():
        return out
    n_cells, n_sites = out.shape
    has_obs = (~nan_mask).any(axis=0)
    col_means = np.full(n_sites, 0.5, dtype=np.float64)
    if has_obs.any():
        col_means[has_obs] = np.nanmean(out[:, has_obs], axis=0)
    filled_vals = np.broadcast_to(col_means[None, :], (n_cells, n_sites))
    if noise_std > 0.0:
        # Column-major draw order matches SCASL's per-site loop identically.
        filled_vals = filled_vals + rng.standard_normal((n_sites, n_cells)).T * float(noise_std)
    out[nan_mask] = np.clip(filled_vals[nan_mask], 0.0, 1.0)
    return out


def _knn_impute_one_iter_scasl(
    psi_filled: np.ndarray, *, original_nan_mask: np.ndarray, k: int, max_cells: int = 15_000,
) -> np.ndarray:
    """Run one SCASL ``knn_impute`` pass.

    Euclidean kNN over all sites, weights ``exp(-2 d / std(all kNN distances))``,
    and a weighted mean of the neighbours written into the originally-NaN
    positions. Computes distances in row blocks and recomputes exact Euclidean
    distances for the selected k neighbours to eliminate Gram cancellation on
    identical cells and avoid materialising an ``n_cells × n_cells`` matrix.
    """
    filled = np.ascontiguousarray(psi_filled, dtype=np.float64)
    nan_mask = original_nan_mask
    n_cells, n_sites = filled.shape
    if n_cells > max_cells:
        msg = (
            f"{n_cells} cells exceeds max_cells={max_cells}; "
            "subset the cells or raise max_cells"
        )
        raise MemoryError(msg)

    norms = np.einsum("ij,ij->i", filled, filled)
    knn_idx = np.empty((n_cells, k), dtype=np.int64)
    knn_d = np.empty((n_cells, k), dtype=np.float64)

    # Cap temporary (B, k, n_sites) exact-distance buffer at ~128 MB.
    block_size = max(16, min(256, int(16_000_000 // max(1, k * max(1, n_sites)))))
    for b0 in range(0, n_cells, block_size):
        b1 = min(b0 + block_size, n_cells)
        B = b1 - b0
        block = filled[b0:b1]
        sq = block @ filled.T
        sq *= -2.0
        sq += norms[b0:b1, None]
        sq += norms[None, :]
        np.clip(sq, 0.0, None, out=sq)
        sq[np.arange(B), np.arange(b0, b1)] = np.inf
        cand = np.argpartition(sq, kth=k - 1, axis=1)[:, :k]
        diff = block[:, None, :] - filled[cand]
        exact_d = np.sqrt(np.einsum("bks,bks->bk", diff, diff))
        order = np.argsort(exact_d, axis=1, kind="stable")
        knn_idx[b0:b1] = np.take_along_axis(cand, order, axis=1)
        knn_d[b0:b1] = np.take_along_axis(exact_d, order, axis=1)

    sd = float(knn_d.std())
    # The per-row shift by the nearest distance cancels in the normalisation
    # and keeps the weights from underflowing to 0 on wide matrices.
    w = np.ones_like(knn_d) if sd <= 0.0 else np.exp(-2.0 * (knn_d - knn_d.min(axis=1, keepdims=True)) / sd)
    w /= w.sum(axis=1, keepdims=True)

    indptr = np.arange(0, (n_cells + 1) * k, k, dtype=np.int64)
    W = sp.csr_matrix((w.ravel(), knn_idx.ravel(), indptr), shape=(n_cells, n_cells))
    acc = W @ filled
    out = filled.copy()
    out[nan_mask] = acc[nan_mask]
    return out


def knn_impute_psi(  # noqa: PLR0913
    ldata: LongData,
    *,
    on: Literal["event", "junction"] = "event",
    layer: str | None = None,
    layer_added: str = "psi_imputed",
    indicator_layer_added: str | None = "psi_missing_mask",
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
        Layer marking originally-NaN (missing) positions with 1.0 and observed
        positions with 0.0; ``None`` skips it.
    init_fill
        ``"row_mean"``: per-site mean plus ``noise_std`` Gaussian noise;
        ``"zero"``: NaN → 0.
    n_neighbors, n_iter
        Neighbour count and number of refinement rounds.
    noise_std
        Standard deviation of the prefill noise (finite, ``>= 0``).
    random_state
        Seed or generator for the prefill noise (the only randomness).
    max_cells
        Upper cell-count guard for exact all-pairs kNN.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy). Also writes ``mod[on].uns["psi_imputation"]``
    with the parameters and ``n_originally_nan`` / ``n_remaining_nan``.
    """
    if init_fill not in ("row_mean", "zero"):
        msg = f"init_fill={init_fill!r} must be 'row_mean' or 'zero'"
        raise ValueError(msg)
    if (
        isinstance(noise_std, bool)
        or not isinstance(noise_std, (int, float, np.integer, np.floating))
        or not np.isfinite(noise_std)
        or float(noise_std) < 0.0
    ):
        msg = f"noise_std must be a finite number >= 0, got {noise_std!r}"
        raise ValueError(msg)
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
        msg = f"n_neighbors must be an integer, got {n_neighbors!r}"
        raise ValueError(msg)
    if isinstance(n_iter, bool) or not isinstance(n_iter, (int, np.integer)) or int(n_iter) < 1:
        msg = f"n_iter={n_iter!r} must be an integer >= 1"
        raise ValueError(msg)
    if isinstance(max_cells, bool) or not isinstance(max_cells, (int, np.integer)) or int(max_cells) < 1:
        msg = f"max_cells={max_cells!r} must be an integer >= 1"
        raise ValueError(msg)
    if indicator_layer_added is not None and indicator_layer_added == layer_added:
        msg = f"indicator_layer_added and layer_added must be distinct, both are {layer_added!r}"
        raise ValueError(msg)

    ad_check = ldata.require(on)
    psi = dense_matrix(require_layer(ad_check, layer, modality=on))
    if np.isinf(psi).any():
        msg = f"source matrix of mod[{on!r}] holds infinite values; NaN marks missing coverage, ±inf is a data error"
        raise ValueError(msg)
    n_cells = psi.shape[0]
    if int(n_neighbors) <= 0 or int(n_neighbors) >= n_cells:
        msg = f"n_neighbors={n_neighbors} invalid for n_cells={n_cells}"
        raise ValueError(msg)
    nan_mask = np.isnan(psi)
    finite_vals = psi[~nan_mask]
    if finite_vals.size and ((finite_vals < 0.0).any() or (finite_vals > 1.0).any()):
        msg = (
            f"source matrix of mod[{on!r}] has observed values outside [0, 1] "
            f"(min={float(finite_vals.min())!r}, max={float(finite_vals.max())!r}); "
            "pass a ψ or within-gene proportion layer"
        )
        raise ValueError(msg)

    all_nan_cols = (~nan_mask).sum(axis=0) == 0
    if all_nan_cols.any():
        warnings.warn(
            f"{int(all_nan_cols.sum())} of {psi.shape[1]} site(s) in mod[{on!r}] are all-NaN "
            f"and will be initialised to {0.5 if init_fill == 'row_mean' else 0.0}",
            UserWarning, stacklevel=2,
        )

    if not nan_mask.any():
        filled = psi.copy()
    else:
        rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
        if init_fill == "row_mean":
            filled = _row_mean_prefill(psi, rng=rng, noise_std=float(noise_std))
        else:
            filled = np.where(nan_mask, 0.0, psi)
        for _ in range(int(n_iter)):
            filled = _knn_impute_one_iter_scasl(
                filled, original_nan_mask=nan_mask, k=int(n_neighbors), max_cells=int(max_cells),
            )

    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[on]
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
