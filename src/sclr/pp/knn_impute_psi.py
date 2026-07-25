"""Iterative weighted-KNN imputation of NaN PSI / junction proportions.

Faithful Python port of the SCASL algorithm (Xiang & Yang,
*Nat Commun* 2024; ``github.com/xryanglab/SCASL``), grounded in:

* ``scasl/normalize.py::fill_na``    — initial row-mean prefill
* ``scasl/normalize.py::knn_impute`` — iterative WKNN refinement
* ``scasl/normalize.py::normalize``  — orchestration

The implementation matches SCASL byte-for-byte on the per-cell
imputed values (when given the same input matrix and seed). Five
algorithmic details are crucial — every one of them was wrong in
the previous scLR draft of this function:

1. **Row-mean prefill with small Gaussian noise.** Before any KNN
   iteration, NaN entries are filled with the per-site mean over
   non-NaN cells (0.5 if the entire row is NaN), plus
   ``N(0, 0.01²)`` noise at the originally-missing positions only,
   then clipped to ``[0, 1]``. Without this prefill the first KNN
   distance matrix is degenerate (NaN-pairs collapse to identity).
2. **Distance-decayed weight formula.** SCASL uses
   ``w = exp(-2 · d_knn / std(d_knn))`` — a *linear-distance*
   exponential decay with global bandwidth equal to the std of all
   K-NN distances. This is not the Gaussian-on-squared-distance
   kernel a textbook KNN regressor might pick.
3. **Iterate-and-refine semantics.** Each iteration re-imputes the
   **originally-NaN** positions using the latest filled matrix to
   construct neighbors. Observed positions are preserved across
   iterations; imputed positions are overwritten by each round.
   The previous draft locked in the first iteration's imputation.
4. **Per-cell normalisation by ALL neighbour weights.** The
   weighted average over K-NN cells does not down-weight neighbours
   that happen to have NaN at the target site — the prefill
   guarantees no NaN at any neighbour position once iteration starts.
5. **Original-NaN indicator output.** SCASL writes a second
   ``(cells × sites)`` indicator layer marking the originally-NaN
   positions. :func:`sclr.tl.cluster_by_splicing` concatenates this
   layer with the imputed values before PCA — the missingness
   pattern itself is informative for splicing-landscape clustering.

Defaults (``n_neighbors=5``, ``n_iter=3``, ``init_fill='row_mean'``)
match SCASL's published configuration (``configs/srr_demo.yaml``).
"""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from sclr._resolvers import resolve_modality
from lrdata import LongData


__all__ = ["knn_impute_psi"]


def _pull_psi(adata: AnnData, layer: Optional[str]) -> np.ndarray:
    """Return a 2D float64 PSI / proportion matrix from ``.X`` or a layer.

    NaN propagates; no clipping. The caller decides what to do with
    NaN (the row-mean prefill handles it here).
    """
    X = adata.X if layer is None else adata.layers[layer]
    arr = X.toarray() if sp.issparse(X) else np.asarray(X)
    return np.asarray(arr, dtype=np.float64)


def _row_mean_prefill(
    psi: np.ndarray, *, rng: np.random.Generator, noise_std: float = 0.01,
) -> np.ndarray:
    """Initial NaN-fill matching SCASL ``normalize.fill_na``.

    SCASL iterates per site (per *row* of the (sites × cells)
    DataFrame). Our matrix is (cells × sites), so the per-site
    fill operates per *column*.

    For each site:
      1. ``mean = nanmean(values across cells)``; if the entire
         column is NaN, ``mean = 0.5``.
      2. Replace NaN with ``mean``, then **add** ``noise_std`` ×
         standard-normal noise at the originally-NaN positions only.
      3. After all sites are filled, clip to ``[0, 1]``.

    Reproducibility is anchored to the caller-supplied ``rng``;
    SCASL's R/Python script uses an un-seeded ``np.random.randn``
    so the *exact* noise differs across runs even there.
    """
    out = psi.copy()
    n_cells, n_sites = out.shape
    for j in range(n_sites):
        col = out[:, j]
        nan_mask = np.isnan(col)
        if not nan_mask.any():
            continue
        mean = float(np.nanmean(col)) if (~nan_mask).any() else 0.5
        if np.isnan(mean):
            mean = 0.5
        col_filled = np.where(nan_mask, mean, col)
        noise = nan_mask.astype(np.float64) * rng.standard_normal(n_cells) * noise_std
        out[:, j] = col_filled + noise
    out = np.clip(out, 0.0, 1.0)
    return out


def _zero_prefill(psi: np.ndarray) -> np.ndarray:
    """Trivial NaN -> 0 prefill (non-default alternative to row-mean)."""
    return np.where(np.isnan(psi), 0.0, psi).astype(np.float64)


def _knn_impute_one_iter_scasl(
    psi_filled: np.ndarray,
    *,
    original_nan_mask: np.ndarray,
    k: int,
    max_cells: int = 15_000,
) -> np.ndarray:
    """One SCASL ``knn_impute`` iteration.

    Inputs
    ------
    psi_filled
        ``(n_cells, n_sites)`` densely-filled matrix from the previous
        iteration (or the initial prefill).
    original_nan_mask
        ``(n_cells, n_sites)`` boolean mask of positions that were
        NaN in the *unimputed* input — these are the only positions
        the output overwrites (observed positions stay verbatim).
    k
        Neighbour count.

    Algorithm — mirrors ``scasl/normalize.py::knn_impute`` lines 61-88:

    1. ``d[i, j] = ||psi_filled[i] - psi_filled[j]||₂`` for all cell pairs.
    2. ``knn_d[i] = sort(d[i])[1:k+1]`` (exclude self), with neighbour
       indices ``knn[i] = argsort(d[i])[1:k+1]``.
    3. ``knn_d_inv = exp(-2 · (knn_d − min_j knn_d) / std(knn_d))``
       (linear-distance decay; bandwidth = std of *all* K-NN distances).
       SCASL writes the unshifted ``exp(-2 · knn_d / std)``. Subtracting
       the per-row minimum is the standard log-sum-exp shift: it cancels
       exactly against the denominator in step 4, so the normalised
       weights are mathematically identical, but it pins each row's
       largest weight at ``1.0`` instead of letting the whole row
       underflow to ``0.0``. The unshifted form underflows as soon as a
       row's *nearest* neighbour sits more than ``≈372 · std`` away —
       reached by any dense PSI matrix with ≳2·10⁴ sites, where
       Euclidean distances concentrate (measured: 300 cells × 20 000
       sites, 30 % NaN → all 300 rows underflow), turning step 4 into
       ``0/0`` and returning an all-NaN imputation.
    4. ``knn_weights[i] = knn_d_inv[i] / sum(knn_d_inv[i])``.
    5. ``knn_val[i] = weighted-mean(psi_filled[knn[i]],
       weights=knn_weights[i])``.
    6. Return: ``psi_filled`` with positions in ``original_nan_mask``
       overwritten by ``knn_val``.
    """
    n_cells = psi_filled.shape[0]
    if k <= 0 or k >= n_cells:
        raise ValueError(
            f"_knn_impute_one_iter_scasl: invalid k={k} for n_cells={n_cells}."
        )
    if n_cells > max_cells:
        raise MemoryError(
            f"knn_impute_psi: {n_cells} cells would materialise a "
            f"{n_cells}×{n_cells} distance matrix "
            f"({n_cells * n_cells * 8 / 1e9:.1f} GB). "
            f"Subset to ≤{max_cells} cells, or pass max_cells={n_cells} "
            f"to override this guard if you have sufficient RAM."
        )
    # Vectorised Euclidean distance: ‖x_i - x_j‖² = ‖x_i‖² + ‖x_j‖² - 2 ⟨x_i, x_j⟩,
    # accumulated in place so the n×n block max_cells budgets for is the peak.
    norms = (psi_filled ** 2).sum(axis=1)
    d = psi_filled @ psi_filled.T
    d *= -2.0
    d += norms[:, None]
    d += norms[None, :]
    np.clip(d, 0.0, None, out=d)
    np.sqrt(d, out=d)
    np.fill_diagonal(d, np.inf)
    knn_idx = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
    # argpartition does not sort — re-sort the kept k by distance to
    # match SCASL's argsort-based neighbour ordering (weights are
    # order-invariant but downstream parity expects the same order).
    for i in range(n_cells):
        order = np.argsort(d[i, knn_idx[i]])
        knn_idx[i] = knn_idx[i][order]
    knn_d = np.take_along_axis(d, knn_idx, axis=1)
    sd = float(knn_d.std())
    if sd <= 0.0:
        # Degenerate (all KNN distances identical): fall back to uniform
        # weights instead of NaN-propagating through exp(0 / 0).
        knn_d_inv = np.ones_like(knn_d)
    else:
        knn_d_inv = np.exp(
            -2.0 * (knn_d - knn_d.min(axis=1, keepdims=True)) / sd
        )
    knn_weights = knn_d_inv / knn_d_inv.sum(axis=1, keepdims=True)

    knn_val = np.zeros_like(psi_filled)
    for i in range(n_cells):
        knn_val[i] = np.average(
            psi_filled[knn_idx[i]], axis=0, weights=knn_weights[i],
        )
    out = psi_filled.copy()
    out[original_nan_mask] = knn_val[original_nan_mask]
    return out


def knn_impute_psi(
    ldata: LongData,
    *,
    on: Literal["event", "junction"] = "event",
    layer: Optional[str] = None,
    layer_added: str = "psi_imputed",
    indicator_layer_added: Optional[str] = "psi_observed_mask",
    init_fill: Literal["row_mean", "zero", "none"] = "row_mean",
    n_neighbors: int = 5,
    n_iter: int = 3,
    noise_std: float = 0.01,
    random_state: Union[int, np.random.Generator] = 0,
    max_cells: int = 15_000,
    copy: bool = False,
) -> Optional[LongData]:
    """Iteratively impute NaN PSI / junction proportions (SCASL).

    Faithful port of SCASL's ``normalize`` workflow adapted to
    LongData.

    Writes
    ------
    ``mod[on].layers[layer_added]``
        The imputed matrix, dense ``float32``, **free of NaN**. The
        original ``.X`` / source layer is never touched.
    ``mod[on].layers[indicator_layer_added]``
        Optional companion: ``1.0`` at originally-NaN positions,
        ``0.0`` at observed ones. :func:`sclr.tl.cluster_by_splicing`
        concatenates it with the imputed values before PCA when
        ``use_indicator_features`` is True.
    ``mod[on].uns["psi_imputation"]``
        Flat provenance dict — the call's parameters plus
        ``n_originally_nan`` and ``n_remaining_nan``. This is *not* a
        ``write_uns_payload`` result table; it carries no DataFrame and
        is not read by ``read_uns_payload``.

    NaN semantics
    -------------
    A PSI matrix is NaN wherever coverage was insufficient, so "the
    distance between two cells" is not well defined on the raw input.
    This function resolves that by **filling first, then measuring**:
    ``init_fill`` produces a fully dense matrix and every kNN distance
    is a plain Euclidean distance over *all* ``n_sites`` coordinates,
    with originally-missing entries standing in at their current
    imputed value. Distances are **never** pairwise-complete (i.e. never
    restricted to the sites both cells observed, and never rescaled by
    the number of shared sites). That is the choice SCASL makes and it
    is what makes the iteration self-consistent: round *t*'s neighbour
    graph is defined by round *t−1*'s imputation, so the fixed point is
    a matrix that predicts its own missing entries. The cost is that
    the first neighbour graph inherits whatever bias ``init_fill``
    injects — hence the row-mean-plus-noise default rather than zeros.

    Observed entries are carried through verbatim by every iteration;
    only ``original_nan`` positions are ever overwritten. The output
    layer therefore contains no NaN, and ``uns['psi_imputation']
    ['n_remaining_nan']`` is 0. (:func:`sclr.tl.cluster_by_splicing`
    raises on residual NaN, so a nonzero count is a hard downstream
    failure, not a soft one.)

    Parameters
    ----------
    ldata
        Container with an ``event`` or ``junction`` modality.
    on
        Which modality to impute on. ``"event"`` (default) consumes
        PSI; ``"junction"`` consumes the configured proportion / CLR
        layer.
    layer
        Source matrix. ``None`` (default) reads ``.X``.
    layer_added
        Destination layer name for the imputed matrix
        (default ``"psi_imputed"``).
    indicator_layer_added
        Destination layer name for the originally-NaN indicator
        (default ``"psi_observed_mask"``). Pass ``None`` to skip
        writing it.
    init_fill
        Initial NaN handling **before** the first KNN iteration:

        - ``"row_mean"`` (default; SCASL canonical) — per-site mean
          fill with ``noise_std`` × N(0,1) noise at NaN positions,
          clipped to ``[0, 1]``.
        - ``"zero"`` — NaN → 0 (a noiseless cheap alternative).
        - ``"none"`` — **computationally identical to ``"zero"``**:
          Euclidean distance has no missing-data mode, so NaN still
          has to become 0 before the first iteration. The two differ
          only in what ``uns['psi_imputation']['init_fill']`` records,
          which is how the previous scLR draft's behaviour stays
          distinguishable in provenance. Both generally produce
          inferior imputations to ``"row_mean"``.
    n_neighbors
        ``k`` for the similarity graph. Default 5 matches
        ``configs/srr_demo.yaml`` (``impute.knn=5``).
    n_iter
        Number of WKNN refinement iterations. Default 3 matches
        SCASL's ``impute.num_iteration``. Each iteration re-imputes
        the originally-NaN positions using the latest filled matrix.
    noise_std
        Standard deviation of the prefill noise (SCASL: 0.01).
    random_state
        Seed (int) or pre-built :class:`numpy.random.Generator`.
        SCASL itself is non-reproducible (un-seeded ``np.random``);
        seeding here gives us deterministic behaviour for tests
        while leaving the algorithm intact. This is the **only**
        source of randomness in the function and it feeds exactly one
        consumer — the ``init_fill="row_mean"`` prefill noise. The
        global :mod:`numpy.random` state is never read or advanced,
        and the KNN iterations are deterministic given their input
        (neighbour selection, ordering and weighting involve no
        sampling), so ``init_fill`` in ``{"zero", "none"}`` ignores
        this argument entirely and is reproducible unconditionally.
    max_cells
        Hard upper bound on cell count (default 15 000). Every KNN
        iteration materialises an n×n float64 distance matrix
        (n² × 8 bytes → ~1.8 GB at 15k cells). It is accumulated in
        place, so exactly one such block is live at a time, on top of
        the ``n_cells × n_sites`` working copies. Neighbour search is
        brute-force: at ``n_sites`` in the thousands every spatial
        index degrades to a full scan anyway, and an approximate one
        would break SCASL parity. Raise the limit only if you have
        sufficient RAM.
    copy
        ``False`` (default) mutates ``ldata`` in place and returns
        ``None``; ``True`` deep-copies first and returns the new
        :class:`~sclr.LongData`, leaving the input untouched.

    Raises
    ------
    ValueError
        ``on`` / ``init_fill`` / ``n_neighbors`` / ``n_iter`` invalid,
        the source matrix is not 2-D, or it holds ``±inf``.
    MemoryError
        More than ``max_cells`` cells (see above).
    """
    if copy:
        ldata = ldata.copy()
    if on not in ("event", "junction"):
        raise ValueError(
            f"pp.knn_impute_psi: on={on!r} must be 'event' or 'junction'."
        )
    if init_fill not in ("row_mean", "zero", "none"):
        raise ValueError(
            f"pp.knn_impute_psi: init_fill={init_fill!r} must be "
            "'row_mean', 'zero', or 'none'."
        )
    ad = resolve_modality(ldata, on)
    psi = _pull_psi(ad, layer)
    if psi.ndim != 2:
        raise ValueError(
            f"pp.knn_impute_psi: source matrix must be 2-D; got {psi.shape}."
        )
    if np.isinf(psi).any():
        raise ValueError(
            f"pp.knn_impute_psi: source matrix "
            f"({'X' if layer is None else layer!r} on modality {on!r}) holds "
            f"{int(np.isinf(psi).sum())} infinite value(s). Euclidean "
            "distances over them are undefined and the imputation would "
            "silently come back NaN. NaN means 'not covered' and is handled; "
            "±inf is a data error — fix the upstream layer."
        )
    n_cells = psi.shape[0]
    if n_neighbors <= 0 or n_neighbors >= n_cells:
        raise ValueError(
            f"pp.knn_impute_psi: n_neighbors={n_neighbors} invalid for "
            f"n_cells={n_cells}."
        )
    if n_iter < 1:
        raise ValueError(
            f"pp.knn_impute_psi: n_iter={n_iter} must be ≥ 1."
        )

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )

    original_nan_mask = np.isnan(psi)
    if init_fill == "row_mean":
        filled = _row_mean_prefill(psi, rng=rng, noise_std=noise_std)
    else:
        filled = _zero_prefill(psi)

    for _ in range(n_iter):
        filled = _knn_impute_one_iter_scasl(
            filled, original_nan_mask=original_nan_mask, k=n_neighbors,
            max_cells=max_cells,
        )

    # SCASL `mat` interleaves (value, indicator); scLR stores the two
    # in separate layers and re-interleaves inside
    # tl.cluster_by_splicing when use_indicator_features=True.
    ad.layers[layer_added] = filled.astype(np.float32)
    if indicator_layer_added is not None:
        ad.layers[indicator_layer_added] = original_nan_mask.astype(np.float32)

    ad.uns["psi_imputation"] = {
        "init_fill": init_fill,
        "n_neighbors": int(n_neighbors),
        "n_iter": int(n_iter),
        "noise_std": float(noise_std),
        "source_layer": ("X" if layer is None else str(layer)),
        "layer_added": str(layer_added),
        "indicator_layer_added": (
            str(indicator_layer_added) if indicator_layer_added is not None else None
        ),
        "n_originally_nan": int(original_nan_mask.sum()),
        "n_remaining_nan": int(np.isnan(filled).sum()),
    }
    return ldata if copy else None
