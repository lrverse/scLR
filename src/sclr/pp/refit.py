"""Merge a detection-derived isoform catalog with a quantification-only refit.

The canonical long-read SC workflow combines two complementary
quantifier flavors:

  - **Detection-aware** (IsoQuant, FLAMES, sicelore) — finds which
    isoforms (including novel ones) are present and assigns each read
    to one isoform. Honest about novel-isoform existence but not the
    most accurate per-isoform count (no fractional / EM assignment).
  - **Quantification-only refit** (oarfish, lr_kallisto, salmon-LR) —
    given a fixed transcript set, refits per-isoform abundances with
    EM / VBEM and produces inferential replicates. Lossy when novel
    transcripts exist but more accurate per-isoform.

LRGASP and Su et al. benchmarks both use this two-step combination
(detection catalog + EM refit on its transcripts).

Modes
-----
``"replace"``
    Overwrite ``ldata.mod['transcript'].X`` with the refit matrix (after aligning
    rows / columns). The previous counts are preserved in
    ``ldata.mod['transcript'].layers["counts_detection"]``.
``"weighted_avg"``
    Per-(cell, tx) weighted average of detection counts and refit
    counts, weighted by the inverse of the refit's inferential
    variance when available, else by an equal 50/50 mix. Both
    ``layers["counts_detection"]`` and ``layers["em_counts"]`` are
    preserved.

After either mode, ``ldata.mod['transcript'].layers["em_counts"]`` carries the
quantification refit verbatim (whether or not it became ``.X``).
"""

from __future__ import annotations

from typing import Iterable, Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData


RefitMode = Literal["replace", "weighted_avg"]


def refit_quantification(
    ldata: LongData,
    quant: AnnData | pd.DataFrame,
    *,
    mode: RefitMode = "replace",
    infreps: Optional[np.ndarray | sp.spmatrix] = None,
    drop_unknown_tx: bool = False,
    layer_em: str = "em_counts",
    layer_detection: str = "counts_detection",
    copy: bool = False,
) -> Optional[LongData]:
    """Merge a quant-only refit (oarfish / lr_kallisto) into ``mod["transcript"]``.

    Parameters
    ----------
    ldata
        Target :class:`LongData` (must already have ``mod["transcript"]``).
    quant
        The refit matrix in one of two forms:

        - :class:`anndata.AnnData` shape (cells × transcripts) — its
          ``obs_names`` and ``var_names`` must overlap with
          ``ldata.mod['transcript'].obs_names`` / ``var_names`` respectively.
          Non-overlapping cells / transcripts are handled per
          ``drop_unknown_tx``.
        - :class:`pandas.DataFrame` shape (cells × transcripts) — same
          orientation; rows are cells, columns are transcript IDs.
    mode
        ``"replace"`` (default) — overwrite ``tx.X`` with the refit.
        ``"weighted_avg"`` — per (cell, tx) weighted average of
        detection ``.X`` and refit; weights from ``infreps`` when
        provided, else equal weights.
    infreps
        Optional inferential-replicate variance estimates (cells × tx).
        Either a 2-D array of variance per (cell, tx), OR a 3-D array
        of bootstrap samples shape ``(n_reps, n_cells, n_tx)`` from
        which we compute variance internally. Used only by
        ``mode="weighted_avg"``. When omitted, weighted_avg uses
        equal 50/50 weights.
    drop_unknown_tx
        When True, transcripts present in ``quant`` but absent from
        ``ldata.mod['transcript'].var_names`` are silently dropped (detection-catalog
        decides which novel isoforms exist; oarfish output occasionally
        contains synonyms or genes-as-transcripts). When False
        (default), unknown transcripts raise so the caller decides.
    layer_em, layer_detection
        Layer names to write the refit and the prior counts into.
        Defaults: ``"em_counts"`` for refit output, ``"counts_detection"``
        for the preserved detection-aware counts.
    copy
        Standard semantics.

    Raises
    ------
    ValueError
        Quant matrix has no cell overlap with ``ldata.mod['transcript']``, or has
        transcripts not in the detection catalog and
        ``drop_unknown_tx=False``, or ``mode`` is unknown.
    """
    if copy:
        ldata = ldata.copy()
    if "transcript" not in ldata.mod:

        raise ValueError("pp.refit_quantification" + f" requires modality {'transcript'!r}.")
    if mode not in ("replace", "weighted_avg"):
        raise ValueError(
            f"pp.refit_quantification: mode={mode!r}; "
            f"expected 'replace' or 'weighted_avg'."
        )

    tx_ad = ldata.mod['transcript']
    quant_X, quant_cells, quant_tx = _coerce_quant(quant)

    overlap_cells = [c for c in tx_ad.obs_names if c in set(quant_cells)]
    if not overlap_cells:
        raise ValueError(
            "pp.refit_quantification: no cell overlap between "
            "ldata.mod['transcript'].obs_names and the quant matrix. Harmonize barcodes "
            "first (pp.harmonize_barcodes) or pass a matching reference."
        )
    if len(overlap_cells) != tx_ad.n_obs:
        raise ValueError(
            f"pp.refit_quantification: quant matrix covers "
            f"{len(overlap_cells)} of {tx_ad.n_obs} cells. Subset "
            f"ldata first, or harmonize barcodes."
        )
    cell_idx_in_quant = {c: i for i, c in enumerate(quant_cells)}
    row_perm = np.asarray(
        [cell_idx_in_quant[c] for c in tx_ad.obs_names], dtype=np.int64
    )

    catalog_tx = set(tx_ad.var_names)
    unknown = [t for t in quant_tx if t not in catalog_tx]
    if unknown:
        if not drop_unknown_tx:
            raise ValueError(
                f"pp.refit_quantification: {len(unknown)} transcripts in "
                f"the quant matrix are NOT in ldata.mod['transcript'].var_names "
                f"(first few: {unknown[:3]!r}). Set drop_unknown_tx=True "
                f"to ignore them, or align catalogs."
            )
    tx_idx_in_catalog = {t: i for i, t in enumerate(tx_ad.var_names)}
    quant_tx_kept = [t for t in quant_tx if t in catalog_tx]
    if not quant_tx_kept:
        raise ValueError(
            "pp.refit_quantification: after dropping unknown transcripts "
            "the quant matrix is empty."
        )
    quant_keep_col = np.asarray(
        [i for i, t in enumerate(quant_tx) if t in catalog_tx],
        dtype=np.int64,
    )
    target_col = np.asarray(
        [tx_idx_in_catalog[t] for t in quant_tx_kept], dtype=np.int64,
    )

    # Build the refit matrix in catalog orientation (cells × catalog_tx).
    refit_dense = np.zeros(tx_ad.shape, dtype=np.float64)
    qmat = (
        quant_X.toarray() if sp.issparse(quant_X) else np.asarray(quant_X)
    ).astype(np.float64)
    refit_dense[:, target_col] = qmat[row_perm][:, quant_keep_col]

    catalog_tx_kept = set(quant_tx_kept)
    zeroed = [
        t for t in tx_ad.var_names if t not in catalog_tx_kept
    ]
    if zeroed and mode == "replace":
        import warnings as _warnings
        _warnings.warn(
            f"pp.refit_quantification: {len(zeroed)} transcripts in the "
            f"catalog were not quantified by the refit model and will be "
            f"set to 0 in .X (mode='replace'). First few: {zeroed[:5]!r}. "
            f"Use mode='weighted_avg' to retain original values."
        )

    refit_sparse = sp.csr_matrix(refit_dense.astype(np.float32))

    # Snapshot detection-aware counts before any overwrite.
    detection_X = tx_ad.X
    detection_layer = (
        detection_X.copy() if sp.issparse(detection_X)
        else np.asarray(detection_X).copy()
    )

    tx_ad.layers[layer_em] = refit_sparse
    tx_ad.layers[layer_detection] = detection_layer

    if mode == "replace":
        tx_ad.X = refit_sparse
    else:
        merged_dense = _weighted_average(
            detection=detection_layer, refit=refit_dense, infreps=infreps,
        )
        tx_ad.X = sp.csr_matrix(merged_dense.astype(np.float32))

    tx_ad.uns["refit_quantification"] = {
        "mode": mode,
        "n_overlap_cells": int(len(overlap_cells)),
        "n_unknown_tx_dropped": int(len(unknown)),
        "layer_em": layer_em,
        "layer_detection": layer_detection,
    }

    # Upstream pipelines emit (n_reps, n_cells, n_tx). varm only takes
    # per-var vectors, so we store the per-tx variance (averaged across
    # cells) in varm["infreps"]; full 3-D bootstrap goes to
    # uns["infreps_3d"] for callers that need it.
    if infreps is not None:
        infreps_arr = (
            infreps.toarray() if sp.issparse(infreps) else np.asarray(infreps)
        ).astype(np.float64)
        if infreps_arr.ndim == 3:
            per_tx_var = infreps_arr.var(axis=0).mean(axis=0)
            tx_ad.uns["infreps_3d"] = infreps_arr.astype(np.float32)
        elif infreps_arr.ndim == 2:
            # 2-D input is already per-(cell, tx) variance.
            per_tx_var = infreps_arr.mean(axis=0)
        else:
            per_tx_var = None
        if per_tx_var is not None and per_tx_var.size == tx_ad.n_vars:
            tx_ad.varm["infreps"] = per_tx_var.reshape(-1, 1).astype(np.float32)

    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _coerce_quant(
    quant: AnnData | pd.DataFrame,
) -> tuple[sp.spmatrix | np.ndarray, list[str], list[str]]:
    """Pull (matrix, cell_names, tx_names) out of either input form."""
    if isinstance(quant, AnnData):
        return quant.X, list(quant.obs_names), list(quant.var_names)
    if isinstance(quant, pd.DataFrame):
        return (
            quant.to_numpy(),
            list(quant.index.astype(str)),
            list(quant.columns.astype(str)),
        )
    raise ValueError(
        f"pp.refit_quantification: quant must be AnnData or DataFrame; "
        f"got {type(quant).__name__}."
    )


def _weighted_average(
    *,
    detection,
    refit: np.ndarray,
    infreps: Optional[np.ndarray | sp.spmatrix],
) -> np.ndarray:
    """Per-cell-per-tx weighted average of detection + refit.

    Weights:

      - When ``infreps`` is supplied as 2-D variance:
        ``w_refit = 1 / (var + eps)``, normalized vs equal-weight
        detection. Cells with high refit variance get more weight on
        detection.
      - When ``infreps`` is supplied as 3-D bootstrap samples
        ``(n_reps, n_cells, n_tx)``: compute per-(cell, tx) variance
        across reps, then proceed as 2-D.
      - When ``infreps`` is None: equal 50/50 blend.
    """
    det = (
        detection.toarray() if sp.issparse(detection)
        else np.asarray(detection)
    ).astype(np.float64)
    if infreps is None:
        return 0.5 * det + 0.5 * refit

    infreps_arr = (
        infreps.toarray() if sp.issparse(infreps) else np.asarray(infreps)
    ).astype(np.float64)
    if infreps_arr.ndim == 3:
        var = infreps_arr.var(axis=0)
    elif infreps_arr.ndim == 2:
        var = infreps_arr
    else:
        raise ValueError(
            f"pp.refit_quantification: infreps must be 2-D (var) or 3-D "
            f"(bootstrap reps); got shape {infreps_arr.shape}."
        )
    if var.shape != refit.shape:
        raise ValueError(
            f"pp.refit_quantification: infreps variance shape "
            f"{var.shape} does not match refit shape {refit.shape}."
        )
    eps = 1e-9
    w_refit = 1.0 / (var + eps)
    # Detection weight = median(refit weight) so cells with truly huge
    # refit variance fall back to detection rather than a noisy refit.
    med = float(np.median(w_refit[np.isfinite(w_refit)]))
    w_det = np.full_like(w_refit, fill_value=med, dtype=np.float64)
    w_sum = w_refit + w_det
    w_sum[w_sum == 0] = 1.0
    return (w_det * det + w_refit * refit) / w_sum
