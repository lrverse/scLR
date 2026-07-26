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
quantification refit verbatim (whether or not it became ``.X``), and
``var["refit_quantified"]`` marks which catalog transcripts the EM
actually covered.
"""

from __future__ import annotations

import warnings
from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData
from sclr._resolvers import resolve_modality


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

    Alignment
    ---------
    Both axes align **by name**, never by position: cells by
    ``obs_names`` (the quant matrix may be in any cell order, but must
    cover *every* cell of ``mod['transcript']``), transcripts by
    ``var_names``.

    Catalog transcripts the refit does not quantify keep
    ``var["refit_quantified"] == False``. Read that column before
    interpreting a zero — under ``mode="replace"`` those columns are
    **zero-filled in ``.X``, meaning "the EM never saw this transcript",
    not "the EM measured zero"** (a warning names the count).
    ``mode="weighted_avg"`` instead leaves their detection counts
    untouched.

    Parameters
    ----------
    ldata
        Target :class:`LongData` (must already have ``mod["transcript"]``).
    quant
        The refit matrix in one of two forms:

        - :class:`anndata.AnnData` shape (cells × transcripts) — its
          ``obs_names`` must cover ``ldata.mod['transcript'].obs_names``;
          ``var_names`` must be a subset of the catalog's unless
          ``drop_unknown_tx=True``.
        - :class:`pandas.DataFrame` shape (cells × transcripts) — same
          orientation; rows are cells, columns are transcript IDs.

        Duplicate transcript IDs raise: which duplicate wins would
        otherwise silently decide the counts.
    mode
        ``"replace"`` (default) — overwrite ``tx.X`` with the refit.
        ``"weighted_avg"`` — per (cell, tx) weighted average of
        detection ``.X`` and refit over the quantified transcripts;
        weights from ``infreps`` when provided, else equal weights.
    infreps
        Optional inferential-replicate variance estimates. Either a 2-D
        array of variance per (cell, tx), OR a 3-D array of bootstrap
        samples shape ``(n_reps, n_cells, n_tx)`` from which the
        variance is computed. Either way the shape must match
        ``mod['transcript']``. Used as blend weights only by
        ``mode="weighted_avg"``; in both modes the per-transcript mean
        variance is written to ``varm["infreps"]`` and a 3-D input is
        stashed verbatim in ``uns["infreps_3d"]``.
    drop_unknown_tx
        When True, transcripts present in ``quant`` but absent from
        ``ldata.mod['transcript'].var_names`` are dropped (the
        detection catalog decides which novel isoforms exist; oarfish
        output occasionally contains synonyms or genes-as-transcripts);
        the number dropped is recorded in
        ``uns["refit_quantification"]["n_unknown_tx_dropped"]``. When
        False (default), unknown transcripts raise so the caller decides.
    layer_em, layer_detection
        Layer names to write the refit and the prior counts into.
        Defaults: ``"em_counts"`` for refit output, ``"counts_detection"``
        for the preserved detection-aware counts.
    copy
        ``False`` (default) mutates ``ldata`` in place and returns
        ``None``; ``True`` returns a modified copy.

    Notes
    -----
    EM refits are **fractional** counts (oarfish emits values like
    ``3.7``), so ``layers["em_counts"]`` trips the count gate, which
    rejects non-integers by default because that is what catches a layer
    someone normalised by mistake. Downstream tools whose likelihood is
    defined on non-negative reals take ``allow_fractional_counts=True``
    to accept it — :func:`sclr.tl.dtu` (``dirichlet_multinomial`` /
    ``beta_binomial`` / ``pseudobulk_glm``),
    :func:`sclr.tl.splicing_variability`,
    :func:`sclr.tl.differential_variability`,
    :func:`sclr.pp.isoform_state`, and the compositional tests
    (:func:`sclr.tl.apa_test` and friends) other than ``method="fisher"``.
    Tests built on χ²-with-integer-tables or exact enumeration
    (:func:`sclr.tl.die`, :func:`sclr.tl.switch`) and the permutation
    tools that resample from a multinomial
    (:func:`sclr.tl.coordinated_splicing`,
    :func:`sclr.tl.differential_coordination`) have no such flag — round
    the layer yourself if you need them, and own the choice.

    Raises
    ------
    ValueError
        ``mode`` is unknown; ``mod['transcript']`` is absent; the quant
        matrix has no cell overlap or covers only some cells; it repeats
        a transcript ID; it carries transcripts outside the detection
        catalog and ``drop_unknown_tx=False``; or ``infreps`` is neither
        2-D nor 3-D / does not match ``mod['transcript'].shape``.
    """
    if copy:
        ldata = ldata.copy()
    if mode not in ("replace", "weighted_avg"):
        raise ValueError(
            f"pp.refit_quantification: mode={mode!r}; "
            f"expected 'replace' or 'weighted_avg'."
        )

    tx_ad = resolve_modality(ldata, "transcript")
    quant_X, quant_cells, quant_tx = _coerce_quant(quant)

    row_perm = _align_cells(tx_ad, quant_cells)
    scatter, target_col, n_unknown = _align_transcripts(
        tx_ad, quant_tx, drop_unknown_tx=drop_unknown_tx,
    )
    quantified = np.zeros(tx_ad.n_vars, dtype=bool)
    quantified[target_col] = True

    # Everything that can raise happens before the first mutation, so a
    # rejected call never leaves a half-merged modality behind.
    infreps_var, infreps_3d = _resolve_infreps(infreps, tx_ad.shape)

    # Scatter the quant columns into catalog order with a one-hot matmul:
    # a sparse quant matrix stays sparse the whole way through instead of
    # being materialised as a dense cells × catalog_tx float64 block.
    refit = quant_X[row_perm] @ scatter
    refit = (refit if sp.issparse(refit) else sp.csr_matrix(refit)).tocsr()
    refit = refit.astype(np.float32)

    detection_X = tx_ad.X
    detection = (
        detection_X.copy() if sp.issparse(detection_X)
        else np.asarray(detection_X).copy()
    )

    n_unquantified = int((~quantified).sum())
    if n_unquantified and mode == "replace":
        warnings.warn(
            f"pp.refit_quantification: {n_unquantified} transcript(s) in the "
            f"catalog were not quantified by the refit model and are set to 0 "
            f"in .X (mode='replace') — that is 'not measured', not 'measured "
            f"zero'. var['refit_quantified'] flags which columns the EM "
            f"covered. First few: {list(tx_ad.var_names[~quantified][:5])!r}. "
            f"Use mode='weighted_avg' to keep their detection counts.",
            UserWarning,
            stacklevel=2,
        )

    tx_ad.layers[layer_em] = refit
    tx_ad.layers[layer_detection] = detection
    tx_ad.var["refit_quantified"] = quantified
    tx_ad.X = refit if mode == "replace" else _blend(
        detection=detection, refit=refit, var=infreps_var,
        quantified=quantified,
    )

    if infreps_var is not None:
        if infreps_3d is not None:
            tx_ad.uns["infreps_3d"] = infreps_3d
        tx_ad.varm["infreps"] = (
            infreps_var.mean(axis=0).reshape(-1, 1).astype(np.float32)
        )

    tx_ad.uns["refit_quantification"] = {
        "mode": mode,
        "n_overlap_cells": int(tx_ad.n_obs),
        "n_unknown_tx_dropped": int(n_unknown),
        "n_unquantified_tx": n_unquantified,
        "layer_em": layer_em,
        "layer_detection": layer_detection,
    }
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _coerce_quant(
    quant: AnnData | pd.DataFrame,
) -> tuple[sp.spmatrix | np.ndarray, list[str], list[str]]:
    """Pull (matrix, cell_names, tx_names) out of either input form."""
    if isinstance(quant, AnnData):
        X = quant.X
        return (
            X if sp.issparse(X) else np.asarray(X),
            list(quant.obs_names),
            list(quant.var_names),
        )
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


def _align_cells(tx_ad: AnnData, quant_cells: list[str]) -> np.ndarray:
    """Row permutation taking the quant matrix into ``tx_ad.obs_names`` order."""
    quant_pos = {c: i for i, c in enumerate(quant_cells)}
    row_perm = np.fromiter(
        (quant_pos.get(c, -1) for c in tx_ad.obs_names),
        dtype=np.int64, count=tx_ad.n_obs,
    )
    n_covered = int((row_perm >= 0).sum())
    if n_covered == 0:
        raise ValueError(
            "pp.refit_quantification: no cell overlap between "
            "ldata.mod['transcript'].obs_names and the quant matrix. Harmonize barcodes "
            "first (pp.harmonize_barcodes) or pass a matching reference."
        )
    if n_covered != tx_ad.n_obs:
        raise ValueError(
            f"pp.refit_quantification: quant matrix covers "
            f"{n_covered} of {tx_ad.n_obs} cells. Subset "
            f"ldata first, or harmonize barcodes."
        )
    return row_perm


def _align_transcripts(
    tx_ad: AnnData, quant_tx: list[str], *, drop_unknown_tx: bool,
) -> tuple[sp.csr_matrix, np.ndarray, int]:
    """Build the (n_quant_tx × n_catalog_tx) one-hot column scatter.

    Returns the scatter matrix, the catalog column indices it fills, and
    the number of quant transcripts dropped as unknown.
    """
    if len(set(quant_tx)) != len(quant_tx):
        dup = pd.Index(quant_tx)
        dup = list(dup[dup.duplicated()][:3])
        raise ValueError(
            f"pp.refit_quantification: the quant matrix repeats transcript "
            f"id(s) (e.g. {dup!r}); which column wins would silently decide "
            f"the merged counts. De-duplicate the quantifier output first."
        )
    catalog_pos = {t: i for i, t in enumerate(tx_ad.var_names)}
    target = np.fromiter(
        (catalog_pos.get(t, -1) for t in quant_tx),
        dtype=np.int64, count=len(quant_tx),
    )
    known = target >= 0
    n_unknown = int((~known).sum())
    if n_unknown and not drop_unknown_tx:
        first = [t for t, ok in zip(quant_tx, known) if not ok][:3]
        raise ValueError(
            f"pp.refit_quantification: {n_unknown} transcripts in "
            f"the quant matrix are NOT in ldata.mod['transcript'].var_names "
            f"(first few: {first!r}). Set drop_unknown_tx=True "
            f"to ignore them, or align catalogs."
        )
    keep = np.flatnonzero(known)
    if keep.size == 0:
        raise ValueError(
            "pp.refit_quantification: after dropping unknown transcripts "
            "the quant matrix is empty."
        )
    target_col = target[keep]
    scatter = sp.csr_matrix(
        (np.ones(keep.size, dtype=np.float32), (keep, target_col)),
        shape=(len(quant_tx), tx_ad.n_vars),
    )
    return scatter, target_col, n_unknown


def _resolve_infreps(
    infreps: Optional[np.ndarray | sp.spmatrix], shape: tuple[int, int],
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Validate ``infreps`` → (per-(cell, tx) variance, raw 3-D or None)."""
    if infreps is None:
        return None, None
    arr = (
        infreps.toarray() if sp.issparse(infreps) else np.asarray(infreps)
    ).astype(np.float64)
    if arr.ndim == 3:
        var, raw = arr.var(axis=0), arr.astype(np.float32)
    elif arr.ndim == 2:
        var, raw = arr, None
    else:
        raise ValueError(
            f"pp.refit_quantification: infreps must be 2-D (per-(cell, tx) "
            f"variance) or 3-D (n_reps, n_cells, n_tx); got shape {arr.shape}."
        )
    if var.shape != shape:
        raise ValueError(
            f"pp.refit_quantification: infreps variance shape {var.shape} "
            f"does not match mod['transcript'] shape {shape}."
        )
    return var, raw


def _blend(
    *,
    detection,
    refit: sp.csr_matrix,
    var: Optional[np.ndarray],
    quantified: np.ndarray,
) -> sp.csr_matrix:
    """Per-cell-per-tx weighted average of detection + refit.

    Weights:

      - ``var`` is ``None``: equal 50/50 blend.
      - ``var`` is per-(cell, tx) refit variance: ``w_refit = 1/(var+eps)``
        against a constant detection weight of ``median(w_refit)``, so
        cells whose refit variance is huge fall back to detection rather
        than to a noisy refit.

    Transcripts the refit never quantified keep their detection value
    verbatim — blending them toward a refit of 0 would report a
    fabricated halving of counts the EM never measured.
    """
    if var is None:
        w_det = np.where(quantified, 0.5, 1.0)
        if sp.issparse(detection):
            merged = (detection @ sp.diags(w_det)) + refit * 0.5
            return merged.tocsr().astype(np.float32)
        merged = np.asarray(detection, dtype=np.float64) * w_det
        merged += refit.toarray() * 0.5
        return sp.csr_matrix(merged.astype(np.float32))

    det = (
        detection.toarray() if sp.issparse(detection) else np.asarray(detection)
    ).astype(np.float64)
    eps = 1e-9
    w_refit = 1.0 / (var + eps)
    med = float(np.median(w_refit[np.isfinite(w_refit)]))
    w_det = np.full_like(w_refit, fill_value=med, dtype=np.float64)
    w_sum = w_refit + w_det
    w_sum[w_sum == 0] = 1.0
    merged = (w_det * det + w_refit * refit.toarray()) / w_sum
    merged[:, ~quantified] = det[:, ~quantified]
    return sp.csr_matrix(merged.astype(np.float32))
