"""Merge a quantification-only refit (oarfish, lr-kallisto) into ``mod["transcript"]``."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import require_layer


def refit_quantification(
    ldata: LongData,
    quant: AnnData | pd.DataFrame,
    *,
    drop_unknown_tx: bool = False,
    copy: bool = False,
) -> LongData | None:
    """Replace ``mod["transcript"].X`` with an EM refit, aligning both axes by name.

    Parameters
    ----------
    ldata
        Target container.
    quant
        Cells × transcripts refit (``AnnData`` or ``DataFrame``); its cells
        must cover every cell of ``mod["transcript"]``, in any order.
    drop_unknown_tx
        Ignore transcripts of ``quant`` absent from ``mod["transcript"]``
        instead of raising.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy). ``.X`` becomes the refit (fractional counts;
    tools that need integers take ``allow_fractional_counts=True``), the
    prior counts move to ``layers["counts_detection"]`` (preserved on repeat
    refits), the refit is also kept in ``layers["em_counts"]``,
    ``var["refit_quantified"]`` marks the transcripts the refit covered (the
    others are zero-filled) and ``uns["refit_quantification"]`` records the
    counts.
    """
    tx_check = ldata.require("transcript")
    require_layer(tx_check, None, modality="transcript")

    if isinstance(quant, AnnData):
        q_X = require_layer(quant, None, modality="quant")
        cells = pd.Index(quant.obs_names.astype(str))
        tx_ids = pd.Index(quant.var_names.astype(str))
    elif isinstance(quant, pd.DataFrame):
        q_X = None
        cells = pd.Index(quant.index.astype(str))
        tx_ids = pd.Index(quant.columns.astype(str))
    else:
        msg = f"quant must be AnnData or DataFrame, got {type(quant).__name__}"
        raise TypeError(msg)

    if cells.has_duplicates:
        msg = "quant repeats cell barcode(s); de-duplicate the quantifier output first"
        raise ValueError(msg)
    if tx_ids.has_duplicates:
        msg = "quant repeats transcript id(s); de-duplicate the quantifier output first"
        raise ValueError(msg)

    row = cells.get_indexer(tx_check.obs_names.astype(str))
    if (row < 0).any():
        msg = f"quant covers {int((row >= 0).sum())} of {tx_check.n_obs} cells; harmonize barcodes or subset ldata first"
        raise ValueError(msg)
    col = tx_check.var_names.astype(str).get_indexer(tx_ids)
    known = col >= 0
    if not known.all() and not drop_unknown_tx:
        bad = [t for t, k in zip(tx_ids, known, strict=True) if not k][:3]
        msg = (
            f"{int((~known).sum())} quant transcript(s) are not in mod['transcript'].var_names "
            f"(e.g. {bad!r}); pass drop_unknown_tx=True to ignore them"
        )
        raise ValueError(msg)
    if len(tx_ids) > 0 and not known.any():
        msg = "none of the quant transcripts match mod['transcript'].var_names"
        raise ValueError(msg)

    known_pos = np.flatnonzero(known)
    dest_cols = col[known_pos]
    if isinstance(quant, pd.DataFrame):
        sub = quant.iloc[row, known_pos].to_numpy(dtype=np.float32, copy=False)
        if sub.size and not (np.isfinite(sub).all() and (sub >= 0.0).all()):
            msg = "quant contains negative, NaN, or infinite counts"
            raise ValueError(msg)
        nz_r, nz_c = np.nonzero(sub)
        refit = sp.csr_matrix(
            (sub[nz_r, nz_c].astype(np.float32, copy=False), (nz_r, dest_cols[nz_c])),
            shape=(tx_check.n_obs, tx_check.n_vars),
            dtype=np.float32,
        )
    else:
        if hasattr(q_X, "to_memory"):
            q_X = q_X.to_memory()
        sub_X = q_X[row]
        if sp.issparse(sub_X):
            sub_csr = sub_X.tocsr(copy=False)
            if sub_csr.data.size and not (np.isfinite(sub_csr.data).all() and (sub_csr.data >= 0.0).all()):
                msg = "quant contains negative, NaN, or infinite counts"
                raise ValueError(msg)
            scatter = sp.csr_matrix(
                (np.ones(known_pos.size, dtype=np.float32), (known_pos, dest_cols)),
                shape=(len(tx_ids), tx_check.n_vars),
            )
            refit = (sub_csr.astype(np.float32, copy=False) @ scatter).tocsr()
        else:
            sub_arr = np.asarray(sub_X, dtype=np.float32)[:, known_pos]
            if sub_arr.size and not (np.isfinite(sub_arr).all() and (sub_arr >= 0.0).all()):
                msg = "quant contains negative, NaN, or infinite counts"
                raise ValueError(msg)
            nz_r, nz_c = np.nonzero(sub_arr)
            refit = sp.csr_matrix(
                (sub_arr[nz_r, nz_c].astype(np.float32, copy=False), (nz_r, dest_cols[nz_c])),
                shape=(tx_check.n_obs, tx_check.n_vars),
                dtype=np.float32,
            )
    refit.eliminate_zeros()

    quantified = np.zeros(tx_check.n_vars, dtype=bool)
    quantified[dest_cols] = True
    n_unquantified = int((~quantified).sum())
    if n_unquantified:
        warnings.warn(
            f"{n_unquantified} catalog transcript(s) were not quantified by the refit and are "
            f"zero in .X (e.g. {list(tx_check.var_names[~quantified][:5])!r}); see var['refit_quantified']",
            UserWarning, stacklevel=2,
        )

    if copy:
        ldata = ldata.copy()
    tx = ldata.mod["transcript"]
    if "counts_detection" not in tx.layers:
        tx.layers["counts_detection"] = tx.X.to_memory() if hasattr(tx.X, "to_memory") else tx.X.copy()
    tx.layers["em_counts"] = refit
    tx.var["refit_quantified"] = quantified
    tx.X = refit.copy()
    tx.uns.pop("log1p", None)
    tx.uns["refit_quantification"] = {
        "n_unknown_tx_dropped": int((~known).sum()),
        "n_unquantified_tx": n_unquantified,
    }
    return ldata if copy else None
