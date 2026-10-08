"""Merge a quantification-only refit (oarfish, lr-kallisto) into ``mod["transcript"]``."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData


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
    prior counts move to ``layers["counts_detection"]``, the refit is also
    kept in ``layers["em_counts"]``, ``var["refit_quantified"]`` marks the
    transcripts the refit covered (the others are zero-filled) and
    ``uns["refit_quantification"]`` records the counts.
    """
    if copy:
        ldata = ldata.copy()
    tx = ldata.require("transcript")
    if isinstance(quant, AnnData):
        X, cells, tx_ids = quant.X, list(quant.obs_names), list(quant.var_names)
    elif isinstance(quant, pd.DataFrame):
        X, cells, tx_ids = quant.to_numpy(), list(quant.index.astype(str)), list(quant.columns.astype(str))
    else:
        msg = f"quant must be AnnData or DataFrame, got {type(quant).__name__}"
        raise TypeError(msg)

    row = pd.Index(cells).get_indexer(tx.obs_names)
    if (row < 0).any():
        msg = f"quant covers {int((row >= 0).sum())} of {tx.n_obs} cells; harmonize barcodes or subset ldata first"
        raise ValueError(msg)
    if pd.Index(tx_ids).has_duplicates:
        msg = "quant repeats transcript id(s); de-duplicate the quantifier output first"
        raise ValueError(msg)
    col = tx.var_names.get_indexer(tx_ids)
    known = col >= 0
    if not known.all() and not drop_unknown_tx:
        msg = (
            f"{int((~known).sum())} quant transcript(s) are not in mod['transcript'].var_names "
            f"(e.g. {[t for t, k in zip(tx_ids, known, strict=False) if not k][:3]!r}); pass drop_unknown_tx=True to ignore them"
        )
        raise ValueError(msg)
    rows = np.flatnonzero(known)
    scatter = sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, col[known])), shape=(len(tx_ids), tx.n_vars),
    )
    refit = sp.csr_matrix(X[row] @ scatter, dtype=np.float32)
    quantified = np.zeros(tx.n_vars, dtype=bool)
    quantified[col[known]] = True
    n_unquantified = int((~quantified).sum())
    if n_unquantified:
        warnings.warn(
            f"{n_unquantified} catalog transcript(s) were not quantified by the refit and are "
            f"zero in .X (e.g. {list(tx.var_names[~quantified][:5])!r}); see var['refit_quantified']",
            UserWarning, stacklevel=2,
        )
    tx.layers["counts_detection"] = tx.X.copy()
    tx.layers["em_counts"] = refit
    tx.var["refit_quantified"] = quantified
    tx.X = refit.copy()
    tx.uns["refit_quantification"] = {
        "n_unknown_tx_dropped": int((~known).sum()),
        "n_unquantified_tx": n_unquantified,
    }
    return ldata if copy else None
