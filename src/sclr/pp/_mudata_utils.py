"""MuData-safe ``update()`` wrapper for global ``obsm`` / ``obsp`` / ``varm`` / ``varp``.

``mudata 0.3.x``'s ``update()`` crashes on integer-dtype ``obsm`` arrays,
wipes user ``obsm``/``obsp`` on barcode renames, and triggers SciPy 2D fancy
indexing (dense ``O(N^2)`` allocation) on sparse ``obsp`` graphs such as WNN
connectivities. Detaching user mappings before ``ldata.update()`` and slicing
them via ``O(nnz)`` 1D indexing avoids all three failure modes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData


def _slice_axis_map(val, idx: np.ndarray):
    if isinstance(val, pd.DataFrame):
        return val.iloc[idx].copy()
    if sp.issparse(val):
        return val.tocsr()[idx, :].copy()
    return np.asarray(val)[idx].copy()


def _slice_pairwise_map(val, idx: np.ndarray):
    if sp.issparse(val):
        return val.tocsr()[idx, :][:, idx].copy()
    return np.asarray(val)[np.ix_(idx, idx)].copy()


def safe_update(
    ldata: LongData,
    *,
    obs_idx: np.ndarray | None = None,
    preserve_obs: bool = True,
    var_idx: np.ndarray | None = None,
    preserve_var: bool = False,
) -> None:
    """Call ``ldata.update()`` while preserving user ``obsm``/``obsp`` (and optionally ``varm``/``varp``)."""
    mod_keys = set(ldata.mod.keys())
    saved_obsm: dict = {}
    saved_obsp: dict = {}
    saved_varm: dict = {}
    saved_varp: dict = {}

    if preserve_obs:
        for k in [k for k in list(ldata.obsm.keys()) if k not in mod_keys]:
            saved_obsm[k] = ldata.obsm.pop(k)
        for k in list(ldata.obsp.keys()):
            saved_obsp[k] = ldata.obsp.pop(k)

    if preserve_var:
        for k in [k for k in list(ldata.varm.keys()) if k not in mod_keys]:
            saved_varm[k] = ldata.varm.pop(k)
        for k in list(ldata.varp.keys()):
            saved_varp[k] = ldata.varp.pop(k)

    ldata.update()

    if preserve_obs:
        for k, v in saved_obsm.items():
            ldata.obsm[k] = v if obs_idx is None else _slice_axis_map(v, obs_idx)
        for k, v in saved_obsp.items():
            ldata.obsp[k] = v if obs_idx is None else _slice_pairwise_map(v, obs_idx)

    if preserve_var:
        for k, v in saved_varm.items():
            ldata.varm[k] = v if var_idx is None else _slice_axis_map(v, var_idx)
        for k, v in saved_varp.items():
            ldata.varp[k] = v if var_idx is None else _slice_pairwise_map(v, var_idx)
def _copy_mapping_value(val):
    if isinstance(val, pd.DataFrame):
        return val.copy()
    if sp.issparse(val):
        return val.copy()
    return np.array(val, copy=True)


def safe_copy(ldata: LongData) -> LongData:
    """Deep-copy ``ldata`` without triggering ``mudata 0.3.x``'s ``obsm``/``obsp`` bugs."""
    mod_keys = set(ldata.mod.keys())
    saved_obsm = {k: ldata.obsm.pop(k) for k in list(ldata.obsm.keys()) if k not in mod_keys}
    saved_obsp = {k: ldata.obsp.pop(k) for k in list(ldata.obsp.keys())}
    saved_varm = {k: ldata.varm.pop(k) for k in list(ldata.varm.keys()) if k not in mod_keys}
    saved_varp = {k: ldata.varp.pop(k) for k in list(ldata.varp.keys())}
    try:
        copied = ldata.copy()
    finally:
        for k, v in saved_obsm.items():
            ldata.obsm[k] = v
        for k, v in saved_obsp.items():
            ldata.obsp[k] = v
        for k, v in saved_varm.items():
            ldata.varm[k] = v
        for k, v in saved_varp.items():
            ldata.varp[k] = v
    for k, v in saved_obsm.items():
        copied.obsm[k] = _copy_mapping_value(v)
    for k, v in saved_obsp.items():
        copied.obsp[k] = _copy_mapping_value(v)
    for k, v in saved_varm.items():
        copied.varm[k] = _copy_mapping_value(v)
    for k, v in saved_varp.items():
        copied.varp[k] = _copy_mapping_value(v)
    return copied
