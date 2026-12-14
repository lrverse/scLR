"""Differential 3' UTR length between cell groups.

Runs a two-sided Mann-Whitney U test per gene on the per-cell weighted
3' UTR length matrix produced by :func:`sclr.pp.utr3_length_matrix`,
skipping cells where the gene was unexpressed (NaN).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import (
    require_layer,
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair, mannwhitneyu_two_sided
from sclr.pp._mudata_utils import safe_copy

__all__ = ["differential_utr3_length"]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "median_utr3_a", "median_utr3_b", "delta_utr3",
    "u_stat", "p_value", "p_adj", "significant", "n_a", "n_b",
]
_RESULT_DTYPES: dict[str, str] = {
    "median_utr3_a": "float64",
    "median_utr3_b": "float64",
    "delta_utr3": "float64",
    "u_stat": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "significant": "bool",
    "n_a": "int64",
    "n_b": "int64",
}
_GENE_CHUNK = 256


def _empty_utr3_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in _RESULT_COLS}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[_RESULT_COLS]


def differential_utr3_length(
    ldata: LongData,
    groupby: str,
    *,
    layer: str = "utr3_length",
    reference: str | None = None,
    min_cells_per_group: int = 10,
    min_delta: float = 0.0,
    key_added: str = "differential_utr3",
    copy: bool = False,
) -> LongData | None:
    """Test each gene for a 3' UTR length shift between cell groups.

    Parameters
    ----------
    ldata
        Container with ``mod['gene'].layers[layer]`` (from
        :func:`sclr.pp.utr3_length_matrix`).
    groupby
        Column of ``ldata.mod['gene'].obs`` with the cell group labels
        (missing / NaN labels raise :class:`ValueError`).
    layer
        Layer of ``mod['gene']`` holding per-cell 3' UTR lengths (nt).
    reference
        Test ``(reference, g)`` for every other group ``g``; ``None``
        tests every unordered pair.
    min_cells_per_group
        Minimum cells with a finite 3' UTR length in each group (``>= 1``).
    min_delta
        Minimum ``|delta_utr3|`` (nt) required alongside ``p_adj < 0.05``
        to flag ``significant``.
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``median_utr3_a``, ``median_utr3_b``, ``delta_utr3`` (``group_a −
    group_b``, positive when ``group_a`` has the longer 3' UTR),
    ``u_stat``, ``p_value``, ``p_adj`` (BH per pair), ``significant``,
    ``n_a`` and ``n_b``.
    """
    if min_cells_per_group < 1:
        msg = f"min_cells_per_group must be >= 1; got {min_cells_per_group!r}"
        raise ValueError(msg)
    if not np.isfinite(min_delta) or min_delta < 0.0:
        msg = f"min_delta must be finite and >= 0; got {min_delta!r}"
        raise ValueError(msg)

    gene = ldata.require("gene")
    utr3_raw = require_layer(
        gene, layer, modality="gene", producer="sclr.pp.utr3_length_matrix",
    )
    groups = resolve_group_labels(ldata, groupby, modality="gene")
    group_labels = sorted(pd.unique(groups).tolist())
    pairs = resolve_group_pairs(group_labels, reference=reference)
    group_rows = {g: np.flatnonzero(groups == g) for g in group_labels}
    gene_ids = gene.var_names.to_numpy()

    if hasattr(utr3_raw, "to_memory"):
        utr3_raw = utr3_raw.to_memory()
    is_sp = sp.issparse(utr3_raw)
    utr3_src = utr3_raw.tocsc() if is_sp else np.asarray(utr3_raw)

    rows: list[dict] = []
    n_genes = gene.n_vars
    for start in range(0, n_genes, _GENE_CHUNK):
        end = min(start + _GENE_CHUNK, n_genes)
        blk = utr3_src[:, start:end]
        # Store column-contiguous (chunk_size, n_obs) so per-gene slices hit L1 cache.
        blk_T = np.ascontiguousarray(
            (blk.toarray() if is_sp else blk).T, dtype=np.float64,
        )
        for local_i in range(end - start):
            col = blk_T[local_i]
            per_g: dict[str, tuple[np.ndarray, float, float, float]] = {}
            for g in group_labels:
                v = col[group_rows[g]]
                v = v[np.isfinite(v)]
                if v.size >= min_cells_per_group:
                    per_g[g] = (v, float(np.median(v)), float(v.min()), float(v.max()))
            if len(per_g) < 2:
                continue
            gene_id = str(gene_ids[start + local_i])
            for g_a, g_b in pairs:
                ea = per_g.get(g_a)
                eb = per_g.get(g_b)
                if ea is None or eb is None:
                    continue
                vals_a, med_a, min_a, max_a = ea
                vals_b, med_b, min_b, max_b = eb
                if min(min_a, min_b) == max(max_a, max_b):
                    u_stat, p_val = float(vals_a.size * vals_b.size / 2.0), 1.0
                else:
                    u_stat, p_val = mannwhitneyu_two_sided(vals_a, vals_b)
                rows.append({
                    "gene_id": gene_id, "group_a": g_a, "group_b": g_b,
                    "median_utr3_a": med_a, "median_utr3_b": med_b,
                    "delta_utr3": med_a - med_b,
                    "u_stat": u_stat, "p_value": p_val,
                    "n_a": int(vals_a.size), "n_b": int(vals_b.size),
                })

    if rows:
        df = apply_bh_per_pair(pd.DataFrame(rows), p_col="p_value")
        df["significant"] = (df["p_adj"] < 0.05) & (df["delta_utr3"].abs() >= min_delta)
        df = df.set_index(_INDEX_COLS)[_RESULT_COLS]
    else:
        df = _empty_utr3_frame()

    if copy:
        ldata = safe_copy(ldata)
        gene = ldata.require("gene")
    write_uns_payload(
        gene,
        key_added,
        params={
            "groupby": groupby,
            "layer": layer,
            "reference": reference,
            "min_cells_per_group": min_cells_per_group,
            "min_delta": min_delta,
        },
        tables={"results": df},
    )
    return ldata if copy else None
