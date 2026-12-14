"""Per-cell, per-gene isoform Shannon entropy and differential diversity.

For each cell and gene with ≥ ``min_tx_per_gene`` annotated transcripts,
``H(c, g) = −Σ_k p_{c,k} log_base(p_{c,k})`` where ``p_{c,k}`` is
transcript ``k``'s share of gene ``g``'s reads in cell ``c``. Cells
below ``min_total_per_cell_gene`` reads get NaN so dropout is never
averaged in as zero diversity. With ``groupby``, every pair of groups is
compared per gene by two-sided Mann-Whitney U on the non-NaN entropies.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import (
    require_layer,
    resolve_gene_groups,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import bh_fdr, mannwhitneyu_two_sided
from sclr._stats._usage import _entropy_block
from sclr.pp._mudata_utils import safe_copy

__all__ = ["isoform_diversity"]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "mean_entropy_a", "mean_entropy_b", "delta_entropy",
    "U_statistic", "p_value", "p_adj", "n_a", "n_b",
]
_RESULT_DTYPES: dict[str, str] = {
    "mean_entropy_a": "float64",
    "mean_entropy_b": "float64",
    "delta_entropy": "float64",
    "U_statistic": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "n_a": "int64",
    "n_b": "int64",
}
_GENE_CHUNK = 512


def _empty_diversity_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in _RESULT_COLS}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[_RESULT_COLS]


def isoform_diversity(
    ldata: LongData,
    *,
    layer: str | None = None,
    base: float = 2.0,
    min_tx_per_gene: int = 2,
    min_total_per_cell_gene: int = 1,
    groupby: str | None = None,
    reference: str | None = None,
    key_added: str = "isoform_diversity",
    copy: bool = False,
) -> LongData | None:
    """Compute per-cell isoform entropy and (optionally) test it across groups.

    Parameters
    ----------
    ldata
        Container with ``mod['gene']`` and ``mod['transcript']`` (bearing
        ``var['gene_id']``).
    layer
        Transcript count layer; ``None`` reads ``.X``.
    base
        Logarithm base (``> 1``): ``2.0`` gives bits, ``math.e`` gives nats.
    min_tx_per_gene
        Minimum annotated transcripts a gene needs to be scored (``>= 1``).
    min_total_per_cell_gene
        Minimum reads a cell needs in a gene for a finite entropy value.
    groupby
        Column of ``ldata.mod['gene'].obs`` (or ``ldata.obs``); when given,
        a Mann-Whitney U test compares every group pair per gene (NaN
        labels are excluded).
    reference
        Test ``(reference, g)`` for every other group ``g``; ``None``
        tests every unordered pair.
    key_added
        Key under ``ldata.mod['gene'].uns`` for the group test.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. Writes ``ldata.mod['gene'].layers
    ['isoform_entropy']`` (float32, NaN where unmeasured)
    and ``ldata.mod['gene'].obs['isoform_entropy_mean']``. With
    ``groupby``, ``ldata.mod['gene'].uns[key_added]['tables']['results']``
    is indexed by ``(gene_id, group_a, group_b)`` with
    ``mean_entropy_a``, ``mean_entropy_b``, ``delta_entropy``
    (``b − a``), ``U_statistic``, ``p_value``, ``p_adj`` (BH across all
    tested rows), ``n_a`` and ``n_b``.
    """
    if not np.isfinite(base) or base <= 1.0:
        msg = f"base must be finite and > 1.0; got {base!r}"
        raise ValueError(msg)
    if min_tx_per_gene < 1:
        msg = f"min_tx_per_gene must be >= 1; got {min_tx_per_gene!r}"
        raise ValueError(msg)
    if min_total_per_cell_gene < 0:
        msg = f"min_total_per_cell_gene must be >= 0; got {min_total_per_cell_gene!r}"
        raise ValueError(msg)

    gene = ldata.require("gene")
    tx = ldata.require("transcript")
    if not tx.obs_names.equals(gene.obs_names):
        row_order = tx.obs_names.get_indexer(gene.obs_names)
        if (row_order < 0).any():
            n_miss = int((row_order < 0).sum())
            msg = (
                f"{n_miss} cell(s) in mod['gene'] are absent from mod['transcript']; "
                "harmonise cell barcodes first."
            )
            raise ValueError(msg)
    else:
        row_order = None

    group_masks: dict[str, np.ndarray] = {}
    pairs: list[tuple[str, str]] = []
    if groupby is not None:
        if groupby in gene.obs.columns:
            raw_grp = gene.obs[groupby]
        elif groupby in ldata.obs.columns:
            raw_grp = ldata.obs[groupby].reindex(gene.obs_names)
        else:
            raise KeyError(groupby)
        valid_grp = raw_grp.notna().to_numpy()
        grp_str = np.full(gene.n_obs, None, dtype=object)
        if valid_grp.any():
            vpos = np.flatnonzero(valid_grp)
            grp_str[vpos] = raw_grp.iloc[vpos].astype(str).to_numpy()
            group_labels = sorted(pd.unique(grp_str[vpos]).tolist())
        else:
            group_labels = []
        pairs = resolve_group_pairs(group_labels, reference=reference)
        group_masks = {g: grp_str == g for g in group_labels}

    raw_X = require_layer(tx, layer, modality="transcript")
    gene_to_cols = {
        g: cols for g, cols in resolve_gene_groups(tx).items()
        if len(cols) >= min_tx_per_gene
    }

    if hasattr(raw_X, "to_memory"):
        raw_X = raw_X.to_memory()
    if row_order is not None:
        raw_X = raw_X.tocsr()[row_order] if sp.issparse(raw_X) else np.asarray(raw_X)[row_order]
    X_src = raw_X.tocsc() if sp.issparse(raw_X) else np.asarray(raw_X)

    log_base = math.log(base)
    n_obs, n_gene_vars = gene.n_obs, gene.n_vars
    entropy_layer = np.full((n_obs, n_gene_vars), np.nan, dtype=np.float32)
    row_sum = np.zeros(n_obs, dtype=np.float64)
    row_cnt = np.zeros(n_obs, dtype=np.int64)

    gene_var_pos = {str(g): i for i, g in enumerate(gene.var_names)}
    items = list(gene_to_cols.items())
    group_labels_list = list(group_masks)
    rows: list[dict] = []

    for start in range(0, len(items), _GENE_CHUNK):
        chunk = items[start:start + _GENE_CHUNK]
        col_parts: list[np.ndarray] = []
        code_parts: list[np.ndarray] = []
        for local_g, (_g_id, cols) in enumerate(chunk):
            col_parts.append(cols)
            code_parts.append(np.full(len(cols), local_g, dtype=np.int64))
        chunk_cols = np.concatenate(col_parts)
        sub_codes = np.concatenate(code_parts)

        H_blk = _entropy_block(
            X_src[:, chunk_cols], sub_codes, len(chunk), min_total_per_cell_gene,
        ) / log_base

        finite = np.isfinite(H_blk)
        row_sum += np.where(finite, H_blk, 0.0).sum(axis=1)
        row_cnt += finite.sum(axis=1)

        for local_g, (g_id, _cols) in enumerate(chunk):
            pos = gene_var_pos.get(g_id)
            if pos is not None:
                entropy_layer[:, pos] = H_blk[:, local_g].astype(np.float32)

        if groupby is not None:
            for local_g, (g_id, _cols) in enumerate(chunk):
                col_h = H_blk[:, local_g]
                col_fin = finite[:, local_g]
                per_g: dict[str, tuple[np.ndarray, float]] = {}
                for g_lab in group_labels_list:
                    vals = col_h[group_masks[g_lab] & col_fin]
                    if vals.size >= 2:
                        per_g[g_lab] = (vals, float(vals.mean()))
                for g_a, g_b in pairs:
                    ea = per_g.get(g_a)
                    eb = per_g.get(g_b)
                    if ea is None or eb is None:
                        continue
                    a_vals, mu_a = ea
                    b_vals, mu_b = eb
                    u_stat, p_val = mannwhitneyu_two_sided(a_vals, b_vals)
                    rows.append({
                        "gene_id": g_id, "group_a": g_a, "group_b": g_b,
                        "mean_entropy_a": mu_a,
                        "mean_entropy_b": mu_b,
                        "delta_entropy": mu_b - mu_a,
                        "U_statistic": u_stat,
                        "p_value": p_val,
                        "n_a": int(a_vals.size), "n_b": int(b_vals.size),
                    })

    entropy_mean = np.divide(
        row_sum, row_cnt,
        out=np.full(n_obs, np.nan, dtype=np.float64),
        where=row_cnt > 0,
    ).astype(np.float32)

    if copy:
        ldata = safe_copy(ldata)
        gene = ldata.require("gene")
    gene.layers["isoform_entropy"] = entropy_layer
    gene.obs["isoform_entropy_mean"] = entropy_mean
    if groupby is None:
        return ldata if copy else None

    if rows:
        df = pd.DataFrame(rows)
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy(dtype=np.float64))
        df = df.set_index(_INDEX_COLS)[_RESULT_COLS]
    else:
        df = _empty_diversity_frame()

    write_uns_payload(
        gene,
        key_added,
        params={
            "layer": layer,
            "base": float(base),
            "min_tx_per_gene": int(min_tx_per_gene),
            "min_total_per_cell_gene": int(min_total_per_cell_gene),
            "groupby": groupby,
            "reference": reference,
        },
        tables={"results": df},
        summary={
            "n_genes_tested": int(df.index.get_level_values("gene_id").nunique()),
            "n_pairs_tested": len(df),
            "n_sig_at_fdr_0_05": int((df["p_adj"] < 0.05).sum()),
        },
    )
    return ldata if copy else None
