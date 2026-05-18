"""Isoform switch detection along a covariate.

For each gene, find transcripts whose dominant proportion changes
between two states of ``along`` (categorical) or across decile bins of
``along`` (continuous, e.g. pseudotime).

Output per gene: ``delta_pi_max`` (largest absolute Δπ between any
two states), ``switch_point`` (the state where Δπ is maximized — bin
index for continuous, state label for categorical), and a Welch t-test
p-value comparing the dominant transcript's proportion between the
two extreme states.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import ttest_ind

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.tl._utils import apply_bh_per_pair, gene_tx_groups


def switch(
    ldata: LongData,
    along: str,
    *,
    ref_state: Optional[Union[str, float]] = None,
    alt_state: Optional[Union[str, float]] = None,
    min_delta_pi: float = 0.2,
    layer: str = "proportion",
    n_bins: int = 10,
    key_added: str = "switch",
    copy: bool = False,
) -> Optional[LongData]:
    """Detect isoform switching between two states of ``along``.

    Parameters
    ----------
    along
        Column in ``ldata.gene.obs``. If categorical (object/str/category
        dtype), ``ref_state`` / ``alt_state`` pick the two states to
        compare. If numeric, the cells are binned into ``n_bins`` quantile
        bins and the extreme bins are compared (override by setting
        ``ref_state`` / ``alt_state`` to specific bin indices in
        ``range(n_bins)``).
    min_delta_pi
        Only report genes whose ``|delta_pi_max| >= min_delta_pi``.
    layer
        Layer on transcript modality to read from. Default ``"proportion"``
        (assumes :func:`pp.normalize_proportion` has run).
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(TRANSCRIPT, _caller="tl.switch")
    tx_ad = ldata.tx
    if layer not in tx_ad.layers:
        raise ValidationError(
            f"tl.switch: layer {layer!r} not found on transcript modality."
        )
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "tl.switch requires var['gene_id'] on the transcript modality."
        )
    if along not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.switch: along={along!r} not in gene.obs.columns."
        )

    P = tx_ad.layers[layer]
    P_dense = P.toarray() if sp.issparse(P) else np.asarray(P)
    P_dense = P_dense.astype(np.float64)

    col = ldata.gene.obs[along]
    if pd.api.types.is_numeric_dtype(col):
        bins = pd.qcut(col, q=n_bins, labels=False, duplicates="drop")
        states = bins.astype("Int64").to_numpy()
        unique_states = sorted([int(s) for s in pd.unique(bins.dropna())])
        if ref_state is None or alt_state is None:
            ref_state = unique_states[0]
            alt_state = unique_states[-1]
        ref_state = int(ref_state)
        alt_state = int(alt_state)
    else:
        valid = col.notna().to_numpy()
        states = np.full(len(col), None, dtype=object)
        states[valid] = col.loc[valid].astype(str).to_numpy()
        if isinstance(col.dtype, pd.CategoricalDtype):
            observed = set(states[valid].tolist())
            unique_states = [
                str(cat) for cat in col.cat.categories
                if str(cat) in observed
            ]
        else:
            unique_states = sorted(pd.unique(pd.Series(states[valid])).tolist())
        if ref_state is None or alt_state is None:
            if len(unique_states) < 2:
                raise ValidationError(
                    "tl.switch: along has fewer than 2 distinct states."
                )
            ref_state = unique_states[0]
            alt_state = unique_states[-1]
        ref_state = str(ref_state)
        alt_state = str(alt_state)

    mask_ref = (states == ref_state) if not pd.isna(ref_state) else np.zeros_like(states, bool)
    mask_alt = (states == alt_state) if not pd.isna(alt_state) else np.zeros_like(states, bool)
    if mask_ref.sum() < 2 or mask_alt.sum() < 2:
        raise ValidationError(
            f"tl.switch: not enough cells in ref_state={ref_state!r} "
            f"(n={mask_ref.sum()}) or alt_state={alt_state!r} "
            f"(n={mask_alt.sum()})."
        )

    gene_to_idx = gene_tx_groups(tx_ad.var["gene_id"])
    rows: list[dict] = []
    for gene, idx in gene_to_idx.items():
        if len(idx) < 2:
            continue
        cols = P_dense[:, idx]
        mean_ref = np.nanmean(cols[mask_ref], axis=0)
        mean_alt = np.nanmean(cols[mask_alt], axis=0)
        if np.isnan(mean_ref).all() or np.isnan(mean_alt).all():
            continue
        delta = mean_alt - mean_ref
        j_max = int(np.nanargmax(np.abs(delta)))
        d_max = float(delta[j_max])
        if abs(d_max) < min_delta_pi:
            continue
        # t-test on the dominant transcript's per-cell proportion
        ref_vals = cols[mask_ref, j_max]
        alt_vals = cols[mask_alt, j_max]
        ref_vals = ref_vals[~np.isnan(ref_vals)]
        alt_vals = alt_vals[~np.isnan(alt_vals)]
        if ref_vals.size < 2 or alt_vals.size < 2:
            continue
        res = ttest_ind(ref_vals, alt_vals, equal_var=False, nan_policy="omit")
        rows.append({
            "gene_id": gene,
            "dominant_tx_id": tx_ad.var_names[idx[j_max]],
            "delta_pi_max": d_max,
            "ref_pi": float(mean_ref[j_max]),
            "alt_pi": float(mean_alt[j_max]),
            "statistic": float(res.statistic),
            "p_value": float(res.pvalue),
        })

    if rows:
        df = pd.DataFrame(rows).set_index("gene_id")
        from sclr.tl._utils import bh_fdr
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy())
        df = df[["dominant_tx_id", "delta_pi_max", "ref_pi", "alt_pi",
                 "statistic", "p_value", "p_adj"]]
    else:
        df = pd.DataFrame(
            columns=["dominant_tx_id", "delta_pi_max", "ref_pi", "alt_pi",
                     "statistic", "p_value", "p_adj"]
        )

    tx_ad.uns[key_added] = {
        "params": {
            "along": along, "ref_state": ref_state, "alt_state": alt_state,
            "min_delta_pi": min_delta_pi, "layer": layer, "n_bins": n_bins,
        },
        "results": df,
    }
    return ldata if copy else None
