"""Isoform switch detection between categorical cell states.

Per gene and state pair, the transcript with the largest Δπ between the
two states is tested with Welch's t-test on its per-cell proportion;
``is_switched`` flags a change of dominant transcript. Continuous
trajectories belong to :func:`sclr.tl.traj_switch`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import ttest_ind

from sclr._resolvers import (
    dense_matrix,
    gene_modality,
    require_layer,
    resolve_gene_groups,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair
from sclr._stats._usage import nan_undetected_composition

__all__ = ["switch"]


SwitchContrasts = Literal["auto", "pairwise", "one_vs_rest"] | Sequence[tuple]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "dominant_tx_a", "dominant_tx_b", "dominant_tx_id",
    "delta_pi_max", "ref_pi", "alt_pi", "is_switched",
    "statistic", "p_value", "p_adj", "significant",
]


def switch(
    ldata: LongData,
    along: str,
    *,
    contrasts: SwitchContrasts = "auto",
    ref_state: str | None = None,
    alt_state: str | None = None,
    layer: str = "proportion",
    min_delta_pi: float = 0.2,
    fdr_threshold: float = 0.05,
    key_added: str = "switch",
    copy: bool = False,
) -> LongData | None:
    """Detect per-gene isoform switching between cell states.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality carrying a proportion
        layer from :func:`sclr.pp.normalize_proportion`.
    along
        Categorical / string column of ``ldata.mod['gene'].obs``; numeric
        columns are rejected.
    contrasts
        ``"auto"`` tests ``(ref_state, alt_state)``; ``"pairwise"`` every
        unordered pair; ``"one_vs_rest"`` ``(ref_state, other)`` for every
        other state; or an explicit list of ``(a, b)`` pairs.
    ref_state, alt_state
        Default to the first / last state (Categorical level order, else
        sorted).
    layer
        Transcript proportion layer.
    min_delta_pi
        Skip genes whose largest ``|Δπ|`` is below this.
    fdr_threshold
        ``significant`` is ``p_adj < fdr_threshold``.
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``dominant_tx_a`` / ``dominant_tx_b``, ``dominant_tx_id`` (largest
    |Δπ|), ``delta_pi_max`` (π_b − π_a there), ``ref_pi``, ``alt_pi``,
    ``is_switched``, ``statistic``, ``p_value``, ``p_adj`` (BH within
    each pair) and ``significant``. ``summary['n_genes_skipped']``
    counts skipped genes by reason.
    """
    if copy:
        ldata = ldata.copy()
    tx_ad = ldata.require("transcript")
    col = gene_modality(ldata).obs[along]
    if pd.api.types.is_numeric_dtype(col):
        msg = (
            f"along={along!r} is numeric; use sclr.tl.traj_switch for a "
            "continuous trajectory or bin the column into categories first"
        )
        raise ValueError(msg)
    states, unique_states, ref_state, alt_state = _resolve_states(
        col, ref_state=ref_state, alt_state=alt_state,
    )
    if contrasts == "auto":
        pair_list = [(ref_state, alt_state)]
    elif contrasts == "one_vs_rest":
        pair_list = resolve_group_pairs(unique_states, reference=ref_state)
    else:
        pair_list = resolve_group_pairs(unique_states, contrasts=contrasts)

    gene_to_idx = resolve_gene_groups(tx_ad)
    tx_names = tx_ad.var_names.to_numpy().astype(str)
    # The layer stores 0.0 for a gene a cell never detected; decode those
    # blocks to NaN so they do not enter any mean.
    proportions = nan_undetected_composition(
        dense_matrix(
            require_layer(tx_ad, layer, modality="transcript", producer="sclr.pp.normalize_proportion"),
        ),
        gene_to_idx,
    )
    finite = ~np.isnan(proportions)

    rows: list[dict] = []
    skipped: Counter = Counter()
    for a, b in pair_list:
        mask_a = states == a
        mask_b = states == b
        if mask_a.sum() < 2 or mask_b.sum() < 2:
            skipped["pair_with_fewer_than_2_cells"] += 1
            continue
        pair_rows, pair_skipped = _switch_pair(
            tx_names=tx_names, gene_to_idx=gene_to_idx,
            proportions=proportions, finite=finite,
            mask_ref=mask_a, mask_alt=mask_b,
            ref_state=a, alt_state=b, min_delta_pi=min_delta_pi,
        )
        rows.extend(pair_rows)
        skipped.update(pair_skipped)

    df = pd.DataFrame(rows, columns=_INDEX_COLS + _RESULT_COLS)
    df = apply_bh_per_pair(df, p_col="p_value")
    df["significant"] = df["p_adj"] < fdr_threshold
    df = df.set_index(_INDEX_COLS)[_RESULT_COLS]

    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "along": along,
            "contrasts": (contrasts if isinstance(contrasts, str)
                          else "<custom_pair_list>"),
            "ref_state": ref_state, "alt_state": alt_state,
            "layer": layer,
            "min_delta_pi": min_delta_pi,
            "fdr_threshold": fdr_threshold,
        },
        tables={"results": df},
        summary={"n_genes_skipped": dict(skipped)},
    )
    return ldata if copy else None


def _resolve_states(
    col: pd.Series,
    *,
    ref_state, alt_state,
) -> tuple[np.ndarray, list, str, str]:
    """Per-cell state strings, ordered unique states, and ref / alt."""
    valid = col.notna().to_numpy()
    states = np.full(len(col), None, dtype=object)
    states[valid] = col.loc[valid].astype(str).to_numpy()
    if isinstance(col.dtype, pd.CategoricalDtype):
        observed = set(states[valid].tolist())
        unique_states = [
            str(cat) for cat in col.cat.categories if str(cat) in observed
        ]
    else:
        unique_states = sorted(pd.unique(pd.Series(states[valid])).tolist())
    if len(unique_states) < 2:
        msg = "along has fewer than 2 distinct states"
        raise ValueError(msg)
    if ref_state is None:
        ref_state = unique_states[0]
    if alt_state is None:
        alt_state = unique_states[-1]
    return states, unique_states, str(ref_state), str(alt_state)


def _grouped_nanmean(
    matrix: np.ndarray, finite: np.ndarray, mask: np.ndarray,
) -> np.ndarray:
    """Per-column mean over the ``mask`` cells, NaN where none is finite."""
    use = finite & mask[:, None]
    counts = use.sum(axis=0)
    out = np.full(matrix.shape[1], np.nan, dtype=np.float64)
    np.divide(matrix.sum(axis=0, where=use), counts, out=out, where=counts > 0)
    return out


def _switch_pair(
    *, tx_names, gene_to_idx, proportions, finite, mask_ref, mask_alt,
    ref_state, alt_state, min_delta_pi: float,
) -> tuple[list[dict], Counter]:
    """Welch t-test on the largest-|Δπ| transcript of every gene."""
    skipped: Counter = Counter()
    mean_ref = _grouped_nanmean(proportions, finite, mask_ref)
    mean_alt = _grouped_nanmean(proportions, finite, mask_alt)
    delta_all = mean_alt - mean_ref

    genes: list[str] = []
    picked: list[int] = []
    dom_a: list[int] = []
    dom_b: list[int] = []
    for gene, idx in gene_to_idx.items():
        if idx.size < 2:
            skipped["single_transcript_gene"] += 1
            continue
        delta = delta_all[idx]
        defined = np.flatnonzero(np.isfinite(delta))
        if defined.size == 0:
            skipped["no_finite_delta_pi"] += 1
            continue
        j_local = int(defined[np.argmax(np.abs(delta[defined]))])
        if abs(float(delta[j_local])) < min_delta_pi:
            skipped["below_min_delta_pi"] += 1
            continue
        genes.append(gene)
        picked.append(int(idx[j_local]))
        dom_a.append(int(idx[int(np.nanargmax(mean_ref[idx]))]))
        dom_b.append(int(idx[int(np.nanargmax(mean_alt[idx]))]))
    if not genes:
        return [], skipped

    sel = np.asarray(picked, dtype=np.int64)
    n_ref = finite[np.ix_(mask_ref, sel)].sum(axis=0)
    n_alt = finite[np.ix_(mask_alt, sel)].sum(axis=0)
    enough = (n_ref >= 2) & (n_alt >= 2)
    skipped["fewer_than_2_cells_with_finite_pi"] += int((~enough).sum())
    if not enough.any():
        return [], skipped
    sel_ok = sel[enough]
    res = ttest_ind(
        proportions[np.ix_(mask_ref, sel_ok)],
        proportions[np.ix_(mask_alt, sel_ok)],
        axis=0, equal_var=False, nan_policy="omit",
    )
    stat = np.asarray(res.statistic, dtype=np.float64)
    pval = np.asarray(res.pvalue, dtype=np.float64)

    rows = []
    for k, i in enumerate(np.flatnonzero(enough)):
        j = sel[i]
        rows.append({
            "gene_id": genes[i],
            "group_a": ref_state,
            "group_b": alt_state,
            "dominant_tx_a": tx_names[dom_a[i]],
            "dominant_tx_b": tx_names[dom_b[i]],
            "dominant_tx_id": tx_names[j],
            "delta_pi_max": float(delta_all[j]),
            "ref_pi": float(mean_ref[j]),
            "alt_pi": float(mean_alt[j]),
            "is_switched": bool(dom_a[i] != dom_b[i]),
            "statistic": float(stat[k]),
            "p_value": float(pval[k]),
        })
    return rows, skipped
