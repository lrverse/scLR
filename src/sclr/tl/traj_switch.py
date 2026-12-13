"""Per-gene isoform dominance flip along a continuous trajectory.

Per gene and lineage, the bottom and top 30 % of cells by pseudotime
are split in half at random: one half picks the dominant transcript
early (incumbent) and late (challenger), the other half tests the pair
with a beta-binomial pooled-vs-split LRT (χ², 2 df). The switch point
is where the smoothed per-bin challenger fraction first crosses 0.5.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.signal import savgol_filter
from scipy.stats import chi2

from sclr._resolvers import (
    dense_matrix,
    gene_modality,
    require_layer,
    resolve_gene_groups,
    write_uns_payload,
)
from sclr._stats._models import bb_lrt_pooled_vs_split
from sclr._stats._testing import bh_fdr

__all__ = ["traj_switch"]


SmoothingMethod = Literal["savgol", "none"]

_QUANTILE = 0.3
_MIN_CELLS_PER_SPLIT_HALF = 5
# Each split half of each side needs _MIN_CELLS_PER_SPLIT_HALF cells.
_MIN_CELLS_FLOOR = int(np.ceil(2 * _MIN_CELLS_PER_SPLIT_HALF / _QUANTILE))
_SAVGOL_WINDOW = 7
_SAVGOL_POLYORDER = 2

_INDEX_COLS = ["gene_id", "lineage"]
_RESULT_COLS = [
    "is_switched", "switch_point_pseudotime",
    "incumbent_isoform_id", "challenger_isoform_id",
    "delta_pi", "statistic", "p_value", "p_adj", "significant",
    "n_cells_early", "n_cells_late", "n_cells_lineage",
    "incumbent_pi_at_early", "challenger_pi_at_late",
]


def traj_switch(
    ldata: LongData,
    pseudotime_key: str,
    *,
    lineage_key: str | None = None,
    layer: str | None = None,
    min_cells_per_gene_per_lineage: int = 40,
    n_pseudotime_bins: int = 20,
    smoothing: SmoothingMethod = "savgol",
    random_state: int = 0,
    key_added: str = "traj_switch",
    copy: bool = False,
) -> LongData | None:
    """Per-(gene, lineage) dominance-flip test along pseudotime.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality and the trajectory
        columns on ``ldata.mod['gene'].obs``.
    pseudotime_key
        Numeric pseudotime column.
    lineage_key
        Categorical / string column with a hard lineage assignment;
        ``None`` treats all cells as one lineage ``"all"``.
    layer
        Transcript layer holding counts; ``None`` reads ``.X``.
    min_cells_per_gene_per_lineage
        Cells with at least one read at the gene needed per lineage
        (≥ 34, so each split half keeps five cells).
    n_pseudotime_bins
        Quantile bins used to localise the switch point.
    smoothing
        ``"savgol"`` (window 7, order 2) or ``"none"`` on the per-bin
        challenger fraction before the 0.5 crossing is read off.
    random_state
        Seed of the split-half partition; each (gene, lineage) derives
        its own stream from it.
    key_added
        Key under ``ldata.mod['gene'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['gene'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, lineage)`` with
    ``is_switched``, ``switch_point_pseudotime``, ``incumbent_isoform_id``,
    ``challenger_isoform_id``, ``delta_pi`` (late − early challenger
    fraction on the test half), ``statistic``, ``p_value``, ``p_adj``
    (BH per lineage), ``significant`` (``p_adj < 0.05``), ``n_cells_early``,
    ``n_cells_late``, ``n_cells_lineage``, ``incumbent_pi_at_early`` and
    ``challenger_pi_at_late``. Non-switched rows carry NaN statistics; a
    switched row whose beta-binomial cannot be fit keeps ``is_switched``
    with NaN ``p_value``.
    """
    if copy:
        ldata = ldata.copy()
    if min_cells_per_gene_per_lineage < _MIN_CELLS_FLOOR:
        msg = (
            f"min_cells_per_gene_per_lineage={min_cells_per_gene_per_lineage} "
            f"is below the split-half floor of {_MIN_CELLS_FLOOR} "
            f"(ceil(10 / {_QUANTILE}))"
        )
        raise ValueError(msg)
    if smoothing not in ("savgol", "none"):
        msg = f"smoothing={smoothing!r}; expected 'savgol' or 'none'"
        raise ValueError(msg)
    if n_pseudotime_bins < 3:
        msg = f"n_pseudotime_bins={n_pseudotime_bins}; a switch point needs at least 3 bins."
        raise ValueError(msg)

    tx_ad = ldata.require("transcript")
    gene_obs = gene_modality(ldata).obs
    pt_col = gene_obs[pseudotime_key]
    if not pd.api.types.is_numeric_dtype(pt_col):
        msg = f"pseudotime_key={pseudotime_key!r} must be numeric"
        raise ValueError(msg)
    pt = pt_col.to_numpy(dtype=np.float64)
    pt_finite = np.isfinite(pt)

    X = require_layer(tx_ad, layer, modality="transcript")
    counts_dense = dense_matrix(X)
    tx_names = tx_ad.var_names.to_numpy().astype(str)
    testable_genes = [
        (gene_id, idx) for gene_id, idx in resolve_gene_groups(tx_ad).items()
        if idx.size >= 2
    ]

    if lineage_key is None:
        lineage_masks = {"all": pt_finite}
    else:
        lin = gene_obs[lineage_key]
        order = (
            [str(c) for c in lin.dtype.categories]
            if isinstance(lin.dtype, pd.CategoricalDtype)
            else [str(v) for v in pd.unique(lin.dropna().astype(str))]
        )
        lin_str = lin.astype(str).to_numpy()
        lineage_masks = {
            L: pt_finite & lin.notna().to_numpy() & (lin_str == L) for L in order
        }

    rows: list[dict] = []
    for lineage, mask in lineage_masks.items():
        n_cells = int(mask.sum())
        if n_cells < min_cells_per_gene_per_lineage:
            warnings.warn(
                f"lineage {lineage!r} has {n_cells} cells with finite pseudotime, "
                f"below min_cells_per_gene_per_lineage="
                f"{min_cells_per_gene_per_lineage}; skipped.",
                UserWarning,
                stacklevel=2,
            )
            continue
        cell_indices = np.flatnonzero(mask)
        cell_indices = cell_indices[np.argsort(pt[cell_indices], kind="stable")]
        pt_sorted = pt[cell_indices]
        counts_sorted = counts_dense[cell_indices]
        for gene_id, tx_idx in testable_genes:
            row = _test_one_gene(
                gene_id=gene_id, lineage=lineage, tx_idx=tx_idx,
                tx_names=tx_names, pt_sorted=pt_sorted,
                counts_sorted=counts_sorted,
                min_cells=min_cells_per_gene_per_lineage,
                n_bins=n_pseudotime_bins, smoothing=smoothing,
                random_state=random_state,
            )
            if row is not None:
                rows.append(row)

    df = pd.DataFrame(rows, columns=_INDEX_COLS + _RESULT_COLS)
    df["p_adj"] = np.nan
    for _lineage, sub in df.groupby("lineage", sort=False):
        idx = sub.index[sub["p_value"].notna().to_numpy()]
        df.loc[idx, "p_adj"] = bh_fdr(df.loc[idx, "p_value"].to_numpy())
    df["significant"] = df["p_adj"] < 0.05
    df = df.set_index(_INDEX_COLS)[_RESULT_COLS]

    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "pseudotime_key": pseudotime_key,
            "lineage_key": lineage_key,
            "layer": layer,
            "min_cells_per_gene_per_lineage": int(min_cells_per_gene_per_lineage),
            "n_pseudotime_bins": int(n_pseudotime_bins),
            "smoothing": smoothing,
            "random_state": int(random_state),
        },
        tables={"results": df},
        summary={
            "n_cells_per_lineage": {L: int(m.sum()) for L, m in lineage_masks.items()},
        },
    )
    return ldata if copy else None



def _split_half_rng(*, gene_id: str, lineage: str, random_state: int):
    """Per-(gene, lineage) generator: ``random_state`` XOR a BLAKE2b digest."""
    digest = hashlib.blake2b(
        f"{gene_id}\x00{lineage}".encode(), digest_size=8
    ).digest()
    seed = (int(random_state) ^ int.from_bytes(digest, "little")) & 0xFFFF_FFFF
    return np.random.default_rng(seed)


def _pooled_fraction(counts_block: np.ndarray, tx_local: int) -> float:
    """Share of ``tx_local`` in ``counts_block``; NaN when it has no reads."""
    total = float(counts_block.sum())
    if total <= 0.0:
        return float("nan")
    return float(counts_block[:, tx_local].sum() / total)


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return float("nan")
    return float(numerator) / float(denominator)


def _test_one_gene(
    *,
    gene_id: str,
    lineage: str,
    tx_idx: np.ndarray,
    tx_names: np.ndarray,
    pt_sorted: np.ndarray,
    counts_sorted: np.ndarray,
    min_cells: int,
    n_bins: int,
    smoothing: str,
    random_state: int,
) -> dict | None:
    """Split-half BB-LRT + switch-point localisation for one (gene, lineage).

    ``None`` when fewer than ``min_cells`` cells carry a read at the gene.
    """
    counts_gene = counts_sorted[:, tx_idx]
    valid = counts_gene.sum(axis=1) >= 1
    n_valid = int(valid.sum())
    if n_valid < min_cells:
        return None
    counts_v = counts_gene[valid]
    pt_v = pt_sorted[valid]

    n_early = max(1, round(n_valid * _QUANTILE))
    n_late = max(1, round(n_valid * _QUANTILE))
    n_early = min(n_early, n_valid - n_late)
    early_counts = counts_v[:n_early]
    late_counts = counts_v[n_valid - n_late:]

    # One random half of each side picks the (incumbent, challenger)
    # pair; the other half tests it, so selection does not bias the test.
    rng = _split_half_rng(gene_id=gene_id, lineage=lineage, random_state=random_state)
    early_idx = rng.permutation(n_early)
    late_idx = rng.permutation(n_late)
    half_early = n_early // 2
    half_late = n_late // 2
    incumbent = int(np.argmax(early_counts[early_idx[:half_early]].sum(axis=0)))
    challenger = int(np.argmax(late_counts[late_idx[:half_late]].sum(axis=0)))

    row = {
        "gene_id": gene_id,
        "lineage": lineage,
        "incumbent_isoform_id": tx_names[tx_idx[incumbent]],
        "challenger_isoform_id": tx_names[tx_idx[challenger]],
        "n_cells_early": int(n_early),
        "n_cells_late": int(n_late),
        "n_cells_lineage": int(n_valid),
        "is_switched": incumbent != challenger,
        "switch_point_pseudotime": np.nan,
        "delta_pi": np.nan,
        "statistic": np.nan,
        "p_value": np.nan,
        "incumbent_pi_at_early": _pooled_fraction(early_counts, incumbent),
        "challenger_pi_at_late": _pooled_fraction(late_counts, challenger),
    }
    if not row["is_switched"]:
        return row

    test_early = early_counts[early_idx[half_early:]]
    test_late = late_counts[late_idx[half_late:]]
    k_early = test_early[:, challenger]
    n_early_arr = test_early[:, incumbent] + k_early
    k_late = test_late[:, challenger]
    n_late_arr = test_late[:, incumbent] + k_late

    row["delta_pi"] = _safe_ratio(k_late.sum(), n_late_arr.sum()) - _safe_ratio(
        k_early.sum(), n_early_arr.sum()
    )
    row["switch_point_pseudotime"] = _locate_switch_point(
        pt_sorted=pt_v,
        incumbent_counts=counts_v[:, incumbent],
        challenger_counts=counts_v[:, challenger],
        n_bins=n_bins,
        smoothing=smoothing,
    )
    stat = bb_lrt_pooled_vs_split(k_early, n_early_arr, k_late, n_late_arr)
    if stat is not None:
        row["statistic"] = float(stat)
        row["p_value"] = float(chi2.sf(stat, df=2))
    return row


def _locate_switch_point(
    *,
    pt_sorted: np.ndarray,
    incumbent_counts: np.ndarray,
    challenger_counts: np.ndarray,
    n_bins: int,
    smoothing: str,
) -> float:
    """Pseudotime at which the per-bin challenger fraction crosses 0.5 upward.

    NaN with fewer than ``3 * n_bins`` cells, fewer than three usable
    bins, or no upward crossing. Linear interpolation between adjacent
    bins refines the estimate below bin width; the Savitzky-Golay
    window shrinks to the number of bins when there are fewer than 7.
    """
    n_valid = len(pt_sorted)
    if n_valid < 3 * n_bins:
        return float("nan")
    edges = np.unique(np.quantile(pt_sorted, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return float("nan")
    bin_idx = np.searchsorted(edges[1:-1], pt_sorted, side="right")
    n_actual = len(edges) - 1
    inc = np.bincount(bin_idx, weights=incumbent_counts, minlength=n_actual)
    chal = np.bincount(bin_idx, weights=challenger_counts, minlength=n_actual)
    n_in_bin = np.bincount(bin_idx, minlength=n_actual)
    total = inc + chal
    usable = total > 0
    if int(usable.sum()) < 3:
        return float("nan")
    pi_raw = chal[usable] / total[usable]
    pt_bin = np.bincount(bin_idx, weights=pt_sorted, minlength=n_actual)[usable] / n_in_bin[usable]

    pi_smoothed = pi_raw
    if smoothing == "savgol":
        window = min(_SAVGOL_WINDOW, len(pi_raw))
        if window % 2 == 0:
            window -= 1
        if window > _SAVGOL_POLYORDER and window >= 3:
            pi_smoothed = savgol_filter(pi_raw, window_length=window, polyorder=_SAVGOL_POLYORDER)

    diff = pi_smoothed - 0.5
    upward = (diff[:-1] < 0.0) & (diff[1:] >= 0.0)
    if not upward.any():
        return float("nan")
    i = int(np.argmax(upward))
    t0, t1 = pt_bin[i], pt_bin[i + 1]
    v0, v1 = float(pi_smoothed[i]), float(pi_smoothed[i + 1])
    if v1 == v0:
        return 0.5 * (t0 + t1)
    return float(t0 + (0.5 - v0) / (v1 - v0) * (t1 - t0))
