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
    gene_modality,
    resolve_counts_matrix,
    resolve_gene_groups,
    write_uns_payload,
)
from sclr._stats._models import bb_lrt_pooled_vs_split
from sclr._stats._testing import apply_bh_per_pair
from sclr._stats._usage import gene_incidence
from sclr.pp._mudata_utils import safe_copy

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
_RESULT_DTYPES: dict[str, str] = {
    "is_switched": "bool",
    "switch_point_pseudotime": "float64",
    "incumbent_isoform_id": "object",
    "challenger_isoform_id": "object",
    "delta_pi": "float64",
    "statistic": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "significant": "bool",
    "n_cells_early": "int64",
    "n_cells_late": "int64",
    "n_cells_lineage": "int64",
    "incumbent_pi_at_early": "float64",
    "challenger_pi_at_late": "float64",
}


def _empty_traj_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in _RESULT_COLS}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[_RESULT_COLS]


def traj_switch(  # noqa: PLR0913
    ldata: LongData,
    pseudotime_key: str,
    *,
    lineage_key: str | None = None,
    layer: str | None = None,
    allow_fractional_counts: bool = False,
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
    allow_fractional_counts
        Accept fractional EM counts (oarfish, lr_kallisto); non-integer
        layers are rejected by default.
    min_cells_per_gene_per_lineage
        Cells with at least one read at the gene needed per lineage
        (≥ 34, so each split half keeps five cells).
    n_pseudotime_bins
        Quantile bins used to localise the switch point (≥ 3).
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
    (BH per lineage), ``significant`` (``p_adj < 0.05`` and ``delta_pi > 0``),
    ``n_cells_early``, ``n_cells_late``, ``n_cells_lineage``,
    ``incumbent_pi_at_early`` and ``challenger_pi_at_late``. Non-switched
    rows carry NaN statistics; a switched row whose beta-binomial cannot
    be fit keeps ``is_switched`` with NaN ``p_value``.
    """
    if min_cells_per_gene_per_lineage < _MIN_CELLS_FLOOR:
        msg = (
            f"min_cells_per_gene_per_lineage={min_cells_per_gene_per_lineage} "
            f"is below the split-half floor {_MIN_CELLS_FLOOR} "
            f"(each split half of each 30 % tail needs {_MIN_CELLS_PER_SPLIT_HALF} cells)"
        )
        raise ValueError(msg)
    if n_pseudotime_bins < 3:
        msg = f"n_pseudotime_bins={n_pseudotime_bins}; need at least 3"
        raise ValueError(msg)
    if smoothing not in ("savgol", "none"):
        msg = f"smoothing={smoothing!r}; expected 'savgol' or 'none'"
        raise ValueError(msg)

    gene_ad = gene_modality(ldata)
    tx_ad = ldata.require("transcript")
    gene_obs = gene_ad.obs
    if pseudotime_key not in gene_obs.columns:
        raise KeyError(pseudotime_key)
    if lineage_key is not None and lineage_key not in gene_obs.columns:
        raise KeyError(lineage_key)

    if not tx_ad.obs_names.equals(gene_obs.index):
        missing = ~tx_ad.obs_names.isin(gene_obs.index)
        if missing.any():
            msg = (
                f"{int(missing.sum())} cell(s) in mod['transcript'] are absent from "
                "mod['gene'].obs."
            )
            raise ValueError(msg)
        pt_col = gene_obs[pseudotime_key].reindex(tx_ad.obs_names)
        lin_col = gene_obs[lineage_key].reindex(tx_ad.obs_names) if lineage_key is not None else None
    else:
        pt_col = gene_obs[pseudotime_key]
        lin_col = gene_obs[lineage_key] if lineage_key is not None else None

    if not pd.api.types.is_numeric_dtype(pt_col) or pd.api.types.is_bool_dtype(pt_col):
        msg = f"pseudotime_key={pseudotime_key!r} must be numeric"
        raise ValueError(msg)

    pt = pt_col.to_numpy(dtype=np.float64)
    pt_finite = np.isfinite(pt)
    gene_to_idx = resolve_gene_groups(tx_ad)

    if lin_col is None:
        lineage_masks = {"all": pt_finite}
    else:
        order_lin = (
            [str(c) for c in lin_col.dtype.categories]
            if isinstance(lin_col.dtype, pd.CategoricalDtype)
            else [str(v) for v in pd.unique(lin_col.dropna().astype(str))]
        )
        lin_valid = lin_col.notna().to_numpy()
        lin_str = lin_col.astype(str).to_numpy()
        lineage_masks = {
            L: pt_finite & lin_valid & (lin_str == L) for L in order_lin
        }

    X = resolve_counts_matrix(
        tx_ad, layer, require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts, sparse=True,
    )
    tx_names = tx_ad.var_names.to_numpy().astype(str)
    testable_genes = [(g, idx) for g, idx in gene_to_idx.items() if idx.size >= 2]
    testable_dict = dict(testable_genes)
    _, inc = gene_incidence(testable_dict, X.shape[1]) if testable_genes else (None, None)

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
        if not testable_genes:
            continue
        raw_indices = np.flatnonzero(mask)
        sorted_cells = raw_indices[np.argsort(pt[raw_indices], kind="stable")]
        pt_sorted = pt[sorted_cells]
        if pt_sorted[0] == pt_sorted[-1]:
            continue
        X_lin = X[sorted_cells]
        gene_totals = (X_lin @ inc).tocsc()
        pass_counts = np.asarray((gene_totals >= 1.0).sum(axis=0)).ravel()
        eligible_pos = np.flatnonzero(pass_counts >= min_cells_per_gene_per_lineage)
        if eligible_pos.size == 0:
            continue
        X_lin_csc = X_lin.tocsc()
        for g_pos in eligible_pos:
            gene_id, tx_idx = testable_genes[int(g_pos)]
            sub = X_lin_csc[:, tx_idx]
            row_tot = np.bincount(sub.indices, weights=sub.data, minlength=sorted_cells.size)
            valid = np.flatnonzero(row_tot >= 1.0)
            if valid.size < min_cells_per_gene_per_lineage:
                continue
            counts_v = sub[valid].toarray().astype(np.float64, copy=False)
            pt_v = pt_sorted[valid]
            row = _test_one_gene(
                gene_id=gene_id, lineage=lineage,
                tx_ids=tx_names[tx_idx], pt_v=pt_v, counts_v=counts_v,
                n_bins=n_pseudotime_bins, smoothing=smoothing,
                random_state=random_state,
            )
            if row is not None:
                rows.append(row)

    if rows:
        df = apply_bh_per_pair(
            pd.DataFrame(rows), p_col="p_value", pair_cols=("lineage",),
        )
        df["significant"] = (df["p_adj"] < 0.05) & (df["delta_pi"] > 0.0)
        df = df.set_index(_INDEX_COLS)[_RESULT_COLS]
    else:
        df = _empty_traj_frame()

    if copy:
        ldata = safe_copy(ldata)
    write_uns_payload(
        gene_modality(ldata),
        key_added,
        params={
            "pseudotime_key": pseudotime_key,
            "lineage_key": lineage_key,
            "layer": layer,
            "allow_fractional_counts": allow_fractional_counts,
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
        f"{gene_id}\x00{lineage}".encode(), digest_size=8,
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
    tx_ids: np.ndarray,
    pt_v: np.ndarray,
    counts_v: np.ndarray,
    n_bins: int,
    smoothing: str,
    random_state: int,
) -> dict | None:
    """Split-half BB-LRT + switch-point localisation for one (gene, lineage)."""
    n_valid = counts_v.shape[0]
    if pt_v[0] == pt_v[-1]:
        return None

    n_early = max(1, round(n_valid * _QUANTILE))
    n_late = max(1, round(n_valid * _QUANTILE))
    n_early = min(n_early, n_valid - n_late)
    if pt_v[n_early - 1] >= pt_v[n_valid - n_late]:
        return None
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
        "incumbent_isoform_id": str(tx_ids[incumbent]),
        "challenger_isoform_id": str(tx_ids[challenger]),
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
    if len(edges) < 4:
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
