"""Event-level differential splicing.

Three methods that operate on ``mod['event']`` (created by
:func:`pp.compute_psi`):

- ``"t_test"``     — Welch's t-test on ψ values per event;
- ``"wilcoxon"``  — Mann-Whitney U on ψ values;
- ``"beta_binomial"`` — likelihood-ratio test on per-event inclusion
  vs exclusion counts (uses ``layers['inclusion']`` / ``['exclusion']``).

NaN ψ values (cells where coverage < ``min_coverage``) are dropped from
the per-event sample before testing. Cells where the (cell, event)
total coverage falls below ``min_coverage`` are also dropped from the
beta-binomial path.

When the input junction modality is tagged ``derivation_method='tx_derived'``
(via :func:`pp.derive_junctions_from_transcripts`), this function raises
by default (downstream-aware refuse-by-default protocol). Pass
``assume_tx_derived_ok=True`` to override; the result table is then
flagged with ``tx_derived_warning=True`` and a column note.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import chi2, mannwhitneyu, ttest_ind

from sclr._constants import EVENT, JUNCTION
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.tl._utils import apply_bh_per_pair, resolve_group_pairs

DSPLICEMethod = Literal["t_test", "wilcoxon", "beta_binomial"]


def dsplice(
    ldata: LongData,
    groupby: str,
    *,
    method: DSPLICEMethod = "t_test",
    reference: Optional[str] = None,
    min_coverage: int = 10,
    min_cells_per_group: int = 5,
    event_types: Optional[list[str]] = None,
    assume_tx_derived_ok: bool = False,
    key_added: str = "dsplice",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-event differential splicing test.

    Parameters
    ----------
    groupby
        Column in ``ldata.gene.obs``.
    method
        One of ``"t_test"``, ``"wilcoxon"``, ``"beta_binomial"``.
    reference
        See :func:`tl.dtu`.
    min_coverage
        Per-cell-event inclusion+exclusion total below which the cell is
        dropped from that event's test sample (matches the ψ NaN
        threshold from :func:`pp.compute_psi`).
    min_cells_per_group
        Skip events where either group has fewer than this many covered
        cells.
    event_types
        Optional subset; default: all events present.
    assume_tx_derived_ok
        Required to bypass the refuse-by-default behavior on tx_derived
        junction inputs.
    key_added
        ``ldata.event.uns[key_added]``.

    Raises
    ------
    ModalityMissingError
        Event modality not present.
    ValidationError
        Method unknown; or input is tx_derived and the override flag
        is not set; or no event passes coverage filters.
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(EVENT, _caller="tl.dsplice")
    ev = ldata.event

    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.dsplice: groupby={groupby!r} not in gene.obs.columns."
        )

    # tx_derived refuse-by-default
    if ldata.has_junctions:
        jc_var = ldata.jc.var
        if "derivation_method" in jc_var.columns:
            methods = set(jc_var["derivation_method"].astype(str).unique())
            if "tx_derived" in methods and not assume_tx_derived_ok:
                raise ValidationError(
                    "tl.dsplice: junction modality is tx_derived (see "
                    "pp.derive_junctions_from_transcripts). PSI p-values are "
                    "not calibrated when reads aren't real junction-spanning "
                    "evidence. Pass `assume_tx_derived_ok=True` to override; "
                    "the result table will be flagged."
                )

    psi = np.asarray(ev.X)  # cells × events, NaN under coverage
    if event_types is not None and "event_type" in ev.var.columns:
        keep = ev.var["event_type"].isin(event_types).to_numpy()
        psi = psi[:, keep]
        ev_var = ev.var.iloc[keep]
        incl = ev.layers["inclusion"]
        excl = ev.layers["exclusion"]
        if sp.issparse(incl):
            incl = incl.toarray()
            excl = excl.toarray()
        incl = incl[:, keep]
        excl = excl[:, keep]
    else:
        ev_var = ev.var
        incl = ev.layers["inclusion"]
        excl = ev.layers["exclusion"]
        if sp.issparse(incl):
            incl = incl.toarray()
            excl = excl.toarray()

    groups = ldata.gene.obs[groupby].astype(str).to_numpy()
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValidationError("tl.dsplice: need ≥2 groups.")
    pairs = resolve_group_pairs(group_labels, reference)

    dispatch = {
        "t_test": _dsplice_t,
        "wilcoxon": _dsplice_wilcoxon,
        "beta_binomial": _dsplice_bb,
    }
    if method not in dispatch:
        raise ValidationError(
            f"tl.dsplice: method={method!r}; expected one of {list(dispatch)}."
        )
    fn = dispatch[method]

    rows: list[dict] = []
    event_ids = list(ev_var.index)
    for e_idx, event_id in enumerate(event_ids):
        psi_col = psi[:, e_idx]
        incl_col = incl[:, e_idx]
        excl_col = excl[:, e_idx]
        total_col = incl_col + excl_col
        covered = total_col >= min_coverage
        if covered.sum() < 2 * min_cells_per_group:
            continue
        for g_a, g_b in pairs:
            mask_a = (groups == g_a) & covered
            mask_b = (groups == g_b) & covered
            if mask_a.sum() < min_cells_per_group or mask_b.sum() < min_cells_per_group:
                continue
            row = fn(psi_col, incl_col, excl_col, mask_a, mask_b)
            if row is None:
                continue
            row["event_id"] = event_id
            row["group_a"] = g_a
            row["group_b"] = g_b
            rows.append(row)

    if rows:
        df = pd.DataFrame(rows).set_index(["event_id", "group_a", "group_b"])
        df = (
            df.reset_index()
            .pipe(apply_bh_per_pair, p_col="p_value")
            .set_index(["event_id", "group_a", "group_b"])
        )
        # column order
        cols = ["statistic", "p_value", "p_adj", "effect_size", "n_a", "n_b"]
        df = df[[c for c in cols if c in df.columns]]
    else:
        df = pd.DataFrame(
            columns=["statistic", "p_value", "p_adj", "effect_size", "n_a", "n_b"]
        )

    if df.index.name is None and not isinstance(df.index, pd.MultiIndex):
        df.index = pd.Index(df.index, name="event_id")
    from sclr._resolvers import write_uns_payload
    write_uns_payload(
        ev,
        key_added,
        params={
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "min_coverage": min_coverage,
            "min_cells_per_group": min_cells_per_group,
            "event_types": event_types,
            "tx_derived_warning": (
                ldata.has_junctions
                and "derivation_method" in ldata.jc.var.columns
                and "tx_derived" in set(
                    ldata.jc.var["derivation_method"].astype(str).unique()
                )
            ),
        },
        tables={"results": df},
        source_modality="event",
        feature_axis="event",
    )
    return ldata if copy else None


def _dsplice_t(psi, incl, excl, mask_a, mask_b):
    a = psi[mask_a]
    b = psi[mask_b]
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if a.size < 2 or b.size < 2:
        return None
    res = ttest_ind(a, b, equal_var=False, nan_policy="omit")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "effect_size": float(b.mean() - a.mean()),
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def _dsplice_wilcoxon(psi, incl, excl, mask_a, mask_b):
    a = psi[mask_a]
    b = psi[mask_b]
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if a.size < 2 or b.size < 2:
        return None
    try:
        res = mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        return None
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "effect_size": float(np.median(b) - np.median(a)),
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def _dsplice_bb(psi, incl, excl, mask_a, mask_b):
    """Beta-binomial GLRT on inclusion vs total — Longcell-faithful.

    Per Longcell (Fu et al. 2025, ``yuntianf/Longcell``,
    ``R/GLRT_functions.R::GLRT``):

      - Per-cell observation: ``(k_i, n_i) = (inclusion, inclusion + exclusion)``.
      - Fit BB(α, β) by maximum likelihood **per group** (H₁) and on
        the pooled data (H₀).
      - Test statistic: ``2 · (nll_pooled − nll_a − nll_b)``.
      - χ² with df = **2** (4 free params under H₁ minus 2 under H₀).

    Earlier scLR releases used df = 1, which is anti-conservative
    (inflated false positives). df = 2 is the canonical Longcell choice.
    """
    k_a, n_a = incl[mask_a], (incl + excl)[mask_a]
    k_b, n_b = incl[mask_b], (incl + excl)[mask_b]
    keep_a = n_a > 0
    keep_b = n_b > 0
    if keep_a.sum() < 2 or keep_b.sum() < 2:
        return None
    k_a, n_a = k_a[keep_a], n_a[keep_a]
    k_b, n_b = k_b[keep_b], n_b[keep_b]
    nll_pooled = _bb_fit(
        np.concatenate([k_a, k_b]), np.concatenate([n_a, n_b]),
    )
    nll_split = _bb_fit(k_a, n_a) + _bb_fit(k_b, n_b)
    stat = max(2.0 * (nll_pooled - nll_split), 0.0)
    if not np.isfinite(stat):
        return None
    pval = float(chi2.sf(stat, df=2))
    psi_a = (k_a / n_a).mean() if n_a.sum() > 0 else np.nan
    psi_b = (k_b / n_b).mean() if n_b.sum() > 0 else np.nan
    return {
        "statistic": float(stat),
        "p_value": pval,
        "effect_size": float(psi_b - psi_a),
        "n_a": int(k_a.size),
        "n_b": int(k_b.size),
    }


def _bb_nll(params, k, n):
    """Beta-binomial negative log-likelihood, (μ, ρ) parameterization.

    ``μ ∈ (0, 1)`` mean parameter, ``ρ ∈ (0, 1)`` over-dispersion
    (ρ → 0 = binomial, ρ → 1 = single draw); ``α = μ(1−ρ)/ρ``,
    ``β = (1−μ)(1−ρ)/ρ``. Computed as a sigmoid-transform of two
    unconstrained reals so the optimiser does not have to handle box
    constraints explicitly.
    """
    mu = 1.0 / (1.0 + np.exp(-params[0]))
    rho = 1.0 / (1.0 + np.exp(-params[1]))
    if rho <= 0 or rho >= 1:
        return np.inf
    a = mu * (1 - rho) / rho
    b = (1 - mu) * (1 - rho) / rho
    if a <= 0 or b <= 0:
        return np.inf
    return -(
        gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
        + gammaln(k + a) + gammaln(n - k + b) - gammaln(n + a + b)
        + gammaln(a + b) - gammaln(a) - gammaln(b)
    ).sum()


def _bb_fit(k, n):
    """Multi-start Nelder-Mead MLE for the BB (μ, ρ) parameters.

    Mirrors Longcell's ``mle_bb`` fallback: if the moment-based start
    fails to converge, retry from a battery of fixed (α, β) starts
    converted to (μ, ρ) space. Returns the best negative log-likelihood
    across attempts.
    """
    if (n == 0).all():
        return 0.0
    # Primary start: moment estimator from observed ψ.
    p0 = (k.sum() + 0.5) / (n.sum() + 1.0)
    primary = [np.log(p0 / (1 - p0)), np.log(0.1 / 0.9)]
    # Fallback starts: (α, β) ∈ {(0.5,0.5), (2,2), (1,3), (3,1)} converted
    # to (μ, ρ): μ = α/(α+β), ρ = 1/(α+β+1).
    starts = [primary]
    for a, b in ((0.5, 0.5), (2.0, 2.0), (1.0, 3.0), (3.0, 1.0)):
        mu = a / (a + b)
        rho = 1.0 / (a + b + 1.0)
        starts.append([
            np.log(mu / (1.0 - mu)),
            np.log(rho / (1.0 - rho)),
        ])

    best = float("inf")
    for x0 in starts:
        res = minimize(
            _bb_nll, x0, args=(k, n),
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 400},
        )
        if res.success and np.isfinite(res.fun) and res.fun < best:
            best = float(res.fun)
    return best
