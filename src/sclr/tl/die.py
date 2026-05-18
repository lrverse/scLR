"""Differential Isoform Expression (DIE) — Joglekar / Tilgner brand.

The canonical isoform-usage test in long-read SC literature
([05] scISOr-Seq, [06] scisorseqr `DiffSplicingAnalysis`, [07] Joglekar
2024 brain atlas, [08] Spl-ISO-Seq). For every gene with sufficient
read support in BOTH groups, take the **top-K isoforms by pooled
read count**, build the 2×K contingency table, and test with
Fisher's exact (default) or χ² (when K is large enough that Fisher
becomes intractable).

Why top-K isoforms?
-------------------
Fisher on a 2×K table is O(K³)-ish to compute exactly; long-read
catalogs routinely have 50–500 isoforms per gene, most of them
ultra-low expression. Joglekar et al. cap at K=10 — this captures
the dominant compositional shifts AND keeps Fisher tractable. The
"other" isoforms are pooled into a residual column so the test
still respects total counts.

Why both groups have to clear `min_reads`?
-------------------------------------------
If a gene has 200 reads in group A and 0 in group B, the test
trivially returns significant — but it's a *detection* difference,
not an *isoform-usage* difference. That's `tl.markers` territory.
DIE is specifically asking "given that this gene is expressed in
both groups, do the isoform proportions differ".

Hierarchical mode (`hierarchical=True`, scisorseqr `is.hier`)
-------------------------------------------------------------
When the experimental design has two factors (e.g. region × celltype),
the user can pass `stratify_by=` to stratify pairwise comparisons
within each level of the stratifier. Results are returned long-form
with a `stratum` column. The Joglekar atlas paper [07] uses this to
test "isoform usage shift across regions, holding celltype fixed".
"""

from __future__ import annotations

from itertools import combinations
from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import chi2_contingency, fisher_exact

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.tl._utils import (
    apply_bh_per_pair,
    bh_fdr,
    gene_tx_groups,
    resolve_group_pairs,
)


DIEMethod = Literal["fisher", "chi2", "auto"]


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def die(
    ldata: LongData,
    groupby: str,
    *,
    top_k_isoforms: int = 10,
    min_reads: int = 25,
    method: DIEMethod = "auto",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    hierarchical: bool = False,
    stratify_by: Optional[str] = None,
    fisher_max_total: int = 50_000,
    key_added: str = "die",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential isoform expression (DIE) between groups.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. ``mod["transcript"].var["gene_id"]``
        must be populated.
    groupby
        Column in ``ldata.gene.obs`` providing cell group labels. ≥2
        distinct groups required.
    top_k_isoforms
        Restrict the contingency table to the top-K isoforms by
        POOLED read count (across both groups). The residual reads
        from less-expressed isoforms become a (K+1)-th "other"
        column so totals are preserved. Default 10 matches scisorseqr.
        Pass ``top_k_isoforms=None`` to use ALL isoforms — only do
        this if you're confident every gene has < ~20 isoforms.
    min_reads
        Per-comparison threshold: each side of the pair must have
        at least this many reads at the gene. Default 25 matches
        scisorseqr's ``minNumReads``. Genes failing this on EITHER
        side are skipped for that comparison.
    method
        ``"fisher"`` — Fisher's exact on the 2×(K+1) table (default
        for the canonical Joglekar brand; ``scipy.stats.fisher_exact``
        only supports 2×2 in some SciPy versions; we use the general
        2×K path via :func:`scipy.stats.fisher_exact` when SciPy
        supports it, else fall back to χ²).
        ``"chi2"`` — Pearson χ² on the 2×(K+1) table. Faster, scales
        to large tables, but only valid when expected counts ≥ 5.
        ``"auto"`` (default) — Fisher when ``K ≤ 5`` AND ``total <
        fisher_max_total``, otherwise χ².
    reference
        If given, one-vs-rest with ``reference`` as ``group_a`` of
        each comparison. ``None`` → all unordered pairs.
    layer
        Layer on transcript modality to read counts from. ``None``
        (default) reads ``.X``. Fractional counts (e.g. EM-derived)
        are accepted; χ² handles them via expected-frequency math.
    hierarchical
        If True, stratify every pairwise comparison by ``stratify_by``.
        Result rows gain a ``stratum`` column. Requires ``stratify_by``.
    stratify_by
        Column in ``ldata.gene.obs`` whose distinct values define
        strata; required when ``hierarchical=True``.
    fisher_max_total
        Skip Fisher's exact when total cell count exceeds this
        (Fisher becomes very slow on huge tables). Falls back to χ².
    key_added
        Key under which results land: ``ldata.tx.uns[key_added]``.
    copy
        Standard semantics.

    Results
    -------
    Written under ``ldata.tx.uns[key_added]``::

        {
            "params": {...},
            "results": pd.DataFrame with columns
              [gene_id, group_a, group_b, stratum?, statistic,
               p_value, p_adj, delta_pi, top_isoform_id,
               n_isoforms_tested, n_reads_a, n_reads_b, test_used]
        }

    ``delta_pi`` is the signed maximum proportion change (positive
    means the named ``top_isoform_id`` increased in ``group_b``).
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(TRANSCRIPT, _caller="tl.die")
    tx_ad = ldata.tx
    if "gene_id" not in tx_ad.var.columns:
        raise ValidationError(
            "tl.die requires var['gene_id'] on the transcript modality."
        )
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.die: groupby={groupby!r} not in gene.obs.columns."
        )
    if hierarchical:
        if stratify_by is None:
            raise ValidationError(
                "tl.die: hierarchical=True requires stratify_by= (a column "
                "of ldata.gene.obs whose distinct values define the strata)."
            )
        if stratify_by not in ldata.gene.obs.columns:
            raise ValidationError(
                f"tl.die: stratify_by={stratify_by!r} not in gene.obs.columns."
            )
    if top_k_isoforms is not None and top_k_isoforms < 2:
        raise ValidationError(
            f"tl.die: top_k_isoforms must be None or ≥2 (got {top_k_isoforms!r}). "
            f"DIE on a single isoform is meaningless."
        )

    # counts matrix
    if layer is None:
        X = tx_ad.X
    else:
        if layer not in tx_ad.layers:
            raise ValidationError(f"tl.die: layer {layer!r} not found.")
        X = tx_ad.layers[layer]
    X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
    X_dense = X_dense.astype(np.float64)

    groups_all = ldata.gene.obs[groupby].astype(str).to_numpy()
    group_labels = sorted(pd.unique(groups_all).tolist())
    if len(group_labels) < 2:
        raise ValidationError(
            f"tl.die: need ≥2 groups in obs[{groupby!r}]; got "
            f"{group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference)

    gene_to_idx = gene_tx_groups(tx_ad.var["gene_id"])
    tx_ids = list(tx_ad.var_names)

    rows: list[dict] = []

    if hierarchical:
        strata = ldata.gene.obs[stratify_by].astype(str).to_numpy()
        stratum_labels = sorted(pd.unique(strata).tolist())
        for stratum in stratum_labels:
            stratum_mask = (strata == stratum)
            if not stratum_mask.any():
                continue
            sub_groups = groups_all[stratum_mask]
            sub_counts = X_dense[stratum_mask, :]
            for g_a, g_b in pairs:
                mask_a = (sub_groups == g_a)
                mask_b = (sub_groups == g_b)
                _emit_rows_for_pair(
                    sub_counts, mask_a, mask_b, g_a, g_b,
                    gene_to_idx=gene_to_idx, tx_ids=tx_ids,
                    top_k_isoforms=top_k_isoforms,
                    min_reads=min_reads, method=method,
                    fisher_max_total=fisher_max_total,
                    rows=rows, stratum=stratum,
                )
    else:
        for g_a, g_b in pairs:
            mask_a = (groups_all == g_a)
            mask_b = (groups_all == g_b)
            _emit_rows_for_pair(
                X_dense, mask_a, mask_b, g_a, g_b,
                gene_to_idx=gene_to_idx, tx_ids=tx_ids,
                top_k_isoforms=top_k_isoforms,
                min_reads=min_reads, method=method,
                fisher_max_total=fisher_max_total,
                rows=rows, stratum=None,
            )

    if rows:
        df = pd.DataFrame(rows)
        # BH per (group_a, group_b) pair (and per stratum if hierarchical).
        if hierarchical:
            df["p_adj"] = np.nan
            for _, sub in df.groupby(["group_a", "group_b", "stratum"], sort=False):
                idx = sub.index
                df.loc[idx, "p_adj"] = bh_fdr(sub["p_value"].to_numpy())
        else:
            df = apply_bh_per_pair(df, p_col="p_value")
        # column ordering
        cols_required = [
            "gene_id", "group_a", "group_b",
        ]
        if hierarchical:
            cols_required.append("stratum")
        cols_required += [
            "statistic", "p_value", "p_adj", "delta_pi",
            "top_isoform_id", "n_isoforms_tested",
            "n_reads_a", "n_reads_b", "test_used",
        ]
        df = df[cols_required]
        df = df.set_index([c for c in ["gene_id", "group_a", "group_b"] +
                           (["stratum"] if hierarchical else []) if c in df.columns])
    else:
        cols = ["statistic", "p_value", "p_adj", "delta_pi",
                "top_isoform_id", "n_isoforms_tested",
                "n_reads_a", "n_reads_b", "test_used"]
        df = pd.DataFrame(columns=cols)

    tx_ad.uns[key_added] = {
        "params": {
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "layer": layer,
            "top_k_isoforms": top_k_isoforms,
            "min_reads": min_reads,
            "hierarchical": hierarchical,
            "stratify_by": stratify_by,
            "fisher_max_total": fisher_max_total,
        },
        "results": df,
    }
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _emit_rows_for_pair(
    X_dense: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    g_a: str,
    g_b: str,
    *,
    gene_to_idx: dict[str, np.ndarray],
    tx_ids: list[str],
    top_k_isoforms: Optional[int],
    min_reads: int,
    method: DIEMethod,
    fisher_max_total: int,
    rows: list[dict],
    stratum: Optional[str],
) -> None:
    """Iterate genes for one (group_a, group_b) pair within a stratum."""
    if not mask_a.any() or not mask_b.any():
        return
    counts_a_all = X_dense[mask_a]
    counts_b_all = X_dense[mask_b]
    for gene, idx in gene_to_idx.items():
        a_per_iso = counts_a_all[:, idx].sum(axis=0)
        b_per_iso = counts_b_all[:, idx].sum(axis=0)
        n_a = float(a_per_iso.sum())
        n_b = float(b_per_iso.sum())
        if n_a < min_reads or n_b < min_reads:
            continue

        row = _die_one_gene(
            a_per_iso=a_per_iso,
            b_per_iso=b_per_iso,
            tx_subset_ids=[tx_ids[int(i)] for i in idx],
            top_k_isoforms=top_k_isoforms,
            method=method,
            fisher_max_total=fisher_max_total,
        )
        if row is None:
            continue
        row["gene_id"] = gene
        row["group_a"] = g_a
        row["group_b"] = g_b
        row["n_reads_a"] = n_a
        row["n_reads_b"] = n_b
        if stratum is not None:
            row["stratum"] = stratum
        rows.append(row)


def _die_one_gene(
    *,
    a_per_iso: np.ndarray,
    b_per_iso: np.ndarray,
    tx_subset_ids: list[str],
    top_k_isoforms: Optional[int],
    method: DIEMethod,
    fisher_max_total: int,
) -> Optional[dict]:
    """Build the 2×(K+1) contingency table and run the chosen test.

    Returns None if the gene has < 2 effective isoforms after filtering.
    """
    pooled = a_per_iso + b_per_iso
    nz_iso = pooled > 0
    if int(nz_iso.sum()) < 2:
        # Single (or no) isoform with any reads — no usage difference possible.
        return None

    a_nz = a_per_iso[nz_iso]
    b_nz = b_per_iso[nz_iso]
    pooled_nz = pooled[nz_iso]
    iso_ids_nz = [tx_subset_ids[int(i)] for i in np.flatnonzero(nz_iso)]
    # rank by pooled and pick top-K; remainder collapses into "other".
    order = np.argsort(-pooled_nz, kind="stable")
    K = (
        min(int(top_k_isoforms), len(order))
        if top_k_isoforms is not None
        else len(order)
    )
    top_idx = order[:K]
    other_idx = order[K:]
    a_top = a_nz[top_idx]
    b_top = b_nz[top_idx]
    if other_idx.size > 0:
        a_top = np.concatenate([a_top, [a_nz[other_idx].sum()]])
        b_top = np.concatenate([b_top, [b_nz[other_idx].sum()]])
        top_iso_ids = [iso_ids_nz[int(i)] for i in top_idx] + ["_other"]
    else:
        top_iso_ids = [iso_ids_nz[int(i)] for i in top_idx]

    table = np.vstack([a_top, b_top])
    # Drop columns where pooled == 0 (defensive — shouldn't happen after nz filter,
    # but the "other" column can be 0 if all reads are already in top-K).
    keep = table.sum(axis=0) > 0
    if int(keep.sum()) < 2:
        return None
    table = table[:, keep]
    top_iso_ids = [top_iso_ids[int(i)] for i in np.flatnonzero(keep)]
    K_eff = table.shape[1]
    total = float(table.sum())

    test_used, stat, pval = _run_die_test(
        table, method=method, fisher_max_total=fisher_max_total, K_eff=K_eff,
        total=total,
    )
    if pval is None:
        return None

    # ΔΠ on the (top + other) columns.
    pi_a = table[0] / max(table[0].sum(), 1e-12)
    pi_b = table[1] / max(table[1].sum(), 1e-12)
    delta = pi_b - pi_a
    j = int(np.abs(delta).argmax())
    return {
        "statistic": float(stat) if stat is not None else np.nan,
        "p_value": float(pval),
        "delta_pi": float(delta[j]),
        "top_isoform_id": top_iso_ids[j],
        "n_isoforms_tested": int(K_eff),
        "test_used": test_used,
    }


def _run_die_test(
    table: np.ndarray,
    *,
    method: DIEMethod,
    fisher_max_total: int,
    K_eff: int,
    total: float,
) -> tuple[str, Optional[float], Optional[float]]:
    """Dispatch to the chosen test. Returns (test_used, statistic, p_value).

    statistic is None when Fisher (Fisher has no canonical statistic).
    """
    chosen = method
    if chosen == "auto":
        # Fisher is exact and the field-canonical choice — but it's slow
        # for K_eff > 5 and intractable for large totals. Switch to χ²
        # past either guardrail.
        if K_eff <= 5 and total <= fisher_max_total:
            chosen = "fisher"
        else:
            chosen = "chi2"

    if chosen == "fisher":
        try:
            # SciPy's fisher_exact handles 2×2 directly; for 2×K it
            # accepts the table on SciPy ≥ 1.11. On older SciPy this
            # raises ValueError, and we fall through to χ².
            res = fisher_exact(table)
            if isinstance(res, tuple):
                pval = float(res[1] if len(res) > 1 else res[0])
            else:
                pval = float(res.pvalue)
            return "fisher", None, pval
        except (ValueError, TypeError):
            chosen = "chi2"  # fall through

    if chosen == "chi2":
        try:
            stat, pval, _, expected = chi2_contingency(table)
        except ValueError:
            return "chi2", None, None
        return "chi2", float(stat), float(pval)

    return "unknown", None, None
