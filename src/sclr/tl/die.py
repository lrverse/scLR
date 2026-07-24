"""Differential Isoform Expression (DIE) — Joglekar / Tilgner brand.

Faithful Python port of the ``DiffSplicingAnalysis`` workflow shipped
with the `scisorseqr` R package (Tilgner lab), grounded in the source
files

* ``R/DiffSplicingAnalysis.R``  (the shell-out dispatcher)
* ``inst/RScript/IsoformTest.R``  (the actual algorithm)
* ``inst/RScript/IsoQuant.R``     (per-gene global isoform ranking)

with all algorithmic details — *not* the surface API — preserved.
The container changes (config-file ⇒ ``LongData`` + ``groupby`` obs
column) and Python idioms (vectorised numpy aggregation, in-memory
bucket maps) are scLR-native; the math is gold-standard.

Algorithm overview
------------------
For every (gene, group_a, group_b):

1. **Per-gene global isoform ranking** (``rank_by="global"``, default).
   Mirrors ``inst/RScript/IsoQuant.R`` lines 37-38: for each gene, sort
   transcripts by pooled count **across all cells in the dataset**,
   0-indexed descending.
2. **Top-K + "other" bucket collapse** (default ``top_k_isoforms=10``).
   Mirrors ``IsoformTest.R`` line 117-118: transcripts ranked
   ``>= top_k_isoforms`` collapse into a single ``_other`` bucket.
   Result is ≤ ``top_k_isoforms + 1`` rows per gene.
3. **Per-(gene, group) filtering**. Mirrors ``IsoformTest.R`` line 122
   (``filter(sum(Sum) >= threshold & length(Sum) >= 2)``): each group
   must independently have ≥ ``min_reads`` reads AND ≥
   ``min_isoforms_per_group`` distinct active buckets at this gene.
4. **π / Δ computation**. Mirrors ``IsoformTest.R`` lines 126-127:
   ``π_a = group_a_counts / Σ group_a``, same for π_b. ``Δ`` is
   directional per ``sign_convention``.
5. **dPI** — the headline effect size. Mirrors ``IsoformTest.R``
   ``deltaPI`` function (lines 73-85) when ``dpi_method='top2_winning_sum'``:

      pos_sum = sum of top-2 largest positive Δ (padded with 0 if <2)
      neg_sum = |sum of top-2 most-negative Δ| (padded with 0 if <2)
      dPI = max(pos_sum, neg_sum) with sign = winning side
      contributors = the (up to 2) isoforms whose Δ matched the
                     winning set, reported in Δ ascending order

   ``dpi_method='max_single'`` is an alternative (current-scLR-style):
   ``dPI = max|Δ|``, single contributor.
6. **Test** (default ``method='chi2'``). Mirrors ``IsoformTest.R``
   line 90: ``scipy.stats.chi2_contingency`` on the 2 × (K+1) table.
   ``method='fisher'`` / ``method='auto'`` are scLR extensions
   (scisorseqr always uses χ²).
7. **BH-FDR** per (group_a, group_b) — mirrors ``IsoformTest.R`` line
   143. The scisorseqr ``hierLevel`` Bonferroni multiplier is exposed
   via ``hierarchy_depth_multiplier`` for users who want tree-traversal
   semantics (not the default).
8. **Significance flag**. Mirrors the convention used by
   ``DiffSplicingAnalysis`` downstream (vignette + ``triangleHeatmap_Viz.R``):
   ``p_adj ≤ fdr_threshold AND |dPI| ≥ min_abs_dpi``.

Per-stratum mode (``stratify_by`` set) runs the entire pipeline
independently within each value of the stratifier column with its own
BH-FDR. This is NOT the same as scisorseqr's tree-traversal hierarchy
mode (which loads sigGenes from a parent node and tests only those at
the child — a sequential dependency). The published tree-traversal
mode is out of scope here; users wanting it can call ``tl.die`` once
per level and chain the gene lists by hand.

Sign convention
---------------
scisorseqr defines ``Δ = π(group_a) − π(group_b)`` so positive dPI =
shift towards group_a. scLR-wide convention is the opposite: ``Δ =
π(alt) − π(ref)`` — positive dPI = shift towards the alt / second
group. The default ``sign_convention='alt_minus_ref'`` matches
``tl.dtu`` / ``tl.switch`` and the downstream consumer
:func:`sclr.tl.classify_dtu_vs_dge`. Pass
``sign_convention='ref_minus_alt'`` for byte-for-byte value parity
with scisorseqr; the magnitude and contributing isoform identities are
identical either way.

Result schema
-------------
``ldata.mod["gene"].uns[key_added]['tables']['results']`` — MultiIndex
``(gene_id, group_a, group_b[, stratum])`` with columns::

    statistic, p_value, p_adj, significant,
    delta_pi, dpi_method,
    top_isoform_id, top_isoform_id_2,
    n_isoforms_tested, n_reads_a, n_reads_b,
    test_used

The ``_other`` bucket appears as a literal isoform id when it wins.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import chi2_contingency, fisher_exact

from sclr._exceptions import StatisticalError
from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_pairs,
    resolve_obs_groups,
    write_uns_payload,
)
from sclr._stats._fdr import bh_fdr
from lrdata import LongData


__all__ = ["die"]


# ---------------------------------------------------------------------------
# Reusable single-gene helper (consumed by sclr.tl.apa.apa_test)
# ---------------------------------------------------------------------------


def _die_one_gene(
    *,
    a_per_iso: np.ndarray,
    b_per_iso: np.ndarray,
    tx_subset_ids: Sequence[str],
    top_k_isoforms: Optional[int],
    method: "DIEMethod" = "chi2",
    dpi_method: "DIEDpiMethod" = "top2_winning_sum",
    sign_convention: "DIESignConvention" = "alt_minus_ref",
    fisher_max_total: int = 50_000,
) -> Optional[dict]:
    """Run the DIE bucket-aggregate + dPI + test machinery on a single gene.

    Private helper kept callable so :func:`sclr.tl.apa.apa_test` can
    reuse the exact same algorithm on polyA-site usage tables.
    Returns the per-(gene, pair) dict (without the gene_id /
    group_a / group_b labels), or ``None`` when the gene is degenerate
    after bucket filtering.

    Parameters
    ----------
    a_per_iso, b_per_iso
        Per-(isoform / site) pooled counts in groups A and B.
    tx_subset_ids
        Stable isoform / site identifiers (parallel to the count
        vectors).
    top_k_isoforms
        Top-K cap. ``None`` keeps every active site as its own bucket
        (no ``_other`` collapse).

    The other parameters match :func:`die` semantics.
    """
    a_per_iso = np.asarray(a_per_iso, dtype=np.float64)
    b_per_iso = np.asarray(b_per_iso, dtype=np.float64)
    pooled = a_per_iso + b_per_iso
    k = (
        int(top_k_isoforms) if top_k_isoforms is not None
        else int((pooled > 0).sum())
    )
    if k < 2:
        return None
    bucket_map = _build_bucket_map_for_gene(
        pooled, list(tx_subset_ids), top_k=k,
    )
    if bucket_map is None:
        return None
    tx_to_bucket, bucket_to_iso = bucket_map
    n_buckets = int(tx_to_bucket[tx_to_bucket >= 0].max()) + 1
    bucket_a = np.zeros(n_buckets, dtype=np.float64)
    bucket_b = np.zeros(n_buckets, dtype=np.float64)
    for local_pos, b in enumerate(tx_to_bucket):
        if b < 0:
            continue
        bucket_a[b] += a_per_iso[local_pos]
        bucket_b[b] += b_per_iso[local_pos]

    keep_col = (bucket_a + bucket_b) > 0
    table = np.vstack([bucket_a[keep_col], bucket_b[keep_col]])
    if int(table.shape[1]) < 2:
        return None
    K_eff = int(table.shape[1])
    kept_bucket_indices = [int(b) for b in range(n_buckets) if keep_col[b]]
    bucket_labels = [_bucket_label(b, bucket_to_iso) for b in kept_bucket_indices]
    test_used, stat, pval = _run_die_test(
        table, method=method,
        fisher_max_total=fisher_max_total,
        K_eff=K_eff,
    )
    if pval is None:
        return None
    pi_a = table[0] / table[0].sum()
    pi_b = table[1] / table[1].sum()
    if sign_convention == "alt_minus_ref":
        delta = pi_b - pi_a
    else:
        delta = pi_a - pi_b
    if dpi_method == "top2_winning_sum":
        dpi, id_1, id_2 = _dpi_top2_winning_sum(delta, bucket_labels)
    else:
        dpi, id_1, id_2 = _dpi_max_single(delta, bucket_labels)
    return {
        "statistic": float(stat) if stat is not None else np.nan,
        "p_value": float(pval),
        "delta_pi": float(dpi),
        "top_isoform_id": id_1,
        "top_isoform_id_2": id_2,
        "n_isoforms_tested": K_eff,
        "test_used": test_used,
    }


DIEMethod = Literal["chi2", "fisher", "auto"]
DIESignConvention = Literal["alt_minus_ref", "ref_minus_alt"]
DIEDpiMethod = Literal["top2_winning_sum", "max_single"]
DIERankBy = Literal["global", "per_pair"]


_OTHER_LABEL = "_other"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def die(
    ldata: LongData,
    groupby: str,
    *,
    top_k_isoforms: int = 10,
    min_reads: int = 25,
    min_isoforms_per_group: int = 2,
    method: DIEMethod = "chi2",
    dpi_method: DIEDpiMethod = "top2_winning_sum",
    fdr_threshold: float = 0.05,
    min_abs_dpi: float = 0.1,
    sign_convention: DIESignConvention = "alt_minus_ref",
    rank_by: DIERankBy = "global",
    reference: Optional[str] = None,
    stratify_by: Optional[str] = None,
    hierarchy_depth_multiplier: int = 1,
    layer: Optional[str] = None,
    fisher_max_total: int = 50_000,
    key_added: str = "die",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential isoform expression test between groups.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. ``mod['transcript'].var['gene_id']``
        must be populated.
    groupby
        Column in ``ldata.mod["gene"].obs`` providing per-cell group labels.
        ≥ 2 distinct groups required.
    top_k_isoforms
        Per-gene cap on individual isoform buckets. The K most-
        abundant isoforms (by per-gene global pooled count, default)
        keep their own bucket; the rest collapse into a single
        ``_other`` bucket. Default 10 matches scisorseqr's
        ``numIsoforms``.
    min_reads
        Per-group, per-gene total-read floor. Default 25 matches
        scisorseqr's ``minNumReads``. Genes failing this on EITHER
        side are skipped for that comparison.
    min_isoforms_per_group
        Per-group, per-gene minimum number of active (positive-read)
        buckets. Default 2 matches scisorseqr's ``length(Sum) >= 2``
        filter (``IsoformTest.R`` line 122). Genes where either group
        has < this many active isoforms are skipped.
    method
        ``"chi2"`` (default) — :func:`scipy.stats.chi2_contingency` on
        the (2 × n_buckets) table; matches scisorseqr's only choice.
        ``"fisher"`` — :func:`scipy.stats.fisher_exact` (scLR
        extension; slow for K > 5).
        ``"auto"`` — Fisher when K ≤ 5 and total ≤ ``fisher_max_total``,
        else χ². scisorseqr never picks this path.
    dpi_method
        ``"top2_winning_sum"`` (default; scisorseqr canonical) —
        ``dPI = ±max(sum of top-2 positive Δ, |sum of top-2 negative Δ|)``.
        Reports up to **two** contributing isoforms (the matches to
        the winning side, in Δ ascending order — same as scisorseqr).
        ``"max_single"`` — ``dPI = signed max|Δ|`` with one contributor.
    fdr_threshold
        BH-FDR cutoff used for the ``significant`` column. Default 0.05.
    min_abs_dpi
        Effect-size floor for ``significant``. Default 0.1 matches
        the ``triangleHeatmap_Viz.R`` convention
        (``FDR <= 0.05 & abs(dPI) >= 0.1``).
    sign_convention
        ``"alt_minus_ref"`` (default; scLR-wide convention) —
        ``Δ = π(group_b) − π(group_a)``. Positive dPI ⇒ shift towards
        ``group_b``.
        ``"ref_minus_alt"`` — scisorseqr convention. Equivalent up to
        a global sign flip; magnitudes and contributing isoform
        identities are identical.
    rank_by
        ``"global"`` (default; scisorseqr canonical) — per-gene
        isoform ranks come from pooled counts across **all** cells
        in the dataset (matches ``IsoQuant.R`` lines 37-38). This
        makes the same gene's top-K identical across every pair.
        ``"per_pair"`` — rank uses only the cells in (group_a ∪
        group_b). More honest for some comparisons but breaks
        cross-pair comparability.
    reference
        If set, ``(reference, other)`` for every other group instead
        of all unordered pairs.
    stratify_by
        Column in ``ldata.mod["gene"].obs``. When given, the whole pipeline
        runs **independently within each stratum** (per-stratum BH).
        This is **not** scisorseqr's tree-traversal hierarchical mode
        (which loads sigGenes from a parent node to filter the
        child's gene list); see the module docstring.
    hierarchy_depth_multiplier
        Optional integer (default 1, no effect) applied multiplicatively
        to ``p_adj`` after BH. Exposes scisorseqr's ``hierLevel``
        knob (``IsoformTest.R`` line 143) for users running their
        own tree-walk where this test sits at depth >1.
    layer
        Transcript layer to read counts from. ``None`` (default) = ``.X``.
    fisher_max_total
        Skip Fisher's exact when total table count exceeds this
        (Fisher is very slow on huge tables). Falls back to χ² in
        ``method='auto'``. Has no effect on ``method='chi2'``.
    key_added
        Result key under ``ldata.mod["gene"].uns``.
    copy
        Standard scLR semantics.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.
    """
    if copy:
        ldata = ldata.copy()
    _validate_args(
        ldata, groupby=groupby, top_k_isoforms=top_k_isoforms,
        min_reads=min_reads, min_isoforms_per_group=min_isoforms_per_group,
        method=method, dpi_method=dpi_method,
        fdr_threshold=fdr_threshold, min_abs_dpi=min_abs_dpi,
        sign_convention=sign_convention, rank_by=rank_by,
        stratify_by=stratify_by, hierarchy_depth_multiplier=hierarchy_depth_multiplier,
    )

    if "transcript" not in ldata.mod:


        raise ValueError("tl.die" + f" requires modality {'transcript'!r}.")
    tx_ad = ldata.mod["transcript"]
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "tl.die requires var['gene_id'] on the transcript modality."
        )

    # die uses χ² / Fisher on contingency tables — count-based tests.
    X_dense = resolve_counts_matrix(
        tx_ad, layer,
        caller="tl.die",
        require_nonnegative_int=True,
    )

    gene_to_idx = resolve_gene_groups(tx_ad)
    tx_ids = [str(t) for t in tx_ad.var_names]

    groups_all = resolve_obs_groups(ldata, groupby, modality="transcript").to_numpy()
    group_labels = sorted(pd.unique(groups_all).tolist())
    if len(group_labels) < 2:
        raise ValueError(
            f"tl.die: need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference=reference)

    # Pre-compute the global per-gene bucket map (scisorseqr's IsoQuant.R step).
    # Built once over ALL cells regardless of stratify_by or pair masking — the
    # whole point of the "global" convention is that one gene gets one ranking.
    global_bucket_map: Optional[dict[str, tuple[np.ndarray, dict[int, list[str]]]]] = None
    if rank_by == "global":
        global_bucket_map = _build_global_bucket_map(
            X_dense, gene_to_idx, tx_ids, top_k=top_k_isoforms,
        )

    rows: list[dict] = []
    if stratify_by is not None:
        strata = resolve_obs_groups(ldata, stratify_by, modality="transcript").to_numpy()
        stratum_labels = sorted(pd.unique(strata).tolist())
        for stratum in stratum_labels:
            stratum_mask = strata == stratum
            if not stratum_mask.any():
                continue
            sub_groups = groups_all[stratum_mask]
            sub_counts = X_dense[stratum_mask, :]
            for g_a, g_b in pairs:
                mask_a = sub_groups == g_a
                mask_b = sub_groups == g_b
                _emit_rows_for_pair(
                    sub_counts, mask_a, mask_b, g_a, g_b,
                    gene_to_idx=gene_to_idx, tx_ids=tx_ids,
                    top_k_isoforms=top_k_isoforms,
                    min_reads=min_reads,
                    min_isoforms_per_group=min_isoforms_per_group,
                    method=method, dpi_method=dpi_method,
                    sign_convention=sign_convention,
                    fisher_max_total=fisher_max_total,
                    rank_by=rank_by,
                    global_bucket_map=global_bucket_map,
                    rows=rows, stratum=stratum,
                )
    else:
        for g_a, g_b in pairs:
            mask_a = groups_all == g_a
            mask_b = groups_all == g_b
            _emit_rows_for_pair(
                X_dense, mask_a, mask_b, g_a, g_b,
                gene_to_idx=gene_to_idx, tx_ids=tx_ids,
                top_k_isoforms=top_k_isoforms,
                min_reads=min_reads,
                min_isoforms_per_group=min_isoforms_per_group,
                method=method, dpi_method=dpi_method,
                sign_convention=sign_convention,
                fisher_max_total=fisher_max_total,
                rank_by=rank_by,
                global_bucket_map=global_bucket_map,
                rows=rows, stratum=None,
            )

    df = _assemble_result_frame(
        rows,
        stratified=stratify_by is not None,
        fdr_threshold=fdr_threshold,
        min_abs_dpi=min_abs_dpi,
        hierarchy_depth_multiplier=hierarchy_depth_multiplier,
    )

    write_uns_payload(
        ldata.mod["gene"],
        key_added,
        params={
            "groupby": groupby,
            "top_k_isoforms": top_k_isoforms,
            "min_reads": min_reads,
            "min_isoforms_per_group": min_isoforms_per_group,
            "method": method,
            "dpi_method": dpi_method,
            "fdr_threshold": fdr_threshold,
            "min_abs_dpi": min_abs_dpi,
            "sign_convention": sign_convention,
            "rank_by": rank_by,
            "reference": reference,
            "stratify_by": stratify_by,
            "hierarchy_depth_multiplier": hierarchy_depth_multiplier,
            "layer": layer,
            "fisher_max_total": fisher_max_total,
        },
        tables={"results": df},
        source_modality="transcript",
        feature_axis="gene",
        summary={
            "n_rows": int(len(df)),
            "n_significant": int(df["significant"].sum()) if len(df) else 0,
            "n_pairs": len(pairs),
            "stratified": bool(stratify_by is not None),
        },
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def _validate_args(
    ldata: LongData,
    *,
    groupby: str,
    top_k_isoforms: int,
    min_reads: int,
    min_isoforms_per_group: int,
    method: str,
    dpi_method: str,
    fdr_threshold: float,
    min_abs_dpi: float,
    sign_convention: str,
    rank_by: str,
    stratify_by: Optional[str],
    hierarchy_depth_multiplier: int,
) -> None:
    if groupby not in ldata.mod["gene"].obs.columns:
        raise ValueError(
            f"tl.die: groupby={groupby!r} not in gene.obs.columns."
        )
    if top_k_isoforms is None or top_k_isoforms < 2:
        raise ValueError(
            f"tl.die: top_k_isoforms must be ≥ 2 (got {top_k_isoforms!r}); "
            "DIE on a single isoform is meaningless."
        )
    if min_reads < 0:
        raise ValueError(f"tl.die: min_reads must be ≥ 0 (got {min_reads}).")
    if min_isoforms_per_group < 2:
        raise ValueError(
            f"tl.die: min_isoforms_per_group must be ≥ 2 (got {min_isoforms_per_group})."
        )
    if method not in ("chi2", "fisher", "auto"):
        raise ValueError(
            f"tl.die: unknown method={method!r} (expected 'chi2' / 'fisher' / 'auto')."
        )
    if dpi_method not in ("top2_winning_sum", "max_single"):
        raise ValueError(
            f"tl.die: unknown dpi_method={dpi_method!r} "
            "(expected 'top2_winning_sum' / 'max_single')."
        )
    if not (0.0 < fdr_threshold <= 1.0):
        raise ValueError(
            f"tl.die: fdr_threshold must be in (0, 1] (got {fdr_threshold})."
        )
    if min_abs_dpi < 0.0:
        raise ValueError(f"tl.die: min_abs_dpi must be ≥ 0 (got {min_abs_dpi}).")
    if sign_convention not in ("alt_minus_ref", "ref_minus_alt"):
        raise ValueError(
            f"tl.die: unknown sign_convention={sign_convention!r} "
            "(expected 'alt_minus_ref' / 'ref_minus_alt')."
        )
    if rank_by not in ("global", "per_pair"):
        raise ValueError(
            f"tl.die: unknown rank_by={rank_by!r} (expected 'global' / 'per_pair')."
        )
    if stratify_by is not None and stratify_by not in ldata.mod["gene"].obs.columns:
        raise ValueError(
            f"tl.die: stratify_by={stratify_by!r} not in gene.obs.columns."
        )
    if hierarchy_depth_multiplier < 1:
        raise ValueError(
            f"tl.die: hierarchy_depth_multiplier must be ≥ 1 "
            f"(got {hierarchy_depth_multiplier})."
        )


# ---------------------------------------------------------------------------
# Bucket map (the scisorseqr IsoID assignment + collapse)
# ---------------------------------------------------------------------------


def _build_bucket_map_for_gene(
    pooled_counts: np.ndarray,
    tx_iso_ids: list[str],
    *,
    top_k: int,
) -> Optional[tuple[np.ndarray, dict[int, list[str]]]]:
    """Build the (tx → bucket index, bucket → contributing tx ids) map.

    Mirrors scisorseqr's per-gene IsoQuant.R + IsoformTest.R collapse:
    rank transcripts by ``pooled_counts`` descending, assign 0..top_k-1
    individually, collapse the rest into bucket ``top_k`` (= ``_other``).
    Transcripts with zero pooled count are excluded.

    Returns
    -------
    (tx_to_bucket, bucket_to_iso_ids) or None
        ``tx_to_bucket`` has shape (n_tx,); positions that survived the
        ``pooled > 0`` filter carry their bucket index, dropped ones
        carry -1. ``bucket_to_iso_ids`` maps each present bucket idx
        to the list of transcript ids it merged. Returns ``None``
        when fewer than 2 non-zero transcripts (no DIE possible).
    """
    pooled = np.asarray(pooled_counts, dtype=np.float64)
    nz_idx = np.where(pooled > 0)[0]
    if nz_idx.size < 2:
        return None
    desc_order = nz_idx[np.argsort(-pooled[nz_idx], kind="stable")]
    K = min(int(top_k), int(desc_order.size))

    tx_to_bucket = np.full(len(pooled), -1, dtype=np.int64)
    bucket_to_iso: dict[int, list[str]] = {}
    for rank in range(K):
        tx_idx = int(desc_order[rank])
        tx_to_bucket[tx_idx] = rank
        bucket_to_iso[rank] = [tx_iso_ids[tx_idx]]
    if desc_order.size > K:
        other_ids = []
        for tx_idx in desc_order[K:]:
            tx_to_bucket[int(tx_idx)] = K
            other_ids.append(tx_iso_ids[int(tx_idx)])
        bucket_to_iso[K] = other_ids
    return tx_to_bucket, bucket_to_iso


def _build_global_bucket_map(
    X_dense: np.ndarray,
    gene_to_idx: dict[str, np.ndarray],
    tx_ids: list[str],
    *,
    top_k: int,
) -> dict[str, tuple[np.ndarray, dict[int, list[str]]]]:
    """Per-gene bucket map computed on counts pooled over all cells.

    Matches the canonical scisorseqr IsoQuant.R behavior of assigning
    each gene's per-isoform rank from the entire dataset, NOT per
    comparison. The map is then reused by every (group_a, group_b)
    pair (and every stratum).

    Genes with < 2 non-zero transcripts globally are absent from the
    map; downstream code skips them.
    """
    out: dict[str, tuple[np.ndarray, dict[int, list[str]]]] = {}
    for gene_id, idx in gene_to_idx.items():
        pooled = X_dense[:, idx].sum(axis=0)
        sub_ids = [tx_ids[int(i)] for i in idx]
        m = _build_bucket_map_for_gene(pooled, sub_ids, top_k=top_k)
        if m is not None:
            out[gene_id] = m
    return out


# ---------------------------------------------------------------------------
# Per-(group_a, group_b) row emission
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
    top_k_isoforms: int,
    min_reads: int,
    min_isoforms_per_group: int,
    method: DIEMethod,
    dpi_method: DIEDpiMethod,
    sign_convention: DIESignConvention,
    fisher_max_total: int,
    rank_by: DIERankBy,
    global_bucket_map: Optional[dict],
    rows: list[dict],
    stratum: Optional[str],
) -> None:
    """Iterate genes for one (group_a, group_b) pair within a stratum."""
    if not mask_a.any() or not mask_b.any():
        return
    counts_a_all = X_dense[mask_a]
    counts_b_all = X_dense[mask_b]
    for gene, idx in gene_to_idx.items():
        if rank_by == "global":
            bucket_map = (global_bucket_map or {}).get(gene)
        else:
            pair_mask = mask_a | mask_b
            pooled_pair = X_dense[pair_mask][:, idx].sum(axis=0)
            sub_ids = [tx_ids[int(i)] for i in idx]
            bucket_map = _build_bucket_map_for_gene(
                pooled_pair, sub_ids, top_k=top_k_isoforms,
            )
        if bucket_map is None:
            continue
        tx_to_bucket, bucket_to_iso = bucket_map
        # `tx_to_bucket` is indexed by local gene-subset positions
        # (length = len(idx)), matching the local layout of
        # `counts_a_all[:, idx]` and `counts_b_all[:, idx]`.
        counts_a_gene = counts_a_all[:, idx].sum(axis=0)
        counts_b_gene = counts_b_all[:, idx].sum(axis=0)
        n_buckets = (
            int(tx_to_bucket[tx_to_bucket >= 0].max()) + 1
            if (tx_to_bucket >= 0).any()
            else 0
        )
        if n_buckets < 2:
            continue
        bucket_a = np.zeros(n_buckets, dtype=np.float64)
        bucket_b = np.zeros(n_buckets, dtype=np.float64)
        for local_pos, b in enumerate(tx_to_bucket):
            if b < 0:
                continue
            bucket_a[b] += counts_a_gene[local_pos]
            bucket_b[b] += counts_b_gene[local_pos]

        n_a_reads = float(bucket_a.sum())
        n_b_reads = float(bucket_b.sum())
        if n_a_reads < min_reads or n_b_reads < min_reads:
            continue
        if (
            int((bucket_a > 0).sum()) < min_isoforms_per_group
            or int((bucket_b > 0).sum()) < min_isoforms_per_group
        ):
            continue

        # Drop columns where BOTH groups have zero reads at the bucket
        # (defensive: can happen at "_other" when all rank≥K txs are
        # only present outside the (A ∪ B) cells under global ranking).
        keep_col = (bucket_a + bucket_b) > 0
        table = np.vstack([bucket_a[keep_col], bucket_b[keep_col]])
        K_eff = int(table.shape[1])
        if K_eff < 2:
            continue
        kept_bucket_indices = [int(b) for b in range(n_buckets) if keep_col[b]]
        bucket_labels = [_bucket_label(b, bucket_to_iso) for b in kept_bucket_indices]

        test_used, stat, pval = _run_die_test(
            table, method=method,
            fisher_max_total=fisher_max_total,
            K_eff=K_eff,
        )
        if pval is None:
            continue

        pi_a = table[0] / table[0].sum()
        pi_b = table[1] / table[1].sum()
        if sign_convention == "alt_minus_ref":
            delta = pi_b - pi_a
        else:
            delta = pi_a - pi_b

        if dpi_method == "top2_winning_sum":
            dpi, id_1, id_2 = _dpi_top2_winning_sum(delta, bucket_labels)
        else:
            dpi, id_1, id_2 = _dpi_max_single(delta, bucket_labels)

        row = {
            "gene_id": gene,
            "group_a": g_a, "group_b": g_b,
            "statistic": float(stat) if stat is not None else np.nan,
            "p_value": float(pval),
            "delta_pi": float(dpi),
            "dpi_method": dpi_method,
            "top_isoform_id": id_1,
            "top_isoform_id_2": id_2,
            "n_isoforms_tested": K_eff,
            "n_reads_a": n_a_reads,
            "n_reads_b": n_b_reads,
            "test_used": test_used,
        }
        if stratum is not None:
            row["stratum"] = stratum
        rows.append(row)


def _bucket_label(bucket_idx: int, bucket_to_iso: dict[int, list[str]]) -> str:
    """Single label per bucket. Singletons report the isoform id;
    multi-isoform buckets (the ``_other`` bucket) report the literal
    ``_other`` token, matching scisorseqr's IsoID=``inum`` placeholder."""
    ids = bucket_to_iso.get(bucket_idx, [])
    if len(ids) == 1:
        return ids[0]
    return _OTHER_LABEL


# ---------------------------------------------------------------------------
# dPI methods
# ---------------------------------------------------------------------------


def _dpi_top2_winning_sum(
    delta: np.ndarray, iso_labels: Sequence[str],
) -> tuple[float, Optional[str], Optional[str]]:
    """scisorseqr ``deltaPI``: ±max(top-2 positive Δ sum, |top-2 negative Δ sum|).

    Adapted from ``IsoformTest.R`` lines 73-85 (see the note below for
    the one deliberate deviation from its literal output). Returns
    ``(signed_dpi, contributor_1, contributor_2)``. Contributors are
    reported in Δ ascending order — matching the R behavior where
    ``filter(delta %in% x) %>% select(IsoID)`` follows the parent
    DataFrame's row order (sorted ASC by Δ in IsoformTest.R line 128).

    .. note::

        Unlike the R reference, contributors are tracked by **index**
        rather than by value-matching padded with 0.0. The R padded-zero
        behaviour can misidentify a true-zero-Δ isoform as a contributor
        when the winning side has fewer than 2 real contributors. dPI
        magnitude and sign are identical; only the reported isoform
        identities differ in that edge case.
    """
    delta = np.asarray(delta, dtype=np.float64)
    pos_mask = delta > 0
    neg_mask = delta < 0
    n_pos = pos_mask.sum()
    n_neg = neg_mask.sum()

    # --- positive side ------------------------------------------------
    if n_pos >= 2:
        pos_indices = np.where(pos_mask)[0]
        pos_order = np.argsort(delta[pos_indices], kind="stable")
        pos_contrib = pos_indices[pos_order[-2:]]  # 2 largest, Δ-asc
        pos_sum = float(delta[pos_contrib].sum())
    elif n_pos == 1:
        pos_contrib = np.where(pos_mask)[0]
        pos_sum = float(delta[pos_contrib[0]])
    else:
        pos_contrib = np.array([], dtype=np.intp)
        pos_sum = 0.0

    # --- negative side ------------------------------------------------
    if n_neg >= 2:
        neg_indices = np.where(neg_mask)[0]
        neg_order = np.argsort(delta[neg_indices], kind="stable")
        neg_contrib = neg_indices[neg_order[:2]]  # 2 most negative, Δ-asc
        neg_sum = abs(float(delta[neg_contrib].sum()))
    elif n_neg == 1:
        neg_contrib = np.where(neg_mask)[0]
        neg_sum = abs(float(delta[neg_contrib[0]]))
    else:
        neg_contrib = np.array([], dtype=np.intp)
        neg_sum = 0.0

    magnitude = max(pos_sum, neg_sum)
    if pos_sum >= neg_sum:
        signed = +magnitude
        winners = pos_contrib
    else:
        signed = -magnitude
        winners = neg_contrib

    # Winners are already in Δ‑ascending order (from the stable sort above).
    id_1 = str(iso_labels[int(winners[0])]) if winners.size >= 1 else None
    id_2 = str(iso_labels[int(winners[1])]) if winners.size >= 2 else None
    return signed, id_1, id_2


def _dpi_max_single(
    delta: np.ndarray, iso_labels: Sequence[str],
) -> tuple[float, Optional[str], Optional[str]]:
    """Single max|Δ| effect-size variant.

    Returns the signed Δ with maximum absolute value, plus the
    corresponding isoform label; the second contributor is always None.
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.size == 0:
        return 0.0, None, None
    j = int(np.abs(delta).argmax())
    return float(delta[j]), str(iso_labels[j]), None


# ---------------------------------------------------------------------------
# Test dispatcher
# ---------------------------------------------------------------------------


def _run_die_test(
    table: np.ndarray,
    *,
    method: DIEMethod,
    fisher_max_total: int,
    K_eff: int,
) -> tuple[str, Optional[float], Optional[float]]:
    """Run the chosen contingency test. Returns ``(test_used,
    statistic, p_value)``; statistic is None for Fisher (no canonical
    scalar). On degenerate inputs returns ``("...", None, None)``.

    Degenerate cases that legitimately raise are caught **at this
    boundary only**: scipy reports ``ValueError`` on shape-< 2×2 or
    all-zero rows / columns. Both are "skip this gene" signals, not
    bugs we want to swallow elsewhere.
    """
    chosen = method
    if chosen == "auto":
        if K_eff <= 5 and float(table.sum()) <= fisher_max_total:
            chosen = "fisher"
        else:
            chosen = "chi2"

    if chosen == "fisher":
        try:
            res = fisher_exact(table)
        except (ValueError, TypeError):
            # Older SciPy can't do 2×K Fisher; fall back to χ².
            chosen = "chi2"
        else:
            pval = float(res[1] if isinstance(res, tuple) else res.pvalue)
            return "fisher", None, pval

    if chosen == "chi2":
        try:
            stat, pval, _, _ = chi2_contingency(table)
        except ValueError:
            return "chi2", None, None
        return "chi2", float(stat), float(pval)

    return "unknown", None, None


# ---------------------------------------------------------------------------
# Assembly + BH-FDR + significance flag
# ---------------------------------------------------------------------------


_CANONICAL_COLS_BASE = [
    "gene_id", "group_a", "group_b",
    "statistic", "p_value", "p_adj", "significant",
    "delta_pi", "dpi_method",
    "top_isoform_id", "top_isoform_id_2",
    "n_isoforms_tested", "n_reads_a", "n_reads_b",
    "test_used",
]


def _assemble_result_frame(
    rows: list[dict],
    *,
    stratified: bool,
    fdr_threshold: float,
    min_abs_dpi: float,
    hierarchy_depth_multiplier: int,
) -> pd.DataFrame:
    """Combine per-(gene, pair[, stratum]) rows into the final table.

    Applies BH-FDR per (group_a, group_b[, stratum]) stratum,
    multiplies by ``hierarchy_depth_multiplier`` (scisorseqr's
    ``hierLevel``), then flags significance = ``p_adj ≤ fdr_threshold
    AND |delta_pi| ≥ min_abs_dpi`` (the convention used by
    ``triangleHeatmap_Viz.R``).
    """
    cols = list(_CANONICAL_COLS_BASE)
    if stratified:
        cols.insert(3, "stratum")
    if not rows:
        empty = pd.DataFrame(columns=cols)
        index_cols = ["gene_id", "group_a", "group_b"] + (
            ["stratum"] if stratified else []
        )
        empty = empty.set_index(index_cols)
        return empty

    df = pd.DataFrame(rows)
    pair_cols = ["group_a", "group_b"] + (["stratum"] if stratified else [])
    df["p_adj"] = np.nan
    for _, sub in df.groupby(pair_cols, sort=False):
        adj = bh_fdr(sub["p_value"].to_numpy())
        df.loc[sub.index, "p_adj"] = adj
    if hierarchy_depth_multiplier != 1:
        df["p_adj"] = np.minimum(df["p_adj"] * float(hierarchy_depth_multiplier), 1.0)
    df["significant"] = (
        (df["p_adj"] <= float(fdr_threshold))
        & (df["delta_pi"].abs() >= float(min_abs_dpi))
    ).fillna(False)

    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[cols]
    index_cols = ["gene_id", "group_a", "group_b"] + (
        ["stratum"] if stratified else []
    )
    df = df.set_index(index_cols)
    return df
