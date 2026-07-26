"""Shared per-gene compositional test over a counts + ``gene_id`` modality.

``mod["apa"]``, ``mod["tss"]`` and ``mod["tes"]`` carry the same
contract — a count matrix plus ``var["gene_id"]`` — and ask the same
question: does the within-gene distribution over that modality's
features shift between two cell groups? :func:`sclr.tl.apa_test`,
:func:`sclr.tl.alt_tss_test` and :func:`sclr.tl.alt_tes_test` are thin
bindings over the driver here, differing only in which modality they
address and how they name themselves in errors.

The kernel lives in its own module rather than in any one of those
three so no binding has to import another; when it lived beside
``apa_test`` the three entry points had already drifted apart on
label stringification, NaN handling, count validation and the shape of
the zero-result table.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd

from lrdata import LongData
from sclr._resolvers import (
    resolve_counts_matrix,
    resolve_gene_groups,
    resolve_group_labels,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import apply_bh_per_pair
from sclr.tl.die import _die_one_gene
from sclr.tl.dtu import _dtu_chi2, _dtu_dirichlet_multinomial


#: Methods accepted by every binding. ``"em"`` is an alias of
#: ``"dirichlet_multinomial"``.
CompositionMethod = Literal["chi2", "dirichlet_multinomial", "em", "fisher"]

# Result-table schema, shared by apa / tss / tes. Consumed by
# pl.apa_volcano (delta_pi, p_adj, top_site_id) — keep the names stable.
_ID_COLUMNS = ["gene_id", "group_a", "group_b"]
_VALUE_COLUMNS = [
    "statistic", "p_value", "p_adj", "delta_pi", "top_site_id",
    "n_sites_tested", "n_reads_a", "n_reads_b", "test_used",
]


def _composition_test(
    ldata: LongData,
    groupby: str,
    *,
    modality: str,
    caller: str,
    gene_id_hint: str,
    method: CompositionMethod,
    reference: Optional[str],
    layer: Optional[str],
    min_reads: int,
    min_sites_per_gene: int,
    top_k_sites: int,
    allow_fractional_counts: bool,
    key_added: str,
    copy: bool,
) -> Optional[LongData]:
    """Per-gene compositional shift on a (cells × sites) count modality.

    Drives ``apa`` / ``tss`` / ``tes``: all three carry a count matrix
    plus ``var['gene_id']``, so the pipeline (resolve counts → group by
    gene → per-pair test → BH within pair → payload) is identical and
    only the modality key, the caller name in error messages, and the
    ``var['gene_id']`` remediation hint differ.
    """
    if copy:
        ldata = ldata.copy()

    if modality not in ldata.mod:
        raise ValueError(f"{caller} requires modality {modality!r}.")
    mod = ldata.mod[modality]

    if "gene_id" not in mod.var.columns:
        raise ValueError(
            f"{caller} requires var['gene_id'] on mod[{modality!r}]. "
            f"{gene_id_hint}"
        )

    method_resolved = "dirichlet_multinomial" if method == "em" else method
    if method_resolved not in ("chi2", "dirichlet_multinomial", "fisher"):
        raise ValueError(
            f"{caller}: method={method!r}; expected one of "
            "{chi2, dirichlet_multinomial, em, fisher}."
        )

    if allow_fractional_counts and method_resolved == "fisher":
        raise ValueError(
            f"{caller}: allow_fractional_counts=True is incompatible with "
            "method='fisher'. Fisher's exact test enumerates hypergeometric "
            "tables, so the kernel rounds its input to whole reads — "
            "fractional counts would be silently altered before the test. "
            "Use method='dirichlet_multinomial' (defined on non-negative "
            "reals) or round the counts yourself and own the choice."
        )

    # χ² / Fisher / DM are all count-based; the gate rejects
    # proportion / log1p layers instead of silently testing them.
    X = resolve_counts_matrix(
        mod, layer, caller=caller, require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts,
    )

    groups = resolve_group_labels(
        ldata, groupby, caller=caller, modality=modality
    )
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValueError(
            f"{caller}: need ≥2 groups in obs[{groupby!r}]; got "
            f"{group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference=reference)
    masks = {label: groups == label for label in group_labels}

    site_ids = mod.var_names.to_numpy()
    n_skipped_min_sites = 0
    n_skipped_untestable = 0

    rows: list[dict] = []
    for gene, idx in resolve_gene_groups(mod).items():
        if not gene:
            # Sites with empty gene_id (intergenic / unmapped) — skip.
            continue
        if len(idx) < min_sites_per_gene:
            n_skipped_min_sites += 1
            continue
        gene_counts = X[:, idx]
        gene_site_ids = site_ids[idx].tolist()
        for g_a, g_b in pairs:
            row = _composition_one_gene(
                gene_counts=gene_counts,
                mask_a=masks[g_a], mask_b=masks[g_b],
                method=method_resolved,
                min_reads=min_reads,
                top_k_sites=top_k_sites,
                site_ids=gene_site_ids,
            )
            if row is None:
                n_skipped_untestable += 1
                continue
            row["gene_id"] = gene
            row["group_a"] = g_a
            row["group_b"] = g_b
            rows.append(row)

    df = pd.DataFrame(
        rows, columns=_ID_COLUMNS + [c for c in _VALUE_COLUMNS if c != "p_adj"],
    )
    df = apply_bh_per_pair(df, p_col="p_value")
    df = df[_ID_COLUMNS + _VALUE_COLUMNS].set_index(_ID_COLUMNS)

    write_uns_payload(
        mod,
        key_added,
        params={
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "layer": layer,
            "min_reads": min_reads,
            "min_sites_per_gene": min_sites_per_gene,
            "top_k_sites": top_k_sites,
            "allow_fractional_counts": allow_fractional_counts,
        },
        tables={"results": df},
        source_modality=modality,
        feature_axis="gene",
        summary={
            "n_comparisons": int(len(df)),
            "n_genes_tested": int(df.index.get_level_values("gene_id").nunique()),
            "n_skipped_min_sites": int(n_skipped_min_sites),
            "n_skipped_untestable": int(n_skipped_untestable),
        },
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Per-gene scoring
# ---------------------------------------------------------------------------


def _composition_one_gene(
    *,
    gene_counts: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    method: str,
    min_reads: int,
    top_k_sites: int,
    site_ids: list[str],
) -> Optional[dict]:
    """Run the chosen test for one gene's (cells × sites) submatrix.

    Returns ``None`` when the gene is untestable for this pair — either
    side below ``min_reads``, or the test kernel found the contingency
    table degenerate. The caller drops the row and counts the skip.
    """
    counts_a = gene_counts[mask_a].sum(axis=0)
    counts_b = gene_counts[mask_b].sum(axis=0)
    n_a = float(counts_a.sum())
    n_b = float(counts_b.sum())
    if n_a < min_reads or n_b < min_reads:
        return None

    if method == "fisher":
        # DIE's top-K + "other" collapse, then repack to "site" naming.
        res = _die_one_gene(
            a_per_iso=counts_a,
            b_per_iso=counts_b,
            tx_subset_ids=site_ids,
            top_k_isoforms=top_k_sites,
            method="fisher",
        )
        if res is None:
            return None
        return {
            "statistic": res["statistic"],
            "p_value": res["p_value"],
            "delta_pi": res["delta_pi"],
            "top_site_id": res["top_isoform_id"],
            "n_sites_tested": res["n_isoforms_tested"],
            "n_reads_a": n_a,
            "n_reads_b": n_b,
            "test_used": res["test_used"],
        }

    kernel = _dtu_chi2 if method == "chi2" else _dtu_dirichlet_multinomial
    res = kernel(gene_counts, mask_a, mask_b)
    if res is None:
        return None
    # Both kernels only return non-None when each group has reads, so
    # n_a / n_b are strictly positive here.
    delta = counts_b / n_b - counts_a / n_a
    return {
        "statistic": res["statistic"],
        "p_value": res["p_value"],
        "delta_pi": res["effect_size"],
        "top_site_id": site_ids[int(np.abs(delta).argmax())],
        "n_sites_tested": int(gene_counts.shape[1]),
        "n_reads_a": n_a,
        "n_reads_b": n_b,
        "test_used": method,
    }
