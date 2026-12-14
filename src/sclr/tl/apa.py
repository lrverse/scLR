"""Differential APA, alternative TSS, and alternative TES usage.

:func:`apa_test`, :func:`alt_tss_test`, and :func:`alt_tes_test` run the
same compositional test as :func:`sclr.tl.dtu` (χ² on pooled counts or
the Dirichlet-multinomial LRT) on their own modality.
"""

from __future__ import annotations

from typing import Literal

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
from sclr._stats._usage import group_sum_matrix
from sclr.pp._mudata_utils import safe_copy
from sclr.tl.dtu import _chi2_vectorized_pairs, _dtu_dirichlet_multinomial

__all__ = ["alt_tes_test", "alt_tss_test", "apa_test"]

CompositionMethod = Literal["chi2", "dirichlet_multinomial"]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "statistic", "p_value", "p_adj", "delta_pi", "top_site_id",
    "n_sites_tested", "n_reads_a", "n_reads_b",
]
_RESULT_DTYPES: dict[str, str] = {
    "statistic": "float64",
    "p_value": "float64",
    "p_adj": "float64",
    "delta_pi": "float64",
    "top_site_id": "object",
    "n_sites_tested": "int64",
    "n_reads_a": "float64",
    "n_reads_b": "float64",
}


def _empty_apa_frame() -> pd.DataFrame:
    data = {c: pd.Series(dtype=_RESULT_DTYPES[c]) for c in _RESULT_COLS}
    idx = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=object) for _ in _INDEX_COLS], names=_INDEX_COLS,
    )
    return pd.DataFrame(data, index=idx)[_RESULT_COLS]


def _composition_test(  # noqa: PLR0913
    ldata: LongData,
    groupby: str,
    *,
    modality: str,
    method: CompositionMethod,
    reference: str | None,
    layer: str | None,
    min_reads: int,
    min_sites_per_gene: int,
    allow_fractional_counts: bool,
    key_added: str,
    copy: bool,
) -> LongData | None:
    if method not in ("chi2", "dirichlet_multinomial"):
        msg = f"method={method!r}; expected 'chi2' or 'dirichlet_multinomial'"
        raise ValueError(msg)
    if min_reads < 0:
        msg = f"min_reads must be >= 0; got {min_reads!r}"
        raise ValueError(msg)
    if min_sites_per_gene < 2:
        msg = f"min_sites_per_gene must be >= 2; got {min_sites_per_gene!r}"
        raise ValueError(msg)

    mod = ldata.require(modality)
    groups = resolve_group_labels(ldata, groupby, modality=modality)
    group_labels = sorted(pd.unique(groups).tolist())
    pairs = resolve_group_pairs(group_labels, reference=reference)
    gene_groups = resolve_gene_groups(mod)

    X = resolve_counts_matrix(
        mod, layer, require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts, sparse=True,
    )
    group_sums = group_sum_matrix(X, groups, group_labels)
    g_pos = {g: i for i, g in enumerate(group_labels)}
    site_ids = mod.var_names.to_numpy()

    X_csc = X.tocsc() if method == "dirichlet_multinomial" else None
    masks = (
        {label: groups == label for label in group_labels}
        if method == "dirichlet_multinomial" else None
    )

    gene_items = [(g, idx) for g, idx in gene_groups.items() if len(idx) >= min_sites_per_gene]
    if method == "chi2":
        raw_chi2 = _chi2_vectorized_pairs(
            group_sums, g_pos, gene_items, pairs, min_reads=float(min_reads),
        )
        if not raw_chi2.empty:
            raw_chi2["delta_pi"] = raw_chi2["effect_size"]
            raw_chi2["top_site_id"] = site_ids[raw_chi2["top_col"].to_numpy()].astype(str)
            raw_chi2["n_sites_tested"] = raw_chi2["n_active"]
            df = apply_bh_per_pair(raw_chi2, p_col="p_value").set_index(_INDEX_COLS)[_RESULT_COLS]
        else:
            df = _empty_apa_frame()
        rows = None
    else:
        rows: list[dict] = []
        for gene, idx in gene_items:
            eligible_pairs = [
                (g_a, g_b, float(group_sums[g_pos[g_a], idx].sum()), float(group_sums[g_pos[g_b], idx].sum()))
                for g_a, g_b in pairs
                if float(group_sums[g_pos[g_a], idx].sum()) >= min_reads
                and float(group_sums[g_pos[g_b], idx].sum()) >= min_reads
            ]
            if not eligible_pairs:
                continue
            sub = X_csc[:, idx]
            nz_rows = np.unique(sub.indices)
            if nz_rows.size == 0:
                continue
            gene_counts = sub[nz_rows].toarray().astype(np.float64, copy=False)
            for g_a, g_b, n_a, n_b in eligible_pairs:
                res = _dtu_dirichlet_multinomial(
                    gene_counts, masks[g_a][nz_rows], masks[g_b][nz_rows],
                    min_reads=min_reads, compute_per_feature_p=False,
                )
                if res is None:
                    continue
                rows.append({
                    "gene_id": gene, "group_a": g_a, "group_b": g_b,
                    "statistic": res["statistic"],
                    "p_value": res["p_value"],
                    "delta_pi": res["effect_size"],
                    "top_site_id": str(site_ids[idx[res["top_idx"]]]),
                    "n_sites_tested": int(res["n_active"]),
                    "n_reads_a": n_a,
                    "n_reads_b": n_b,
                })
        if rows:
            df = apply_bh_per_pair(pd.DataFrame(rows), p_col="p_value").set_index(_INDEX_COLS)[_RESULT_COLS]
        else:
            df = _empty_apa_frame()

    if copy:
        ldata = safe_copy(ldata)
        mod = ldata.require(modality)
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
            "allow_fractional_counts": allow_fractional_counts,
        },
        tables={"results": df},
    )
    return ldata if copy else None


def apa_test(
    ldata: LongData,
    groupby: str,
    *,
    method: CompositionMethod = "chi2",
    reference: str | None = None,
    layer: str | None = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    allow_fractional_counts: bool = False,
    key_added: str = "apa_test",
    copy: bool = False,
) -> LongData | None:
    """Test each gene for differential polyadenylation site usage.

    Parameters
    ----------
    ldata
        Container with ``mod['apa']`` (from :func:`sclr.bam.quantify_apa`
        or a SCALPEL reader, bearing ``var['gene_id']``).
    groupby
        Column of ``ldata.mod['gene'].obs`` with the cell group labels.
    method
        ``"chi2"`` (pooled counts) or ``"dirichlet_multinomial"`` (SCOTCH
        cell-level over-dispersed LRT).
    reference
        Test ``(reference, g)`` for every other group ``g``; ``None``
        tests every unordered pair.
    layer
        APA count layer; ``None`` reads ``.X``.
    min_reads
        Minimum total reads a gene needs in *each* group of a pair.
    min_sites_per_gene
        Minimum annotated sites a gene needs to be tested (``>= 2``).
    allow_fractional_counts
        Accept fractional counts (see :func:`sclr.tl.dtu`).
    key_added
        Key under ``ldata.mod['apa'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['apa'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH per pair), ``delta_pi``
    (largest signed Δπ = π_b − π_a), ``top_site_id``,
    ``n_sites_tested``, ``n_reads_a`` and ``n_reads_b``.
    """
    return _composition_test(
        ldata, groupby, modality="apa", method=method, reference=reference,
        layer=layer, min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        allow_fractional_counts=allow_fractional_counts, key_added=key_added,
        copy=copy,
    )


def alt_tss_test(
    ldata: LongData,
    groupby: str,
    *,
    method: CompositionMethod = "chi2",
    reference: str | None = None,
    layer: str | None = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    allow_fractional_counts: bool = False,
    key_added: str = "alt_tss",
    copy: bool = False,
) -> LongData | None:
    """Test each gene for differential transcription start site (TSS) usage.

    Same model, parameters and output layout as :func:`apa_test`, run on
    ``mod['tss']`` (from :func:`sclr.bam.quantify_tss_tes`) and written to
    ``ldata.mod['tss'].uns[key_added]``.
    """
    return _composition_test(
        ldata, groupby, modality="tss", method=method, reference=reference,
        layer=layer, min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        allow_fractional_counts=allow_fractional_counts, key_added=key_added,
        copy=copy,
    )


def alt_tes_test(
    ldata: LongData,
    groupby: str,
    *,
    method: CompositionMethod = "chi2",
    reference: str | None = None,
    layer: str | None = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    allow_fractional_counts: bool = False,
    key_added: str = "alt_tes",
    copy: bool = False,
) -> LongData | None:
    """Test each gene for differential transcription end site (TES) usage.

    Same model, parameters and output layout as :func:`apa_test`, run on
    ``mod['tes']`` (from :func:`sclr.bam.quantify_tss_tes`) and written to
    ``ldata.mod['tes'].uns[key_added]``.
    """
    return _composition_test(
        ldata, groupby, modality="tes", method=method, reference=reference,
        layer=layer, min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        allow_fractional_counts=allow_fractional_counts, key_added=key_added,
        copy=copy,
    )
