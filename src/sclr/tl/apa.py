"""Differential site usage on the ``apa``, ``tss`` and ``tes`` modalities.

All three modalities carry a count matrix plus ``var['gene_id']``, so
:func:`apa_test`, :func:`alt_tss_test` and :func:`alt_tes_test` run the
same per-gene compositional test as :func:`sclr.tl.dtu` (χ² on pooled
counts or the Dirichlet-multinomial LRT) on their own modality.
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
from sclr.tl.dtu import _chi2_from_totals, _dtu_dirichlet_multinomial

__all__ = ["alt_tes_test", "alt_tss_test", "apa_test"]


CompositionMethod = Literal["chi2", "dirichlet_multinomial"]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "statistic", "p_value", "p_adj", "delta_pi", "top_site_id",
    "n_sites_tested", "n_reads_a", "n_reads_b",
]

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
    if copy:
        ldata = ldata.copy()
    if method not in ("chi2", "dirichlet_multinomial"):
        msg = f"method={method!r}; expected 'chi2' or 'dirichlet_multinomial'"
        raise ValueError(msg)
    mod = ldata.require(modality)
    X = resolve_counts_matrix(
        mod, layer, require_nonnegative_int=True,
        allow_fractional=allow_fractional_counts,
    )
    groups = resolve_group_labels(ldata, groupby, modality=modality)
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        msg = f"need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}"
        raise ValueError(msg)
    pairs = resolve_group_pairs(group_labels, reference=reference)
    masks = {label: groups == label for label in group_labels}
    site_ids = mod.var_names.to_numpy()

    rows: list[dict] = []
    for gene, idx in resolve_gene_groups(mod).items():
        if not gene or len(idx) < min_sites_per_gene:
            continue
        gene_counts = X[:, idx]
        for g_a, g_b in pairs:
            counts_a = gene_counts[masks[g_a]].sum(axis=0)
            counts_b = gene_counts[masks[g_b]].sum(axis=0)
            n_a, n_b = float(counts_a.sum()), float(counts_b.sum())
            if n_a < min_reads or n_b < min_reads:
                continue
            if method == "chi2":
                res = _chi2_from_totals(counts_a, counts_b)
            else:
                res = _dtu_dirichlet_multinomial(gene_counts, masks[g_a], masks[g_b])
            if res is None:
                continue
            delta = counts_b / n_b - counts_a / n_a
            rows.append({
                "gene_id": gene, "group_a": g_a, "group_b": g_b,
                "statistic": res["statistic"],
                "p_value": res["p_value"],
                "delta_pi": res["effect_size"],
                "top_site_id": site_ids[idx][int(np.abs(delta).argmax())],
                "n_sites_tested": len(idx),
                "n_reads_a": n_a,
                "n_reads_b": n_b,
            })

    df = pd.DataFrame(rows, columns=_INDEX_COLS + _RESULT_COLS)
    df = apply_bh_per_pair(df, p_col="p_value").set_index(_INDEX_COLS)[_RESULT_COLS]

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
    """Per-gene differential polyA-site usage between groups.

    Parameters
    ----------
    ldata
        Container with an ``apa`` modality carrying ``var['gene_id']``.
    groupby
        Cell-group column (``ldata.obs``, ``mod['apa'].obs`` or
        ``mod['gene'].obs``).
    method
        ``"chi2"`` on the (groups × sites) table of pooled counts, or
        ``"dirichlet_multinomial"`` (the SCOTCH DM LRT; defined on
        non-negative reals, so it accepts EM-fractional counts).
    reference
        Compare every other group against this one; ``None`` tests all
        unordered pairs.
    layer
        Layer holding counts; ``None`` reads ``.X``.
    min_reads
        Per-group read floor at the gene.
    min_sites_per_gene
        Skip genes with fewer registered sites.
    allow_fractional_counts
        Accept non-integer counts (EM output).
    key_added
        Key under ``ldata.mod['apa'].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod['apa'].uns[key_added]['tables']
    ['results']`` is indexed by ``(gene_id, group_a, group_b)`` with
    ``statistic``, ``p_value``, ``p_adj`` (BH within each pair),
    ``delta_pi`` (Δπ of the most-shifted site, positive = up in
    ``group_b``), ``top_site_id``, ``n_sites_tested``, ``n_reads_a`` and
    ``n_reads_b``. Untestable (gene, pair) combinations are absent.
    """
    return _composition_test(
        ldata, groupby, modality="apa", method=method, reference=reference,
        layer=layer, min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        allow_fractional_counts=allow_fractional_counts,
        key_added=key_added, copy=copy,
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
    """Per-gene differential transcription-start-site usage between groups.

    The test of :func:`apa_test` on the ``tss`` modality; see there for
    the parameters and the result columns. Writes
    ``ldata.mod['tss'].uns[key_added]``.
    """
    return _composition_test(
        ldata, groupby, modality="tss", method=method, reference=reference,
        layer=layer, min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        allow_fractional_counts=allow_fractional_counts,
        key_added=key_added, copy=copy,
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
    """Per-gene differential transcription-end-site usage between groups.

    The test of :func:`apa_test` on the ``tes`` modality; see there for
    the parameters and the result columns. Writes
    ``ldata.mod['tes'].uns[key_added]``.
    """
    return _composition_test(
        ldata, groupby, modality="tes", method=method, reference=reference,
        layer=layer, min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        allow_fractional_counts=allow_fractional_counts,
        key_added=key_added, copy=copy,
    )
