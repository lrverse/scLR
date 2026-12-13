"""Per-cell Shannon entropy of isoform usage, with an optional group test."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import mannwhitneyu

from sclr._resolvers import (
    resolve_gene_groups,
    resolve_group_pairs,
    write_uns_payload,
)
from sclr._stats._testing import bh_fdr
from sclr._stats._usage import isoform_entropy_per_cell_gene

__all__ = ["isoform_diversity"]


_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_RESULT_COLS = [
    "mean_entropy_a", "mean_entropy_b", "delta_entropy",
    "U_statistic", "p_value", "p_adj", "n_a", "n_b",
]


def isoform_diversity(
    ldata: LongData,
    *,
    layer: str | None = None,
    base: float = 2.0,
    min_tx_per_gene: int = 2,
    min_total_per_cell_gene: int = 1,
    groupby: str | None = None,
    reference: str | None = None,
    key_added: str = "isoform_diversity",
    copy: bool = False,
) -> LongData | None:
    """Per-(cell, gene) Shannon entropy of isoform usage.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality whose ``var['gene_id']``
        groups transcripts into genes.
    layer
        Transcript layer holding counts; ``None`` reads ``.X``.
    base
        Logarithm base (2 → bits).
    min_tx_per_gene
        Skip genes with fewer transcripts.
    min_total_per_cell_gene
        Per-(cell, gene) read total below which the entropy is NaN.
    groupby
        Column of ``ldata.mod['gene'].obs``; when given, a Mann-Whitney U
        test on the per-cell entropies is run per gene and group pair.
    reference
        Compare every other group against this one; ``None`` tests all
        unordered pairs.
    key_added
        Key under ``ldata.mod['gene'].uns`` for the group test.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. Writes ``ldata.mod['gene'].layers
    ['isoform_entropy']`` (cells × genes, float32, NaN where undefined)
    and ``ldata.mod['gene'].obs['isoform_entropy_mean']``. With
    ``groupby``, ``ldata.mod['gene'].uns[key_added]['tables']['results']``
    is indexed by ``(gene_id, group_a, group_b)`` with ``mean_entropy_a``,
    ``mean_entropy_b``, ``delta_entropy`` (b − a), ``U_statistic``,
    ``p_value``, ``p_adj`` (BH over all rows), ``n_a`` and ``n_b``.
    """
    if copy:
        ldata = ldata.copy()
    if base <= 0.0 or base == 1.0:
        msg = f"base={base!r}; must be > 0 and != 1"
        raise ValueError(msg)
    tx = ldata.require("transcript")
    gene = ldata.require("gene")
    groups = None
    pairs: list[tuple[str, str]] = []
    if groupby is not None:
        groups = gene.obs[groupby].astype(str).to_numpy()
        group_labels = sorted(pd.unique(groups).tolist())
        if len(group_labels) < 2:
            msg = f"need ≥2 groups in obs[{groupby!r}]; got {group_labels!r}"
            raise ValueError(msg)
        pairs = resolve_group_pairs(group_labels, reference=reference)

    gene_to_cols = {
        g: cols
        for g, cols in resolve_gene_groups(tx).items()
        if cols.size >= min_tx_per_gene and g in gene.var_names
    }
    entropy = isoform_entropy_per_cell_gene(
        tx, counts_layer=layer, gene_groups=gene_to_cols,
        min_total_count=min_total_per_cell_gene, genes=list(gene_to_cols),
    ) / math.log(base)
    entropy_layer = (
        entropy.reindex(columns=gene.var_names).to_numpy(dtype=np.float32)
    )
    gene.layers["isoform_entropy"] = entropy_layer
    gene.obs["isoform_entropy_mean"] = entropy.mean(axis=1, skipna=True).to_numpy(
        dtype=np.float32,
    )
    if groupby is None:
        return ldata if copy else None

    rows: list[dict] = []
    for g_a, g_b in pairs:
        ent_a = entropy[groups == g_a]
        ent_b = entropy[groups == g_b]
        for gene_id in gene_to_cols:
            a = ent_a[gene_id].dropna().to_numpy()
            b = ent_b[gene_id].dropna().to_numpy()
            if a.size < 2 or b.size < 2:
                continue
            res = mannwhitneyu(a, b, alternative="two-sided")
            rows.append({
                "gene_id": gene_id, "group_a": g_a, "group_b": g_b,
                "mean_entropy_a": float(a.mean()),
                "mean_entropy_b": float(b.mean()),
                "delta_entropy": float(b.mean() - a.mean()),
                "U_statistic": float(res.statistic),
                "p_value": float(res.pvalue),
                "n_a": int(a.size), "n_b": int(b.size),
            })
    df = pd.DataFrame(rows, columns=_INDEX_COLS + _RESULT_COLS)
    df["p_adj"] = bh_fdr(df["p_value"].to_numpy(dtype=np.float64))
    df = df.set_index(_INDEX_COLS)[_RESULT_COLS]

    write_uns_payload(
        gene,
        key_added,
        params={
            "layer": layer,
            "base": float(base),
            "min_tx_per_gene": int(min_tx_per_gene),
            "min_total_per_cell_gene": int(min_total_per_cell_gene),
            "groupby": groupby,
            "reference": reference,
        },
        tables={"results": df},
        summary={
            "n_genes_tested": int(df.index.get_level_values("gene_id").nunique()),
            "n_pairs_tested": len(df),
            "n_sig_at_fdr_0_05": int((df["p_adj"] < 0.05).sum()),
        },
    )
    return ldata if copy else None
