"""Topology / shape utilities for transcript-level state.

These pure-numpy/pandas helpers don't fit naturally into a statistical
test category, but they get reused everywhere coordination tools touch
transcript composition:

- :func:`dominant_tx_per_gene` — pool-and-argmax to pick the
  globally most-abundant transcript per gene, with a top-vs-second
  margin column that ranks genes by how "decided" their dominant
  choice is.
- :func:`dominant_fraction_matrix` — cells × genes matrix of the
  per-cell dominant-tx fraction. NaN where per-cell gene total is
  below ``min_total_count``. Used transiently by
  :func:`tl.coordinated_splicing` and :func:`tl.differential_coordination`.
- :func:`isoform_entropy_per_cell_gene` — Shannon entropy of the
  per-(cell, gene) isoform proportion vector, NaN where coverage
  insufficient. Used by :func:`pp.isoform_state(entropy_layer_added=...)`.
- :func:`jsd_squared` — Jensen-Shannon divergence², a pre-built shape
  for :func:`tl.switch(method='jsd_chi2')`.
- :func:`is_dominant_switched` — switch indicator + per-side dominant
  ids, again for the JSD-χ² switch path.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData


__all__ = [
    "dominant_tx_per_gene",
    "dominant_fraction_matrix",
    "isoform_entropy_per_cell_gene",
    "jsd_squared",
    "is_dominant_switched",
]


def _get_layer(adata: AnnData, layer: Optional[str]) -> np.ndarray:
    """Pull a 2D float array from ``adata.X`` (layer=None) or layer."""
    X = adata.X if layer is None else adata.layers[layer]
    if sp.issparse(X):
        return np.asarray(X.todense(), dtype=np.float64)
    return np.asarray(X, dtype=np.float64)


def dominant_tx_per_gene(
    tx_ad: AnnData,
    *,
    counts_layer: Optional[str],
    gene_groups: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Pick the globally most-abundant transcript per gene.

    Returns
    -------
    pandas.DataFrame
        Indexed by gene_id with columns::

            dominant_tx_id   the var_name of the chosen transcript
            dominant_tx_pos  position within the gene's transcript list
                             (0-based)
            pooled_count     pooled count of the dominant transcript
            pooled_total     pooled count across all transcripts of the gene
            pooled_margin    (top1 - top2) / pooled_total
            n_isoforms       number of annotated transcripts in the gene
    """
    X = _get_layer(tx_ad, counts_layer)
    var_names = tx_ad.var_names.to_numpy()
    rows = []
    for gene_id, idx in gene_groups.items():
        sub = X[:, idx]
        pooled = sub.sum(axis=0)
        if len(pooled) == 0:
            continue
        total = float(pooled.sum())
        dom_pos = int(np.argmax(pooled))
        if len(pooled) >= 2:
            sorted_desc = np.sort(pooled)[::-1]
            margin = float((sorted_desc[0] - sorted_desc[1]) / max(total, 1.0))
        else:
            margin = 1.0 if total > 0 else 0.0
        rows.append({
            "gene_id": gene_id,
            "dominant_tx_id": str(var_names[idx[dom_pos]]),
            "dominant_tx_pos": dom_pos,
            "pooled_count": float(pooled[dom_pos]),
            "pooled_total": total,
            "pooled_margin": margin,
            "n_isoforms": int(len(idx)),
        })
    if not rows:
        return pd.DataFrame(
            columns=[
                "dominant_tx_id", "dominant_tx_pos", "pooled_count",
                "pooled_total", "pooled_margin", "n_isoforms",
            ]
        )
    return pd.DataFrame(rows).set_index("gene_id")


def dominant_fraction_matrix(
    tx_ad: AnnData,
    *,
    counts_layer: Optional[str],
    gene_groups: dict[str, np.ndarray],
    dominant_tx: pd.DataFrame,
    min_total_count: int = 3,
    genes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Per-cell dominant-tx fraction for each gene.

    ``min_total_count`` is the per-(cell, gene) count threshold below
    which the cell receives NaN for that gene. ``genes`` restricts the
    output to a subset of gene_ids (in the order given).
    """
    X = _get_layer(tx_ad, counts_layer)
    cell_names = tx_ad.obs_names.to_numpy()
    if genes is None:
        genes = list(dominant_tx.index)
    n_cells = len(cell_names)
    out = np.full((n_cells, len(genes)), np.nan, dtype=np.float64)
    for col, gene_id in enumerate(genes):
        if gene_id not in gene_groups or gene_id not in dominant_tx.index:
            continue
        idx = gene_groups[gene_id]
        dom_pos = int(dominant_tx.loc[gene_id, "dominant_tx_pos"])
        sub = X[:, idx]
        totals = sub.sum(axis=1)
        mask = totals >= min_total_count
        out[mask, col] = sub[mask, dom_pos] / totals[mask]
    return pd.DataFrame(out, index=cell_names, columns=list(genes))


def isoform_entropy_per_cell_gene(
    tx_ad: AnnData,
    *,
    counts_layer: Optional[str],
    gene_groups: dict[str, np.ndarray],
    min_total_count: int = 3,
    genes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Shannon entropy of isoform usage per (cell, gene).

    H(c, g) = − Σ_t p_{c,g,t} · log p_{c,g,t}

    where ``p_{c,g,t}`` is the within-gene proportion. NaN where
    per-(cell, gene) total < ``min_total_count``.
    """
    X = _get_layer(tx_ad, counts_layer)
    cell_names = tx_ad.obs_names.to_numpy()
    if genes is None:
        genes = list(gene_groups.keys())
    n_cells = len(cell_names)
    out = np.full((n_cells, len(genes)), np.nan, dtype=np.float64)
    for col, gene_id in enumerate(genes):
        idx = gene_groups.get(gene_id)
        if idx is None:
            continue
        sub = X[:, idx]
        totals = sub.sum(axis=1)
        mask = totals >= min_total_count
        p = np.zeros_like(sub[mask], dtype=np.float64)
        p[:] = sub[mask] / totals[mask, np.newaxis]
        # H = -sum p log p; treat 0*log0 = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.where(p > 0, np.log(p), 0.0)
            entropy = -np.sum(p * logp, axis=1)
        out[mask, col] = entropy
    return pd.DataFrame(out, index=cell_names, columns=list(genes))


def jsd_squared(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence squared (in nats).

    Both ``p`` and ``q`` must be 1-D and sum to ~1 (validated to within
    1e-6). Returns the JSD value itself, which equals the squared
    Jensen-Shannon distance — the convention used by
    :mod:`scipy.spatial.distance.jensenshannon`.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.ndim != 1 or q.ndim != 1:
        raise ValueError(f"jsd_squared: expected 1-D inputs; got {p.shape}, {q.shape}.")
    if abs(p.sum() - 1.0) > 1e-6 or abs(q.sum() - 1.0) > 1e-6:
        raise ValueError(
            "jsd_squared: inputs must each sum to 1 (within 1e-6). Normalize first."
        )
    eps = 1e-12
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    # KL(p||m) and KL(q||m) — natural log so output is in nats.
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    return 0.5 * (kl_pm + kl_qm)


def is_dominant_switched(p_a: np.ndarray, p_b: np.ndarray) -> tuple[bool, int, int]:
    """Switch indicator + per-side dominant indices."""
    a = int(np.argmax(p_a))
    b = int(np.argmax(p_b))
    return a != b, a, b
