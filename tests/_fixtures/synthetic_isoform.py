"""Synthetic single-cell isoform fixtures (test-only).

Three-class Dirichlet-Multinomial isoform simulator with known ground
truth:

1. **deterministic** — Dirichlet-Multinomial with cell-type-specific α,
   producing different dominant isoforms per cluster.
2. **stochastic** — Multinomial with a single global probability vector
   across all cells.
3. **coordinated** — deterministic + a shared latent variable per cell
   that couples isoform choices across designated gene pairs.

The output ``AnnData`` uses ``Gene..ENST`` feature names and writes
the ground truth into ``.uns["ground_truth"]``. A LongData wrapper
lives in :mod:`tests._fixtures.synthetic_longdata`.
"""

from __future__ import annotations

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

__all__ = [
    "get_ground_truth",
    "simulate_confounded_data",
    "simulate_sc_isoform_data",
]


def _random_isoform_probs(rng: np.random.Generator, K: int) -> np.ndarray:
    return rng.dirichlet(np.ones(K))


def _dirichlet_multinomial_sample(
    rng: np.random.Generator, alpha: np.ndarray, n: int
) -> np.ndarray:
    p = rng.dirichlet(alpha)
    return rng.multinomial(n, p)


def _assign_cell_types(n_cells, cell_type_names, rng):
    """Assign cells to types with mildly unequal proportions."""
    n_types = len(cell_type_names)
    raw = rng.dirichlet(np.ones(n_types) * 3)
    sizes = np.round(raw * n_cells).astype(int)
    sizes[0] += n_cells - sizes.sum()
    labels = np.concatenate(
        [np.full(s, name) for name, s in zip(cell_type_names, sizes, strict=False)]
    )
    return labels, sizes


def simulate_sc_isoform_data(
    n_cells: int = 2000,
    n_cell_types: int = 4,
    n_genes: int = 100,
    frac_deterministic: float = 0.30,
    frac_stochastic: float = 0.50,
    frac_coordinated: float = 0.20,
    min_isoforms: int = 2,
    max_isoforms: int = 5,
    count_mean: float = 12.0,
    count_dispersion: float = 3.0,
    dm_concentration: float = 0.5,
    coordination_strength: float = 0.7,
    n_coordination_pairs: int | None = None,
    cell_type_names: list[str] | None = None,
    seed: int = 42,
) -> anndata.AnnData:
    """Generate a synthetic SC isoform AnnData with known ground truth.

    ``X`` is sparse CSR, cells on rows, isoforms on columns.
    ``var_names`` follow ``Gene{i}..ENST{i}_{m}``.

    Returns
    -------
    anndata.AnnData
        ``.obs["cell_type"]`` — cell-type labels.
        ``.var["gene"]`` / ``.var["isoform"]`` — IDs.
        ``.uns["ground_truth"]`` — dict with ``gene_classification``,
        ``coordination_pairs``, per-gene DM α, etc.
    """
    if abs(frac_deterministic + frac_stochastic + frac_coordinated - 1.0) >= 1e-6:
        msg = "frac_deterministic + frac_stochastic + frac_coordinated must sum to 1."
        raise ValueError(
            msg
        )

    rng = np.random.default_rng(seed)

    if cell_type_names is None:
        _default = [
            "T-cell", "Monocyte", "B-cell", "NK", "DC",
            "Macrophage", "Plasma", "pDC",
        ]
        cell_type_names = _default[:n_cell_types]
    else:
        n_cell_types = len(cell_type_names)

    cell_labels, type_sizes = _assign_cell_types(n_cells, cell_type_names, rng)
    cell_type_idx = np.zeros(n_cells, dtype=int)
    offset = 0
    for t, s in enumerate(type_sizes):
        cell_type_idx[offset:offset + s] = t
        offset += s

    n_det = round(n_genes * frac_deterministic)
    n_sto = round(n_genes * frac_stochastic)
    n_coord = n_genes - n_det - n_sto
    gene_classes = (
        ["deterministic"] * n_det
        + ["stochastic"] * n_sto
        + ["coordinated"] * n_coord
    )

    n_iso_per_gene = rng.integers(min_isoforms, max_isoforms + 1, size=n_genes)
    gene_names = [f"Gene{i}" for i in range(n_genes)]
    isoform_names: list[str] = []
    gene_for_isoform: list[str] = []
    gene_to_iso_range: dict[int, tuple[int, int]] = {}
    col = 0
    for g in range(n_genes):
        K = int(n_iso_per_gene[g])
        gene_to_iso_range[g] = (col, col + K)
        for m in range(K):
            isoform_names.append(f"Gene{g}..ENST000{g}_{m}")
            gene_for_isoform.append(gene_names[g])
        col += K

    counts = np.zeros((n_cells, col), dtype=np.int32)

    gt_alpha: dict[int, list[np.ndarray]] = {}
    gt_global_p: dict[int, np.ndarray] = {}
    gt_coord_pairs: list[tuple[int, int]] = []

    for g in range(n_det):
        K = int(n_iso_per_gene[g])
        s, e = gene_to_iso_range[g]
        alphas = []
        for t in range(n_cell_types):
            base = _random_isoform_probs(rng, K)
            dominant = (t + g) % K
            base[dominant] += 2.0
            base /= base.sum()
            alpha = np.clip(base * dm_concentration, 0.01, None)
            alphas.append(alpha)
        gt_alpha[g] = alphas
        for c in range(n_cells):
            n_umi = max(int(rng.negative_binomial(
                count_dispersion,
                count_dispersion / (count_dispersion + count_mean),
            )), 1)
            counts[c, s:e] = _dirichlet_multinomial_sample(
                rng, alphas[cell_type_idx[c]], n_umi
            )

    for g_off in range(n_sto):
        g = n_det + g_off
        K = int(n_iso_per_gene[g])
        s, e = gene_to_iso_range[g]
        p = _random_isoform_probs(rng, K)
        gt_global_p[g] = p
        for c in range(n_cells):
            n_umi = max(int(rng.negative_binomial(
                count_dispersion,
                count_dispersion / (count_dispersion + count_mean),
            )), 1)
            counts[c, s:e] = rng.multinomial(n_umi, p)

    coord_indices = list(range(n_det + n_sto, n_genes))
    if n_coordination_pairs is None:
        n_coordination_pairs = max(1, n_coord // 2)
    for p_idx in range(min(n_coordination_pairs, n_coord // 2)):
        gi = coord_indices[2 * p_idx]
        gj = coord_indices[2 * p_idx + 1]
        gt_coord_pairs.append((gi, gj))
    latent = rng.normal(0.0, 1.0, size=n_cells)

    for g_off in range(n_coord):
        g = n_det + n_sto + g_off
        K = int(n_iso_per_gene[g])
        s, e = gene_to_iso_range[g]
        alphas = []
        for t in range(n_cell_types):
            base = _random_isoform_probs(rng, K)
            dominant = (t + g) % K
            base[dominant] += 1.5
            base /= base.sum()
            alpha = np.clip(base * dm_concentration * 1.5, 0.01, None)
            alphas.append(alpha)
        gt_alpha[g] = alphas
        direction = np.zeros(K)
        direction[0] = 1.0
        if K > 1:
            direction[1] = -1.0
        direction *= coordination_strength
        for c in range(n_cells):
            n_umi = max(int(rng.negative_binomial(
                count_dispersion,
                count_dispersion / (count_dispersion + count_mean),
            )), 1)
            alpha_mod = np.clip(
                alphas[cell_type_idx[c]] + direction * latent[c], 0.01, None
            )
            counts[c, s:e] = _dirichlet_multinomial_sample(rng, alpha_mod, n_umi)

    X = sparse.csr_matrix(counts)
    obs = pd.DataFrame(
        {"cell_type": cell_labels},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"gene": gene_for_isoform, "isoform": isoform_names},
        index=isoform_names,
    )
    adata = anndata.AnnData(X=X, obs=obs, var=var)

    gene_classification = pd.DataFrame(
        {
            "gene": gene_names,
            "classification": gene_classes,
            "n_isoforms": n_iso_per_gene.tolist(),
        }
    ).set_index("gene")
    coord_pair_names = [(gene_names[i], gene_names[j]) for i, j in gt_coord_pairs]

    adata.uns["ground_truth"] = {
        "gene_classification": gene_classification,
        "coordination_pairs": coord_pair_names,
        "cell_type_sizes": dict(zip(cell_type_names, type_sizes.tolist(), strict=False)),
        "dm_alpha_per_type": {
            gene_names[g]: [a.tolist() for a in al] for g, al in gt_alpha.items()
        },
        "stochastic_global_p": {
            gene_names[g]: p.tolist() for g, p in gt_global_p.items()
        },
        "n_genes": n_genes,
        "n_cell_types": n_cell_types,
        "seed": seed,
    }
    return adata


def simulate_confounded_data(
    n_cells: int = 2000,
    n_cell_types: int = 4,
    n_genes: int = 40,
    min_isoforms: int = 2,
    max_isoforms: int = 5,
    count_mean: float = 12.0,
    count_dispersion: float = 3.0,
    dm_concentration: float = 0.5,
    cell_type_names: list[str] | None = None,
    seed: int = 42,
) -> anndata.AnnData:
    """All-deterministic, zero-coordination data for FPR benchmarking.

    Any pairwise correlation in this dataset is driven by cell-type
    composition, not by biological coordination. A well-calibrated
    coordination test should find zero or near-zero significant pairs.
    """
    rng = np.random.default_rng(seed)
    if cell_type_names is None:
        _default = [
            "T-cell", "Monocyte", "B-cell", "NK", "DC",
            "Macrophage", "Plasma", "pDC",
        ]
        cell_type_names = _default[:n_cell_types]
    else:
        n_cell_types = len(cell_type_names)

    cell_labels, type_sizes = _assign_cell_types(n_cells, cell_type_names, rng)
    cell_type_idx = np.zeros(n_cells, dtype=int)
    offset = 0
    for t, s in enumerate(type_sizes):
        cell_type_idx[offset:offset + s] = t
        offset += s

    n_iso_per_gene = rng.integers(min_isoforms, max_isoforms + 1, size=n_genes)
    gene_names = [f"Gene{i}" for i in range(n_genes)]
    isoform_names: list[str] = []
    gene_for_isoform: list[str] = []
    gene_to_iso_range: dict[int, tuple[int, int]] = {}
    col = 0
    for g in range(n_genes):
        K = int(n_iso_per_gene[g])
        gene_to_iso_range[g] = (col, col + K)
        for m in range(K):
            isoform_names.append(f"Gene{g}..ENST000{g}_{m}")
            gene_for_isoform.append(gene_names[g])
        col += K
    counts = np.zeros((n_cells, col), dtype=np.int32)

    gt_alpha: dict[int, list[np.ndarray]] = {}
    for g in range(n_genes):
        K = int(n_iso_per_gene[g])
        s, e = gene_to_iso_range[g]
        alphas = []
        for t in range(n_cell_types):
            base = _random_isoform_probs(rng, K)
            dominant = (t + g) % K
            base[dominant] += 2.0
            base /= base.sum()
            alpha = np.clip(base * dm_concentration, 0.01, None)
            alphas.append(alpha)
        gt_alpha[g] = alphas
        for c in range(n_cells):
            n_umi = max(int(rng.negative_binomial(
                count_dispersion,
                count_dispersion / (count_dispersion + count_mean),
            )), 1)
            counts[c, s:e] = _dirichlet_multinomial_sample(
                rng, alphas[cell_type_idx[c]], n_umi
            )

    X = sparse.csr_matrix(counts)
    obs = pd.DataFrame(
        {"cell_type": cell_labels},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"gene": gene_for_isoform, "isoform": isoform_names},
        index=isoform_names,
    )
    adata = anndata.AnnData(X=X, obs=obs, var=var)
    gene_classification = pd.DataFrame(
        {
            "gene": gene_names,
            "classification": ["deterministic"] * n_genes,
            "n_isoforms": n_iso_per_gene.tolist(),
        }
    ).set_index("gene")
    adata.uns["ground_truth"] = {
        "gene_classification": gene_classification,
        "coordination_pairs": [],
        "cell_type_sizes": dict(zip(cell_type_names, type_sizes.tolist(), strict=False)),
        "dm_alpha_per_type": {
            gene_names[g]: [a.tolist() for a in al] for g, al in gt_alpha.items()
        },
        "confound_only": True,
        "n_genes": n_genes,
        "n_cell_types": n_cell_types,
        "seed": seed,
    }
    return adata


def get_ground_truth(adata: anndata.AnnData) -> dict:
    """Return the ``uns["ground_truth"]`` dict, raising on a non-simulated input."""
    if "ground_truth" not in adata.uns:
        msg = (
            "No ground truth in adata.uns. This fixture works only on objects "
            "returned by simulate_sc_isoform_data / simulate_confounded_data."
        )
        raise KeyError(
            msg
        )
    return adata.uns["ground_truth"]
