"""LongData wrappers around the synthetic isoform generator.

These helpers turn the single isoform-level matrix produced by
:mod:`tests._fixtures.synthetic_isoform` (``Gene..ENST`` feature names)
into a fully scLR-native :class:`LongData` with:

- ``mod["transcript"]`` — isoform counts; ``var["gene_id"]`` populated.
- ``mod["gene"]`` — aggregated gene-level counts (sum over transcripts).
- ``mod["gene_sr"]`` (optional) — noisy short-read companion matrix
  used by :func:`sclr.tl.rbp_association` tests.
- ``obs["cell_type"]`` mirrored on every modality.
- ``obs["condition"]`` two-level label (deterministic from cell_type)
  for differential tests.
"""

from __future__ import annotations

from typing import Optional

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr.core.longdata import LongData

from tests._fixtures.synthetic_isoform import simulate_sc_isoform_data


__all__ = ["build_longdata_from_simulator", "make_synthetic_longdata"]


def _aggregate_to_gene(
    tx_X: sp.spmatrix, tx_gene_ids: np.ndarray, gene_order: list[str]
) -> sp.csr_matrix:
    """Sum transcript columns per gene_id; preserve order=`gene_order`."""
    gene_to_pos = {g: i for i, g in enumerate(gene_order)}
    cols = np.asarray([gene_to_pos[g] for g in tx_gene_ids], dtype=np.int64)
    # Build a (n_tx, n_genes) selector — multiply tx_X by it.
    n_tx = len(tx_gene_ids)
    n_genes = len(gene_order)
    sel = sp.coo_matrix(
        (np.ones(n_tx, dtype=np.float32), (np.arange(n_tx), cols)),
        shape=(n_tx, n_genes),
    ).tocsr()
    return (tx_X @ sel).tocsr()


def _split_condition_from_cell_type(
    cell_types: np.ndarray, *, rng: np.random.Generator,
    n_groups: int = 2, group_labels: tuple[str, str] = ("A", "B"),
) -> np.ndarray:
    """Within each cell type, randomly split cells into `n_groups` conditions.

    The split is deterministic given the seed. Splitting *within*
    type guarantees a balanced 2x2 (cell_type × condition) design,
    which the differential_variability / differential_coordination
    tests rely on.
    """
    if n_groups != 2:
        raise NotImplementedError("n_groups != 2 not used by current tests.")
    out = np.empty(len(cell_types), dtype=object)
    for t in np.unique(cell_types):
        idx = np.where(cell_types == t)[0]
        shuffled = rng.permutation(idx)
        half = len(shuffled) // 2
        out[shuffled[:half]] = group_labels[0]
        out[shuffled[half:]] = group_labels[1]
    return out


def build_longdata_from_simulator(
    adata: anndata.AnnData,
    *,
    add_gene_sr: bool = True,
    add_condition: bool = True,
    condition_groups: tuple[str, str] = ("A", "B"),
    n_extra_gene_cols: int = 40,
    seed: int = 0,
) -> LongData:
    """Wrap a simulated isoform AnnData into a scLR :class:`LongData`.

    Parameters
    ----------
    adata
        Output of :func:`simulate_sc_isoform_data`. Must carry
        ``Gene..ENST`` feature names and ``obs["cell_type"]``.
    add_gene_sr
        If True, attach a paired short-read gene matrix with extra
        non-isoform genes (used as RBP candidates). Otherwise only the
        isoform-derived gene matrix is created.
    add_condition
        If True, write a deterministic two-level ``condition`` column to
        every modality's ``obs`` for differential tests.
    condition_groups
        Labels for the two conditions; default ``("A", "B")``.
    n_extra_gene_cols
        How many extra (non-isoform) gene columns to inject into ``gene_sr``
        so RBP association tests can find genes by symbol even when they
        do not appear among the simulated isoform parents.
    seed
        Seed for the condition split + gene_sr noise.

    Returns
    -------
    LongData
        Aligned ``gene`` (required), ``transcript`` (required), optional
        ``gene_sr``. ``catalog`` is **not** attached — the parity tests
        do not require GTF-derived metadata.
    """
    if "cell_type" not in adata.obs:
        raise ValueError("synthetic input lacks obs['cell_type'].")

    rng = np.random.default_rng(seed)
    cell_names = list(adata.obs_names)

    # ------------------------------------------------------------------
    # transcript modality (isoform-level, count-like)
    # ------------------------------------------------------------------
    tx_gene_ids = adata.var["gene"].astype(str).to_numpy()
    tx_var = pd.DataFrame(
        {
            "gene_id": tx_gene_ids,
            "principal": False,
            "biotype": "protein_coding",
            "length": rng.integers(500, 5000, size=adata.n_vars).astype(int),
            "cds_length": 0,
            "novel": False,
            "nmd": False,
            "id_base": adata.var_names.str.split(".").str[-1].to_numpy(),
        },
        index=adata.var_names.astype(str),
    )
    tx_X = adata.X
    if not sp.issparse(tx_X):
        tx_X = sp.csr_matrix(tx_X)
    tx_obs = pd.DataFrame(
        {"cell_type": adata.obs["cell_type"].to_numpy()},
        index=cell_names,
    )
    tx_ad = anndata.AnnData(X=tx_X.astype(np.float32), obs=tx_obs, var=tx_var)

    # ------------------------------------------------------------------
    # gene modality (sum of transcript counts per gene_id)
    # ------------------------------------------------------------------
    gene_order = list(pd.unique(tx_gene_ids))
    gene_X = _aggregate_to_gene(tx_X, tx_gene_ids, gene_order)
    gene_var = pd.DataFrame(
        {
            "gene_name": gene_order,
            "biotype": "protein_coding",
            "chrom": "chr1",
            "start": 0,
            "end": 0,
            "strand": "+",
        },
        index=gene_order,
    )
    gene_obs = pd.DataFrame(
        {"cell_type": adata.obs["cell_type"].to_numpy()},
        index=cell_names,
    )
    if add_condition:
        cond = _split_condition_from_cell_type(
            adata.obs["cell_type"].to_numpy(), rng=rng,
            group_labels=condition_groups,
        )
        gene_obs["condition"] = cond
        tx_ad.obs["condition"] = cond
    gene_ad = anndata.AnnData(X=gene_X.astype(np.float32), obs=gene_obs, var=gene_var)

    modalities = {"gene": gene_ad, "transcript": tx_ad}

    # ------------------------------------------------------------------
    # gene_sr modality (short-read paired companion; noisy)
    # ------------------------------------------------------------------
    if add_gene_sr:
        sr_extra = [f"RBP{i}" for i in range(n_extra_gene_cols)]
        sr_gene_names = list(gene_order) + sr_extra
        # Base: noisified copy of the gene matrix (mimics SR concordance)
        base = gene_X.toarray().astype(np.float32)
        sr_base = np.maximum(
            (base + rng.normal(0.0, 1.0, size=base.shape)).round(), 0.0
        ).astype(np.float32)
        # Extra cols: log-normal-ish expression weakly tied to cell type.
        n_cells = len(cell_names)
        sr_extra_X = np.maximum(
            rng.lognormal(mean=1.5, sigma=0.7, size=(n_cells, n_extra_gene_cols)),
            0.0,
        ).astype(np.float32)
        # Tie the first few extra genes ('RBP0', 'RBP1', ...) to coordination
        # modules: positive correlation with cell_type index parity.
        ct_idx = pd.Categorical(adata.obs["cell_type"]).codes.astype(np.float32)
        for k in range(min(4, n_extra_gene_cols)):
            sr_extra_X[:, k] += (k + 1) * ct_idx
        sr_X = sp.csr_matrix(np.hstack([sr_base, sr_extra_X]))
        sr_var = pd.DataFrame(
            {
                "gene_name": sr_gene_names,
                "biotype": "protein_coding",
                "chrom": "chr1",
                "start": 0,
                "end": 0,
                "strand": "+",
                "platform": "Illumina-test",
            },
            index=sr_gene_names,
        )
        sr_obs = gene_obs.copy()
        modalities["gene_sr"] = anndata.AnnData(X=sr_X, obs=sr_obs, var=sr_var)

    return LongData(modalities)


def make_synthetic_longdata(
    *,
    n_cells: int = 600,
    n_cell_types: int = 4,
    n_genes: int = 40,
    add_gene_sr: bool = True,
    add_condition: bool = True,
    seed: int = 42,
    **sim_kwargs,
) -> LongData:
    """One-call fixture: simulate + wrap.

    Small defaults (600 cells × 40 genes) keep unit-test wall time
    under a second; integration tests override to larger sizes.
    """
    adata = simulate_sc_isoform_data(
        n_cells=n_cells,
        n_cell_types=n_cell_types,
        n_genes=n_genes,
        seed=seed,
        **sim_kwargs,
    )
    return build_longdata_from_simulator(
        adata,
        add_gene_sr=add_gene_sr,
        add_condition=add_condition,
        seed=seed,
    )
