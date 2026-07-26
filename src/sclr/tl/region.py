"""Region / cell-type isoform reducers and marker tests.

Two functions:

  - :func:`celltype_isoform_matrix` — cell-type × isoform (× region)
    pseudobulk reducer. Supports two aggregators:

      - ``"sum"`` (default): plain row-sum of counts. Runs directly on a
        sparse ``.X`` (one-hot group matmul, no densification).
      - ``"mean_psi"``: per-cell PSI (within-gene proportion) →
        per-cell-type mean. NaN-safe (cells with zero gene counts are
        ignored from the mean).

    Output is a pandas DataFrame (groups × isoforms), indexed by the
    grouping key(s). With a ``region_key``, the index is a
    MultiIndex ``(celltype, region)``.

  - :func:`region_isoform_marker` — per-region isoform marker test.
    Delegates the heavy lifting to :func:`sclr.tl.die` (top-K + Fisher
    / χ²) and stores that function's result table unchanged. When
    ``restrict_to_celltype`` is supplied, the test runs WITHIN that
    cell-type only (the Joglekar/Tilgner is.hier=TRUE convention). When
    ``method`` is ``"wilcoxon"`` / ``"binom"`` it delegates to scanpy's
    rank_genes_groups on the transcript modality.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from lrdata import LongData
from sclr._resolvers import gene_modality


# ---------------------------------------------------------------------------
# celltype_isoform_matrix
# ---------------------------------------------------------------------------


def celltype_isoform_matrix(
    ldata: LongData,
    *,
    modality: str = "transcript",
    celltype_key: str = "cell_type",
    region_key: Optional[str] = None,
    agg: Literal["sum", "mean_psi"] = "sum",
    gene_id_col: str = "gene_id",
    layer: Optional[str] = None,
    key_added: str = "celltype_isoform_matrix",
    write: bool = True,
) -> pd.DataFrame:
    """Aggregate transcript counts (or PSI) per cell type (× region).

    Parameters
    ----------
    ldata
        :class:`LongData` with ``mod[modality]`` and
        ``ldata.mod["gene"].obs[celltype_key]``.
    modality
        Default ``"transcript"`` — but ``"apa"`` / ``"junction"`` /
        ``"editing"`` are all valid choices.
    celltype_key, region_key
        Grouping columns on ``ldata.mod["gene"].obs``. ``region_key=None``
        (default) groups by cell-type only; otherwise by
        ``(celltype, region)``.
    agg
        ``"sum"`` (default) — sum counts across cells in each group.
        ``"mean_psi"`` — per-cell within-gene proportion, then mean
        per group. Requires ``var[gene_id_col]`` (default ``"gene_id"``)
        on the modality.
    gene_id_col
        Var column carrying the gene ID — needed by ``"mean_psi"``.
    layer
        Layer to read counts from; ``None`` (default) reads ``.X``.
    key_added
        ``ldata.uns`` key used when ``write=True``.
    write
        Attach the result to ``ldata.uns[key_added]``. The DataFrame
        is always returned.

    Returns
    -------
    pandas.DataFrame
        Rows are cell-type (or ``(celltype, region)``) in order of first
        appearance; columns are the modality's ``var_names``. Values are
        float64 (counts in ``"sum"`` mode, mean within-gene proportion in
        ``"mean_psi"`` mode, NaN where no cell in the group expressed the
        parent gene).
    """
    if modality not in ldata.mod:
        raise ValueError(
            f"celltype_isoform_matrix: modality {modality!r} not in ldata.mod."
        )
    ad = ldata.mod[modality]
    gene_obs = gene_modality(ldata).obs
    for key in (celltype_key, region_key):
        if key is not None and key not in gene_obs.columns:
            raise ValueError(
                f"celltype_isoform_matrix: gene.obs has no column {key!r}."
            )
    if agg not in ("sum", "mean_psi"):
        raise ValueError(
            f"celltype_isoform_matrix: agg={agg!r}; expected 'sum' or 'mean_psi'."
        )
    if agg == "mean_psi" and gene_id_col not in ad.var.columns:
        raise ValueError(
            f"celltype_isoform_matrix: agg='mean_psi' needs "
            f"var[{gene_id_col!r}] on the modality."
        )
    if not ad.obs_names.equals(gene_modality(ldata).obs_names):
        raise ValueError(
            "celltype_isoform_matrix: obs_names of modality and gene "
            "disagree. Run pp.sync first."
        )

    if layer is None:
        X = ad.X
    else:
        if layer not in ad.layers:
            raise ValueError(
                f"celltype_isoform_matrix: layer {layer!r} not found."
            )
        X = ad.layers[layer]

    celltype = gene_obs[celltype_key].astype(str).to_numpy()
    if region_key is None:
        keys = pd.Index(celltype, name=celltype_key)
    else:
        keys = pd.MultiIndex.from_arrays(
            [celltype, gene_obs[region_key].astype(str).to_numpy()],
            names=[celltype_key, region_key],
        )
    index = keys.unique()
    codes = index.get_indexer(keys)

    if agg == "sum":
        # One-hot group selector: (n_groups × n_cells) @ (n_cells × n_features).
        # Keeps a sparse X sparse — no full densification.
        onehot = sp.csr_matrix(
            (np.ones(len(codes)), (codes, np.arange(len(codes)))),
            shape=(len(index), len(codes)),
        )
        out = onehot @ (X if sp.issparse(X) else np.asarray(X))
        out = out.toarray() if sp.issparse(out) else np.asarray(out)
        out = out.astype(np.float64, copy=False)
    else:
        out = _aggregate_mean_psi(
            X=_densify(X),
            gene_ids=ad.var[gene_id_col].astype(str).to_numpy(),
            codes=codes, n_groups=len(index),
        )

    result = pd.DataFrame(out, index=index, columns=ad.var_names)
    if write:
        ldata.uns[key_added] = result
    return result


def _densify(X) -> np.ndarray:
    return (X.toarray() if sp.issparse(X) else np.asarray(X)).astype(np.float64)


def _aggregate_mean_psi(
    *, X: np.ndarray, gene_ids: np.ndarray, codes: np.ndarray, n_groups: int,
) -> np.ndarray:
    """Per-cell within-gene proportions → per-group mean (NaN-skipped)."""
    by_gene: dict[str, list[int]] = {}
    for j, g in enumerate(gene_ids):
        by_gene.setdefault(g, []).append(j)
    prop = np.zeros_like(X)
    for cols in by_gene.values():
        block = X[:, cols]
        rsum = block.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            prop[:, cols] = np.where(rsum > 0, block / rsum, np.nan)
    out = np.empty((n_groups, X.shape[1]), dtype=np.float64)
    for i in range(n_groups):
        out[i] = np.nanmean(prop[codes == i], axis=0)
    return out


# ---------------------------------------------------------------------------
# region_isoform_marker
# ---------------------------------------------------------------------------


def region_isoform_marker(
    ldata: LongData,
    *,
    groupby: str = "region",
    modality: str = "transcript",
    method: Literal["die", "wilcoxon", "binom"] = "die",
    restrict_to_celltype: Optional[str] = None,
    celltype_key: Optional[str] = "cell_type",
    layer: Optional[str] = None,
    top_k_isoforms: int = 10,
    min_reads: int = 25,
    reference: Optional[str] = None,
    key_added: str = "region_isoform_marker",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-region isoform-marker test.

    Parameters
    ----------
    ldata
        Target container with a ``transcript`` modality.
    groupby
        Column on ``ldata.mod["gene"].obs`` carrying the region label.
    modality
        Default ``"transcript"``.
    method
        ``"die"`` (default) — delegates to :func:`sclr.tl.die`.
        ``"wilcoxon"`` / ``"binom"`` — delegates to scanpy's
        ``rank_genes_groups`` on ``mod[modality]``.
    restrict_to_celltype
        When set, only cells with ``obs[celltype_key] ==
        restrict_to_celltype`` enter the test. The Joglekar/Tilgner
        ``is.hier=TRUE`` workflow uses one celltype at a time so
        regional differences aren't confounded by celltype mixing.
    celltype_key
        ``obs`` column when ``restrict_to_celltype`` is set.
    layer, top_k_isoforms, min_reads, reference
        Forwarded to :func:`sclr.tl.die` when ``method="die"``; ignored
        by the scanpy paths except ``reference`` (``None`` → ``"rest"``).
    key_added
        Where the result lands.
    copy
        Standard semantics.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.

    Results
    -------
    ``method="die"`` writes the :func:`sclr.tl.die` payload verbatim to
    ``ldata.mod["gene"].uns[key_added]`` (DIE is gene-axis, hence the
    gene modality); ``tables["results"]`` is indexed by
    ``(gene_id, group_a, group_b)`` with DIE's own columns
    (``statistic`` / ``p_value`` / ``p_adj`` / ``significant`` /
    ``delta_pi`` / ``dpi_method`` / ``top_isoform_id`` /
    ``top_isoform_id_2`` / ``n_isoforms_tested`` / ``n_reads_a`` /
    ``n_reads_b`` / ``test_used``).

    ``method="wilcoxon"`` / ``"binom"`` write scanpy's own
    ``rank_genes_groups`` structure to
    ``ldata.mod[modality].uns[key_added]`` — a different, transcript-axis
    shape, not the scLR payload contract.
    """
    if copy:
        ldata = ldata.copy()
    if modality not in ldata.mod:
        raise ValueError(
            f"region_isoform_marker: modality {modality!r} not in ldata.mod."
        )
    if groupby not in gene_modality(ldata).obs.columns:
        raise ValueError(
            f"region_isoform_marker: gene.obs has no column {groupby!r}."
        )
    if method not in ("die", "wilcoxon", "binom"):
        raise ValueError(
            f"region_isoform_marker: method={method!r}; "
            f"expected 'die', 'wilcoxon', or 'binom'."
        )
    target = ldata  # where results ultimately live (caller's object)
    if restrict_to_celltype is not None:
        if celltype_key is None:
            raise ValueError(
                "region_isoform_marker: restrict_to_celltype requires "
                "celltype_key= (cannot infer)."
            )
        if celltype_key not in gene_modality(ldata).obs.columns:
            raise ValueError(
                f"region_isoform_marker: gene.obs has no column "
                f"{celltype_key!r}."
            )
        labels = gene_modality(ldata).obs[celltype_key].astype(str)
        if restrict_to_celltype not in set(labels):
            raise ValueError(
                f"region_isoform_marker: celltype "
                f"{restrict_to_celltype!r} not in obs[{celltype_key!r}]."
            )
        # Subset to that celltype — the test runs on a side-LongData,
        # then we lift its uns block back onto `target`.
        keep = list(labels[labels == restrict_to_celltype].index)
        ldata = _subset_cells(ldata, keep)

    if method == "die":
        from sclr.tl.die import die as _die

        _die(
            ldata,
            groupby=groupby,
            top_k_isoforms=top_k_isoforms,
            min_reads=min_reads,
            layer=layer,
            reference=reference,
            key_added=key_added,
        )
        # tl.die writes to the gene modality (feature-axis contract).
        # Lift the payload from there to the caller's gene modality so
        # the side-object's result is preserved on the original LongData.
        if target is not ldata:
            gene_modality(target).uns[key_added] = gene_modality(ldata).uns[key_added]
    else:
        import scanpy as sc

        # Run rank_genes_groups on the modality directly (it's an
        # AnnData) using the obs column carried over to it.
        ad = ldata.mod[modality].copy()
        ad.obs[groupby] = gene_modality(ldata).obs[groupby].values
        sc.tl.rank_genes_groups(
            ad, groupby=groupby, method=method,
            key_added=key_added,
            reference=reference if reference is not None else "rest",
        )
        target.mod[modality].uns[key_added] = ad.uns[key_added]
    return target if copy else None


def _subset_cells(ldata: LongData, keep: list[str]) -> LongData:
    """Return a new LongData restricted to ``keep`` cells (preserving order)."""
    new_ld = type(ldata)(
        {name: ad[keep].copy() for name, ad in ldata.mod.items()},
        catalog=ldata.catalog,
    )
    new_ld.uns.update(ldata.uns)
    return new_ld
