"""Region / cell-type isoform reducers and marker tests.

DESIGN §8.4 / §8.7. Two functions:

  - :func:`celltype_isoform_matrix` — cell-type × isoform (× region)
    pseudobulk reducer. Supports two aggregators:

      - ``"sum"`` (default): plain row-sum of counts.
      - ``"mean_psi"``: per-cell PSI (within-gene proportion) →
        per-cell-type mean. NaN-safe (cells with zero gene counts are
        ignored from the mean).

    Output is a pandas DataFrame (groups × isoforms), indexed by the
    grouping key(s). With a ``region_key``, the index is a
    MultiIndex ``(celltype, region)``.

  - :func:`region_isoform_marker` — per-region isoform marker test.
    Delegates the heavy lifting to :func:`sclr.tl.die` (top-K + Fisher
    / χ²), per DESIGN §8.4: "per-region isoform markers; output
    includes is_novel, psi_change". When ``restrict_to_celltype`` is
    supplied, the test runs WITHIN that cell-type only (the
    Joglekar/Tilgner is.hier=TRUE convention). When ``method`` is
    ``"wilcoxon"`` / ``"binom"`` it delegates to scanpy's
    rank_genes_groups on the transcript modality.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._constants import TRANSCRIPT
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData


# ---------------------------------------------------------------------------
# celltype_isoform_matrix
# ---------------------------------------------------------------------------


def celltype_isoform_matrix(
    ldata: LongData,
    *,
    modality: str = TRANSCRIPT,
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
        ``ldata.gene.obs[celltype_key]``.
    modality
        Default ``"transcript"`` — but ``"apa"`` / ``"junction"`` /
        ``"editing"`` are all valid choices.
    celltype_key, region_key
        Grouping columns on ``ldata.gene.obs``. ``region_key=None``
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
    write
        Attach the result to ``ldata.uns[key_added]``. The DataFrame
        is always returned.

    Returns
    -------
    pandas.DataFrame
        Rows are cell-type (or ``(celltype, region)``); columns are
        isoforms. Values are floats (counts in ``"sum"`` mode, mean
        proportion in ``"mean_psi"`` mode).
    """
    if modality not in ldata.mod:
        raise ValidationError(
            f"celltype_isoform_matrix: modality {modality!r} not in ldata.mod."
        )
    ad = ldata.mod[modality]
    if celltype_key not in ldata.gene.obs.columns:
        raise ValidationError(
            f"celltype_isoform_matrix: gene.obs has no column "
            f"{celltype_key!r}."
        )
    if region_key is not None and region_key not in ldata.gene.obs.columns:
        raise ValidationError(
            f"celltype_isoform_matrix: gene.obs has no column "
            f"{region_key!r}."
        )
    if agg == "mean_psi" and gene_id_col not in ad.var.columns:
        raise ValidationError(
            f"celltype_isoform_matrix: agg='mean_psi' needs "
            f"var[{gene_id_col!r}] on the modality."
        )

    if layer is None:
        X = ad.X
    else:
        if layer not in ad.layers:
            raise ValidationError(
                f"celltype_isoform_matrix: layer {layer!r} not found."
            )
        X = ad.layers[layer]
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    X = X.astype(np.float64)

    cells = list(ldata.gene.obs_names)
    if list(ad.obs_names) != cells:
        # Should not happen under LongData contract, but defend.
        raise ValidationError(
            "celltype_isoform_matrix: obs_names of modality and gene "
            "disagree. Run pp.sync first."
        )

    celltype = ldata.gene.obs[celltype_key].astype(str).to_numpy()
    if region_key is None:
        groups = pd.Series(celltype, index=cells)
    else:
        regions = ldata.gene.obs[region_key].astype(str).to_numpy()
        groups = pd.Series(
            [(c, r) for c, r in zip(celltype, regions)],
            index=cells,
        )

    if agg == "sum":
        out = _aggregate_sum(X=X, groups=groups, var_names=list(ad.var_names))
    elif agg == "mean_psi":
        out = _aggregate_mean_psi(
            X=X, var=ad.var, gene_id_col=gene_id_col,
            groups=groups, var_names=list(ad.var_names),
        )
    else:
        raise ValidationError(
            f"celltype_isoform_matrix: agg={agg!r}; expected 'sum' or 'mean_psi'."
        )

    if region_key is not None:
        out.index = pd.MultiIndex.from_tuples(out.index.tolist(),
                                              names=[celltype_key, region_key])
    else:
        out.index.name = celltype_key

    if write:
        ldata.uns[key_added] = out
    return out


def _aggregate_sum(
    *, X: np.ndarray, groups: pd.Series, var_names: list[str],
) -> pd.DataFrame:
    """Plain row-sum per group."""
    unique = list(pd.unique(groups))
    out = np.zeros((len(unique), X.shape[1]), dtype=np.float64)
    for i, g in enumerate(unique):
        mask = (groups == g).to_numpy()
        out[i] = X[mask].sum(axis=0)
    return pd.DataFrame(out, index=pd.Index(unique), columns=var_names)


def _aggregate_mean_psi(
    *, X: np.ndarray, var: pd.DataFrame, gene_id_col: str,
    groups: pd.Series, var_names: list[str],
) -> pd.DataFrame:
    """Per-cell within-gene proportions → per-group mean (NaN-skipped)."""
    # Build per-cell proportions.
    gene_ids = var[gene_id_col].astype(str).to_numpy()
    by_gene: dict[str, list[int]] = {}
    for j, g in enumerate(gene_ids):
        by_gene.setdefault(g, []).append(j)
    prop = np.zeros_like(X)
    for cols in by_gene.values():
        block = X[:, cols]
        rsum = block.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            normalized = np.where(rsum > 0, block / rsum, np.nan)
        prop[:, cols] = normalized
    # Per-group mean, ignoring NaN.
    unique = list(pd.unique(groups))
    out = np.zeros((len(unique), X.shape[1]), dtype=np.float64)
    for i, g in enumerate(unique):
        mask = (groups == g).to_numpy()
        if not mask.any():
            out[i] = np.nan
            continue
        out[i] = np.nanmean(prop[mask], axis=0)
    return pd.DataFrame(out, index=pd.Index(unique), columns=var_names)


# ---------------------------------------------------------------------------
# region_isoform_marker
# ---------------------------------------------------------------------------


def region_isoform_marker(
    ldata: LongData,
    *,
    groupby: str = "region",
    modality: str = TRANSCRIPT,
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
    groupby
        Column on ``ldata.gene.obs`` carrying the region label.
    modality
        Default ``"transcript"``.
    method
        ``"die"`` (default) — delegates to :func:`sclr.tl.die` with
        the appropriate stratify/groupby. ``"wilcoxon"`` / ``"binom"``
        — delegates to scanpy's ``rank_genes_groups`` on the
        transcript modality.
    restrict_to_celltype
        When set, only cells with ``obs[celltype_key] ==
        restrict_to_celltype`` enter the test. The Joglekar/Tilgner
        ``is.hier=TRUE`` workflow uses one celltype at a time so
        regional differences aren't confounded by celltype mixing.
    celltype_key
        ``obs`` column when ``restrict_to_celltype`` is set.
    layer, top_k_isoforms, min_reads, reference
        Forwarded to :func:`sclr.tl.die` when ``method="die"``.
    key_added
        Where the result lands. For ``method="die"``, the
        DIE-results DataFrame is stored at
        ``ldata.tx.uns[key_added]``. For wilcoxon / binom, the scanpy
        result is in ``ldata.tx.uns[key_added]`` (scanpy convention).
    copy
        Standard semantics.
    """
    if copy:
        ldata = ldata.copy()
    if modality not in ldata.mod:
        raise ValidationError(
            f"region_isoform_marker: modality {modality!r} not in ldata.mod."
        )
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"region_isoform_marker: gene.obs has no column {groupby!r}."
        )
    target = ldata  # where results ultimately live (caller's object)
    if restrict_to_celltype is not None:
        if celltype_key is None:
            raise ValidationError(
                "region_isoform_marker: restrict_to_celltype requires "
                "celltype_key= (cannot infer)."
            )
        if celltype_key not in ldata.gene.obs.columns:
            raise ValidationError(
                f"region_isoform_marker: gene.obs has no column "
                f"{celltype_key!r}."
            )
        labels = ldata.gene.obs[celltype_key].astype(str)
        if restrict_to_celltype not in set(labels):
            raise ValidationError(
                f"region_isoform_marker: celltype "
                f"{restrict_to_celltype!r} not in obs[{celltype_key!r}]."
            )
        # Subset to that celltype — the test runs on a side-LongData,
        # then we lift its uns block back onto `target`.
        keep = list(labels[labels == restrict_to_celltype].index)
        ldata = _subset_cells(ldata, keep)

    if method == "die":
        from sclr._constants import GENE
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
        # tl.die writes to the gene modality (addon §2.4 feature-axis
        # contract). Lift the payload from there to the caller's
        # gene modality so the side-object's result is preserved on the
        # original LongData.
        if target is not ldata:
            target.mod[GENE].uns[key_added] = ldata.mod[GENE].uns[key_added]
    elif method in ("wilcoxon", "binom"):
        import scanpy as sc

        # Run rank_genes_groups on the modality directly (it's an
        # AnnData) using the obs column carried over to it.
        ad = ldata.mod[modality].copy()
        ad.obs[groupby] = ldata.gene.obs[groupby].values
        sc.tl.rank_genes_groups(
            ad, groupby=groupby, method=method,
            key_added=key_added,
            reference=reference if reference is not None else "rest",
        )
        target.mod[modality].uns[key_added] = ad.uns[key_added]
    else:
        raise ValidationError(
            f"region_isoform_marker: method={method!r}; "
            f"expected 'die', 'wilcoxon', or 'binom'."
        )
    return target if copy else None


def _subset_cells(ldata: LongData, keep: list[str]) -> LongData:
    """Return a new LongData restricted to ``keep`` cells (preserving order)."""
    new_mods = {name: ad[keep].copy() for name, ad in ldata.mod.items()}
    new_ld = type(ldata)(new_mods)
    for k, v in ldata.uns.items():
        new_ld.uns[k] = v
    return new_ld
