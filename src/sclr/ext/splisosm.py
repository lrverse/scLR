"""SPLISOSM (Su et al.) non-parametric spatial isoform tests via the optional ``splisosm`` package."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from sclr._resolvers import require_layer

__all__ = ["hsic_test"]

_METHODS = ("hsic-ir", "hsic-ic", "hsic-gc")
_NULL_METHODS = ("liu", "welch", "perm")


def hsic_test(  # noqa: PLR0913
    adata: AnnData,
    *,
    method: Literal["hsic-ir", "hsic-ic", "hsic-gc"] = "hsic-ir",
    spatial_key: str = "spatial",
    coords: np.ndarray | None = None,
    layer: str | None = None,
    group_iso_by: str = "gene_id",
    k_neighbors: int = 4,
    rho: float = 0.99,
    null_method: Literal["liu", "welch", "perm"] = "liu",
    null_configs: dict[str, Any] | None = None,
    min_counts: int = 0,
    filter_single_iso_genes: bool | None = None,
    n_jobs: int = 1,
    print_progress: bool = False,
) -> pd.DataFrame:
    """Run one SPLISOSM ``SplisosmNP`` spatial variability test on an isoform AnnData.

    All three kernels are gene-level multivariate HSIC tests over each gene's
    isoforms (``"hsic-ir"``: isoform usage ratios, ``"hsic-ic"``: isoform counts,
    ``"hsic-gc"``: total gene counts summed across isoforms). The caller's
    ``adata`` is not mutated and sparse count matrices stay sparse.

    Parameters
    ----------
    adata
        Cells × isoforms :class:`~anndata.AnnData` with raw counts in ``.X``
        (or ``layers[layer]``) and gene labels in ``var[group_iso_by]``.
    method
        SPLISOSM spatial variability kernel (``"hsic-ir"``, ``"hsic-ic"``, ``"hsic-gc"``).
    spatial_key
        ``adata.obsm`` key holding ``(n_cells, 2)`` coordinates (ignored when ``coords`` is passed).
    coords
        Optional ``(n_cells, 2)`` spatial coordinates array overriding ``adata.obsm[spatial_key]``.
    layer
        Count layer in ``adata.layers``; ``None`` reads ``adata.X``.
    group_iso_by
        Column of ``adata.var`` mapping each isoform to its parent gene.
    k_neighbors
        Number of mutual nearest neighbours for the CAR spatial kernel (``< n_cells``).
    rho
        CAR spatial autocorrelation parameter in ``[0, 1)``.
    null_method
        Null distribution approximation (``"liu"``, ``"welch"``, or ``"perm"``).
    null_configs
        Optional dictionary forwarded to SPLISOSM (e.g. ``{"rng_seed": 0, "n_probes": 60}``).
    min_counts
        Minimum total count per isoform passed to ``SplisosmNP.setup_data`` (default ``0``).
    filter_single_iso_genes
        Drop single-isoform genes before testing; defaults to ``True`` for
        ``"hsic-ir"`` (where single-isoform ratios are constant) and ``False``
        for ``"hsic-ic"`` / ``"hsic-gc"``.
    n_jobs
        Parallel workers passed to ``test_spatial_variability`` (default ``1``; ``0`` is invalid).
    print_progress
        Show SPLISOSM's tqdm progress bar (default ``False``).

    Returns
    -------
    :class:`pandas.DataFrame`
        SPLISOSM's ``get_formatted_test_results("sv")`` table with columns
        ``["gene", "statistic", "pvalue", "pvalue_adj"]``.
    """
    if method not in _METHODS:
        msg = f"method={method!r}; expected one of {_METHODS}"
        raise ValueError(msg)
    if null_method not in _NULL_METHODS:
        msg = f"null_method={null_method!r}; expected one of {_NULL_METHODS}"
        raise ValueError(msg)
    if isinstance(k_neighbors, bool) or k_neighbors < 1:
        msg = f"k_neighbors={k_neighbors!r}; expected an integer >= 1"
        raise ValueError(msg)
    if not (0.0 <= rho < 1.0):
        msg = f"rho={rho!r}; expected 0 <= rho < 1"
        raise ValueError(msg)
    if isinstance(n_jobs, bool) or n_jobs == 0:
        msg = f"n_jobs={n_jobs!r}; expected a non-zero integer (1, >1, or -1)"
        raise ValueError(msg)

    try:
        import splisosm
    except ImportError as exc:
        msg = (
            "hsic_test requires the `splisosm>=1.2` package "
            "(pip install 'sclr-python[spatial]'); tl.spatial_isoform_test(method='moran') needs no extra"
        )
        raise ImportError(msg) from exc

    if group_iso_by not in adata.var.columns:
        msg = f"adata.var lacks group_iso_by={group_iso_by!r}"
        raise ValueError(msg)
    if coords is None:
        if spatial_key not in adata.obsm:
            msg = f"adata.obsm lacks spatial_key={spatial_key!r}; pass coords= or attach coordinates first"
            raise ValueError(msg)
        xy = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    else:
        xy = np.asarray(coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[0] != adata.n_obs or xy.shape[1] < 2:
        msg = f"coords must have shape ({adata.n_obs}, >=2), got {xy.shape}"
        raise ValueError(msg)
    if k_neighbors >= adata.n_obs:
        msg = f"k_neighbors={k_neighbors} must be < n_cells ({adata.n_obs})"
        raise ValueError(msg)

    X = require_layer(adata, layer)
    # SplisosmNP.setup_data requires a named layer and reads obsm[spatial_key];
    # build a lightweight non-mutating wrapper without densifying X.
    work = AnnData(
        obs=pd.DataFrame(index=adata.obs_names.copy()),
        var=adata.var[[group_iso_by]].copy(),
        layers={"counts": X},
        obsm={"spatial": xy[:, :2]},
    )
    filter_single = (method == "hsic-ir") if filter_single_iso_genes is None else filter_single_iso_genes

    model = splisosm.SplisosmNP(k_neighbors=k_neighbors, rho=rho)
    model.setup_data(
        work,
        spatial_key="spatial",
        layer="counts",
        group_iso_by=group_iso_by,
        min_counts=min_counts,
        filter_single_iso_genes=filter_single,
    )
    model.test_spatial_variability(
        method=method,
        null_method=null_method,
        null_configs=null_configs,
        n_jobs=n_jobs,
        print_progress=print_progress,
    )
    return model.get_formatted_test_results("sv")
