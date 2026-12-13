"""Per-cell isoform usage heatmap for one gene via :func:`scanpy.pl.heatmap`.

Rows are isoforms, columns are cells grouped by an ``obs`` column.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from lrdata import LongData
from matplotlib.figure import Figure

from sclr._resolvers import dense_subframe, gene_modality, require_layer
from sclr.pl._utils import _finalize, ordered_categories, resolve_transcripts_for_gene


def isoform_heatmap_percell(
    ldata: LongData,
    gene: str,
    *,
    groupby: str,
    transcripts: Sequence[str] | None = None,
    top_n: int = 8,
    normalize: Literal["psi", "counts"] = "psi",
    max_cells_per_group: int = 200,
    random_state: int = 0,
    show: bool = True,
    save: str | Path | None = None,
    **kwargs,
) -> Figure | None:
    """Cells × isoforms heatmap of within-gene usage for one gene.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality.
    gene
        ``gene_id`` whose transcripts are drawn.
    groupby
        ``mod['gene'].obs`` column grouping the cell columns.
    transcripts
        Explicit isoform list; ``None`` takes the ``top_n`` by total count.
    top_n
        Cap on the number of isoforms drawn.
    normalize
        ``"psi"`` draws ``mod['transcript'].layers['proportion']`` from
        :func:`sclr.pp.normalize_proportion` (undetected cells are blank);
        ``"counts"`` draws raw counts.
    max_cells_per_group
        Cells sampled per group, with ``random_state`` seeding the draw.
    random_state
        Seed of the per-group subsample.
    show, save
        Matplotlib finalisers.
    kwargs
        Forwarded to :func:`scanpy.pl.heatmap`.

    Returns
    -------
    :class:`~matplotlib.figure.Figure` or None
        ``None`` when ``show=True``.
    """
    tx_ad = ldata.require("transcript")
    all_tx = [t for t in resolve_transcripts_for_gene(ldata, gene, None)
              if t in tx_ad.var_names]
    tx_ids = [t for t in resolve_transcripts_for_gene(ldata, gene, transcripts)
              if t in tx_ad.var_names]
    if not tx_ids:
        msg = f"gene {gene!r} has no transcripts in mod['transcript']."
        raise ValueError(msg)
    if normalize == "psi":
        prop = require_layer(
            tx_ad, "proportion", modality="transcript", producer="sclr.pp.normalize_proportion",
        )
        full = dense_subframe(tx_ad, prop, all_tx)
        undetected = full.to_numpy().sum(axis=1) == 0
        X = full[tx_ids]
        if transcripts is None:
            tx_ids = X.sum(axis=0).nlargest(top_n).index.tolist()
            X = X[tx_ids]
        M = X.to_numpy(dtype=float, copy=True)
        M[undetected, :] = np.nan
        kwargs.setdefault("vmin", 0.0)
        kwargs.setdefault("vmax", 1.0)
    elif normalize == "counts":
        X = dense_subframe(tx_ad, tx_ad.X, tx_ids)
        if transcripts is None:
            tx_ids = X.sum(axis=0).nlargest(top_n).index.tolist()
            X = X[tx_ids]
        M = X.to_numpy()
    else:
        msg = f"normalize={normalize!r}; expected 'psi' or 'counts'."
        raise ValueError(msg)

    groups = gene_modality(ldata).obs[groupby]
    labels = groups.astype(str).to_numpy()
    perm = np.random.default_rng(random_state).permutation(len(labels))
    rank = pd.Series(labels[perm]).groupby(labels[perm]).cumcount().to_numpy()
    keep = np.sort(perm[rank < max_cells_per_group])
    obs = pd.DataFrame({groupby: pd.Categorical(
        labels[keep], categories=[str(c) for c in ordered_categories(groups)],
    )}, index=tx_ad.obs_names[keep])
    sub = AnnData(X=M[keep], obs=obs, var=pd.DataFrame(index=tx_ids))
    axes = sc.pl.heatmap(sub, tx_ids, groupby=groupby, swap_axes=True, show=False, **kwargs)
    fig = axes["heatmap_ax"].figure
    fig.suptitle(gene)
    return _finalize(fig, show=show, save=save)
