"""``sclr.read_targeted_panel``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lrdata import LongData, TranscriptCatalog

from sclr._resolvers import gene_modality
from sclr.core.readers.isoquant import read_isoquant


def read_targeted_panel(
    path: str | Path,
    panel_bed: str | Path,
    *,
    prefix: str | None = None,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read a targeted-panel IsoQuant run plus its panel BED.

    :func:`sclr.read_isoquant` followed by on-panel bookkeeping: the panel
    ``name`` field is matched against gene ids and ``gene.var["gene_name"]``.

    Parameters
    ----------
    path
        IsoQuant output directory.
    panel_bed
        4-column BED (``chrom``, ``start``, ``end``, ``name``) of panel regions.
    prefix, gtf, build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_isoquant`.

    Returns
    -------
    LongData with ``gene.var["on_panel"]``, ``transcript.var["on_panel"]``,
    ``gene.obs["on_target_frac"]`` / ``["n_panel_genes"]`` and
    ``uns["panel"]`` (``genes``, ``bed_path``).
    """
    ld = read_isoquant(
        path, prefix=prefix, gtf=gtf, build_catalog=build_catalog,
        catalog=catalog, bam_path=bam_path, sample_name=sample_name,
        sample_col=sample_col,
    )
    panel_bed = Path(panel_bed)
    if not panel_bed.exists():
        msg = f"panel BED not found: {panel_bed}"
        raise FileNotFoundError(msg)
    if panel_bed.stat().st_size == 0:
        msg = f"panel BED is empty: {panel_bed}"
        raise ValueError(msg)
    panel = pd.read_csv(panel_bed, sep="\t", header=None, usecols=[0, 1, 2, 3], dtype=str)
    names = set(panel[3])

    gene = gene_modality(ld)
    on = gene.var_names.astype(str).isin(names)
    if "gene_name" in gene.var.columns:
        on |= gene.var["gene_name"].astype(str).isin(names).to_numpy()
    gene.var["on_panel"] = on
    tx = ld.mod["transcript"]
    tx.var["on_panel"] = (
        tx.var["gene_id"].astype(str).isin(set(gene.var_names[on])).to_numpy()
        if "gene_id" in tx.var.columns else False
    )
    total = np.asarray(gene.X.sum(axis=1)).ravel()
    on_panel = gene.X[:, on]
    with np.errstate(invalid="ignore", divide="ignore"):
        gene.obs["on_target_frac"] = np.where(
            total > 0, np.asarray(on_panel.sum(axis=1)).ravel() / total, np.nan,
        )
    gene.obs["n_panel_genes"] = np.asarray((on_panel != 0).sum(axis=1)).ravel()
    ld.uns["panel"] = {"genes": sorted(names), "bed_path": str(panel_bed)}
    return ld
