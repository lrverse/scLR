"""``sclr.read_*`` reader — targeted panel."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import numpy as np
import pandas as pd
import scipy.sparse as sp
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
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Read a targeted-panel IsoQuant run + panel BED (scTaILoR-seq layout).

    This is :func:`read_isoquant` plus on-panel QC bookkeeping:

      - ``mod["gene"].var["on_panel"]`` (bool) — gene overlaps a panel region.
      - ``mod["transcript"].var["on_panel"]`` (bool) — the host gene is on panel.
      - ``mod["gene"].obs["on_target_frac"]`` — per-cell on-panel reads /
        total reads.
      - ``ldata.uns["panel"]`` — dict with ``genes`` (list[str] of panel
        gene IDs / names) and ``bed_path`` (str).

    Parameters
    ----------
    path
        IsoQuant output directory.
    panel_bed
        Panel BED file: tab-separated, ``chrom\\tstart\\tend\\tname`` per
        row (the ``name`` field is interpreted as the gene name/id).
        Optional 5th column is ignored.
    prefix, gtf, build_catalog
        Forwarded to :func:`read_isoquant`.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to :func:`read_isoquant` (and thence to
        :class:`~lrdata.LongData`) per the scLR Reader Contract.
    """
    ld = read_isoquant(
        path, prefix=prefix, gtf=gtf, build_catalog=build_catalog,
        catalog=catalog, bam_path=bam_path, sample_name=sample_name,
        sample_col=sample_col, sample_meta=sample_meta,
    )
    panel_bed = Path(panel_bed)
    if not panel_bed.exists():
        raise FileNotFoundError(f"panel BED not found: {panel_bed}")
    panel_df = _read_panel_bed(panel_bed)
    panel_names = set(panel_df["name"].astype(str))
    # Match panel entries against either var index (gene_id) or var["gene_name"].
    gene_var = gene_modality(ld).var
    is_on_panel_gene = pd.Series(
        gene_var.index.astype(str).isin(panel_names), index=gene_var.index,
    )
    if "gene_name" in gene_var.columns:
        is_on_panel_gene = (
            is_on_panel_gene
            | gene_var["gene_name"].astype(str).isin(panel_names)
        )
    gene_modality(ld).var["on_panel"] = is_on_panel_gene.to_numpy()

    if "gene_id" in ld.mod['transcript'].var.columns:
        host_on_panel = ld.mod['transcript'].var["gene_id"].astype(str).isin(
            set(gene_var.index[is_on_panel_gene].astype(str))
        )
        ld.mod['transcript'].var["on_panel"] = host_on_panel.to_numpy()
    else:
        ld.mod['transcript'].var["on_panel"] = False

    X_gene = gene_modality(ld).X
    X_dense = X_gene.toarray() if sp.issparse(X_gene) else np.asarray(X_gene)
    total = X_dense.sum(axis=1)
    on = X_dense[:, is_on_panel_gene.to_numpy()].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(total > 0, on / total, np.nan)
    gene_modality(ld).obs["on_target_frac"] = frac
    gene_modality(ld).obs["n_panel_genes"] = (
        (X_dense[:, is_on_panel_gene.to_numpy()] > 0).sum(axis=1)
    )

    ld.uns["panel"] = {
        "genes": sorted(panel_names),
        "bed_path": str(panel_bed),
    }
    return ld


def _read_panel_bed(panel_bed: Path) -> pd.DataFrame:
    """Parse a 4-column BED (chrom / start / end / name)."""
    df = pd.read_csv(
        panel_bed, sep="\t", header=None,
        names=["chrom", "start", "end", "name"],
        usecols=[0, 1, 2, 3],
        dtype={"chrom": str, "start": int, "end": int, "name": str},
    )
    if df.empty:
        raise ValueError(f"read_targeted_panel: panel BED is empty: {panel_bed}.")
    return df
