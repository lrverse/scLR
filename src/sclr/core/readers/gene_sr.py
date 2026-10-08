"""``sclr.read_visium_sr`` and ``sclr.attach_gene_sr``."""

from __future__ import annotations

from pathlib import Path

from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.core._reader_utils import VAR_GENE_SR_COLS, _reindex_with_zero_rows


def _fill_sr_var(ad: AnnData, platform: str | None) -> None:
    if platform is not None:
        ad.var["platform"] = platform
    for col in VAR_GENE_SR_COLS:
        if col not in ad.var.columns:
            ad.var[col] = ""
    rest = [c for c in ad.var.columns if c not in VAR_GENE_SR_COLS]
    ad.var = ad.var[list(VAR_GENE_SR_COLS) + rest]


def read_visium_sr(
    path: str | Path,
    *,
    use_filtered: bool = True,
    platform: str = "Illumina-Visium",
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> AnnData:
    """Load a Space Ranger ``feature_bc_matrix`` into a cells × genes AnnData.

    Parameters
    ----------
    path
        The Space Ranger ``outs/`` directory or a ``*_feature_bc_matrix/`` directory.
    use_filtered
        Under ``outs/``, read ``filtered_feature_bc_matrix`` (default) or ``raw_``.
    platform
        Value stamped on ``var["platform"]``.
    sample_name, sample_col
        When given, stamped onto ``obs[sample_col]`` (with ``obs["raw_barcode"]``).

    Returns
    -------
    AnnData indexed by gene id, with ``var["gene_name"]`` / ``["biotype"]`` /
    ``["platform"]`` and the remaining :data:`VAR_GENE_SR_COLS` empty.
    """
    import scanpy as sc

    path = Path(path)
    if not (path / "matrix.mtx.gz").exists() and not (path / "matrix.mtx").exists():
        sub = "filtered_feature_bc_matrix" if use_filtered else "raw_feature_bc_matrix"
        if not (path / sub).is_dir():
            msg = f"{path / sub} not found; pass use_filtered={not use_filtered} or the MEX directory itself"
            raise FileNotFoundError(msg)
        path = path / sub
    ad = sc.read_10x_mtx(path, var_names="gene_ids")
    ad.var = ad.var.rename(columns={"gene_symbols": "gene_name", "feature_types": "biotype"})
    _fill_sr_var(ad, platform)
    if sample_name is not None:
        ad.obs[sample_col] = sample_name
        ad.obs["raw_barcode"] = list(ad.obs_names)
    return ad


def attach_gene_sr(
    ldata: LongData,
    sr_adata: AnnData,
    *,
    platform: str | None = None,
) -> AnnData:
    """Attach a short-read gene matrix as ``ldata.mod["gene_sr"]``.

    Cells are matched by ``obs_names``; cells of ``ldata`` absent from
    ``sr_adata`` get a zero row, cells only in ``sr_adata`` are dropped.

    Parameters
    ----------
    ldata
        Target container.
    sr_adata
        Cells × genes short-read matrix whose ``obs_names`` already use
        ``ldata``'s barcode form.
    platform
        Overrides ``var["platform"]`` when given.

    Returns
    -------
    The attached modality (``ldata.mod["gene_sr"]``).
    """
    ref_cells = list(gene_modality(ldata).obs_names)
    if not set(sr_adata.obs_names) & set(ref_cells):
        msg = (
            f"no cell overlap between the short-read matrix ({sr_adata.n_obs} cells, e.g. "
            f"{list(sr_adata.obs_names[:2])!r}) and mod['gene'] (e.g. {ref_cells[:2]!r})"
        )
        raise ValueError(msg)
    sr = _reindex_with_zero_rows(sr_adata, ref_cells)
    _fill_sr_var(sr, platform)
    ldata.mod["gene_sr"] = sr
    return sr
