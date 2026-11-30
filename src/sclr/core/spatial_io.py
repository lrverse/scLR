"""Joint spatial + long-read readers.

Each reader runs a caller-supplied long-read reader, attaches the
short-read matrix (when there is one) as ``mod["gene_sr"]`` and writes the
per-spot coordinates to ``obsm["spatial"]`` on every modality.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import gene_modality, mirror_obsm
from sclr.core.readers import attach_gene_sr


def _coords_table(
    coords: pd.DataFrame | str | Path,
    *,
    barcode_col: str | None,
    x_col: str | None,
    y_col: str | None,
    sep: str,
) -> pd.DataFrame:
    """Normalise a coordinates file or frame to ``[barcode, x, y]``."""
    df = pd.read_csv(coords, sep=sep) if isinstance(coords, (str, Path)) else coords

    def pick(explicit, candidates):
        col = explicit or next((c for c in candidates if c in df.columns), None)
        if col is None:
            msg = f"coords table has none of {candidates!r}; pass barcode_col= / x_col= / y_col="
            raise ValueError(msg)
        return col

    out = pd.DataFrame({
        "barcode": df[pick(barcode_col, ("barcode", "cell", "spot_id", "cell_id"))].astype(str).to_numpy(),
        "x": pd.to_numeric(df[pick(x_col, ("x", "imagerow", "row", "x_coord", "X"))]).to_numpy(float),
        "y": pd.to_numeric(df[pick(y_col, ("y", "imagecol", "col", "y_coord", "Y"))]).to_numpy(float),
    })
    if out["barcode"].duplicated().any():
        msg = f"coords table has {int(out['barcode'].duplicated().sum())} duplicate barcode rows"
        raise ValueError(msg)
    return out


def _attach_spatial(
    ldata: LongData, coords: pd.DataFrame, *, require_all: bool, what: str = "coords row",
) -> LongData:
    """Write ``coords`` (``barcode``, ``x``, ``y``) to ``obsm["spatial"]`` on every modality.

    Cells without a row are dropped, or raise when ``require_all``, naming the row as ``what``.
    """
    xy = coords.set_index("barcode")[["x", "y"]].reindex(gene_modality(ldata).obs_names)
    missing = xy["x"].isna()
    if missing.any():
        if require_all:
            msg = f"{int(missing.sum())} cells have no {what} (e.g. {list(xy.index[missing][:3])!r})"
            raise ValueError(msg)
        if missing.all():
            msg = "no overlap between the container's cells and the coords table"
            raise ValueError(msg)
        ldata = ldata[list(xy.index[~missing]), :].copy()
        xy = xy[~missing]
    gene_modality(ldata).obsm["spatial"] = xy.to_numpy(np.float64)
    mirror_obsm(ldata, "spatial")
    return ldata


def _run_lr_reader(lr_reader: Callable[..., LongData], lr_path, lr_kwargs: dict[str, Any]) -> LongData:
    ld = lr_reader(lr_path, **lr_kwargs)
    if not isinstance(ld, LongData):
        msg = f"lr_reader must return a LongData, got {type(ld).__name__}"
        raise ValueError(msg)
    return ld


def read_visium_lr(
    spaceranger_outs: str | Path,
    lr_path: str | Path,
    *,
    lr_reader: Callable[..., LongData],
    library_id: str | None = None,
    require_all_spots: bool = False,
    **lr_kwargs: Any,
) -> LongData:
    """Joint 10x Visium (short-read) + long-read reader.

    Parameters
    ----------
    spaceranger_outs
        Space Ranger ``outs/`` directory, read with :func:`scanpy.read_visium`.
    lr_path
        Path handed to ``lr_reader``.
    lr_reader
        One of the ``sclr.read_*`` readers.
    library_id
        Forwarded to :func:`scanpy.read_visium`.
    require_all_spots
        Raise when a long-read cell has no Visium spot; otherwise intersect.
    **lr_kwargs
        Forwarded to ``lr_reader``.

    Returns
    -------
    LongData with ``mod["gene_sr"]``, ``obsm["spatial"]`` on every modality
    and the scale factors / images under ``uns["spatial"]``.
    """
    import scanpy as sc

    sr = sc.read_visium(Path(spaceranger_outs), library_id=library_id)
    sr.var_names_make_unique()
    ldata = _run_lr_reader(lr_reader, lr_path, lr_kwargs)
    coords = pd.DataFrame({
        "barcode": list(sr.obs_names), "x": sr.obsm["spatial"][:, 0], "y": sr.obsm["spatial"][:, 1],
    })
    ldata = _attach_spatial(ldata, coords, require_all=require_all_spots)
    attach_gene_sr(ldata, sr, platform="Illumina-Visium")
    ldata.uns["spatial"] = dict(sr.uns.get("spatial", {}))
    return ldata


def _read_coords_lr(coords, lr_path, *, lr_reader, barcode_col, x_col, y_col, sep, require_all_spots, lr_kwargs):
    table = _coords_table(coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col, sep=sep)
    ldata = _run_lr_reader(lr_reader, lr_path, lr_kwargs)
    return _attach_spatial(ldata, table, require_all=require_all_spots)


def read_slide_seq_lr(
    coords: str | Path | pd.DataFrame,
    lr_path: str | Path,
    *,
    lr_reader: Callable[..., LongData],
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str = ",",
    require_all_spots: bool = False,
    **lr_kwargs: Any,
) -> LongData:
    """Joint Slide-seq (bead coordinates CSV) + long-read reader.

    Parameters
    ----------
    coords
        Bead-locations file or DataFrame.
    lr_path, lr_reader, **lr_kwargs
        See :func:`read_visium_lr`.
    barcode_col, x_col, y_col
        Column names; ``None`` tries the usual spellings.
    sep
        Delimiter when ``coords`` is a path.
    require_all_spots
        Raise when a long-read cell has no coordinate; otherwise intersect.

    Returns
    -------
    LongData with ``obsm["spatial"]`` on every modality.
    """
    return _read_coords_lr(
        coords, lr_path, lr_reader=lr_reader, barcode_col=barcode_col, x_col=x_col,
        y_col=y_col, sep=sep, require_all_spots=require_all_spots, lr_kwargs=lr_kwargs,
    )


def read_stereo_lr(
    coords: str | Path | pd.DataFrame,
    lr_path: str | Path,
    *,
    lr_reader: Callable[..., LongData],
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str = "\t",
    require_all_spots: bool = False,
    **lr_kwargs: Any,
) -> LongData:
    """Joint Stereo-seq (per-bin coordinates TSV) + long-read reader.

    See :func:`read_slide_seq_lr`; only the default delimiter differs.
    """
    return _read_coords_lr(
        coords, lr_path, lr_reader=lr_reader, barcode_col=barcode_col, x_col=x_col,
        y_col=y_col, sep=sep, require_all_spots=require_all_spots, lr_kwargs=lr_kwargs,
    )


def read_slide_tags(
    snrna_h5ad: str | Path,
    coords: str | Path | pd.DataFrame,
    *,
    lr_path: str | Path | None = None,
    lr_reader: Callable[..., LongData] | None = None,
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str = ",",
    require_all_spots: bool = False,
    **lr_kwargs: Any,
):
    """Slide-tags reader: an snRNA-seq ``.h5ad`` plus per-cell coordinates.

    Without ``lr_reader`` the snRNA AnnData is returned with
    ``obsm["spatial"]`` filled; with it, the long-read container is built,
    the snRNA matrix becomes ``mod["gene_sr"]`` and the coordinates are
    mirrored onto every modality.

    Parameters
    ----------
    snrna_h5ad
        snRNA-seq ``.h5ad`` path.
    coords
        Per-cell coordinates file or DataFrame.
    lr_path, lr_reader, **lr_kwargs
        The long-read side; see :func:`read_visium_lr`.
    barcode_col, x_col, y_col, sep
        See :func:`read_slide_seq_lr`.
    require_all_spots
        Raise when an snRNA cell has no coordinate, or a long-read cell
        no located snRNA nucleus; otherwise drop it.

    Returns
    -------
    AnnData (snRNA only) or LongData.
    """
    import anndata as ad

    snrna = ad.read_h5ad(str(snrna_h5ad))
    table = _coords_table(coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col, sep=sep)
    xy = table.set_index("barcode")[["x", "y"]].reindex(snrna.obs_names)
    missing = xy["x"].isna()
    if missing.any():
        if require_all_spots:
            msg = f"{int(missing.sum())} snRNA cells have no coords"
            raise ValueError(msg)
        snrna = snrna[~missing.to_numpy()].copy()
        xy = xy[~missing]
    snrna.obsm["spatial"] = xy.to_numpy(np.float64)
    snrna.var["platform"] = "10x-snRNA"
    if lr_reader is None:
        return snrna
    if lr_path is None:
        msg = "lr_reader was given without lr_path"
        raise ValueError(msg)
    ldata = _run_lr_reader(lr_reader, lr_path, lr_kwargs)
    ldata = _attach_spatial(
        ldata, table[table["barcode"].isin(snrna.obs_names)],
        require_all=require_all_spots, what="located snRNA nucleus",
    )
    attach_gene_sr(ldata, snrna, platform="10x-snRNA")
    return ldata
