"""Spatial + long-read IO: :func:`attach_spatial`, :func:`read_visium_lr`, :func:`read_slide_tags`."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anndata as ad_mod
import numpy as np
import pandas as pd
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import gene_modality, mirror_obsm
from sclr.core._reader_utils import _check_unique_names
from sclr.core.readers.gene_sr import (
    _read_10x_counts,
    _resolve_10x_bin_dir,
    attach_gene_sr,
    read_10x_sr,
)

_BARCODE_CANDIDATES: tuple[str, ...] = (
    "barcode", "barcodes", "cell", "cell_id", "spot_id", "cell_bc", "cell_barcode", "cb", "NAME",
)
# 2D image/embedding convention (scanpy / squidpy / matplotlib): col 0 = horizontal X (imagecol), col 1 = vertical Y (imagerow).
_X_CANDIDATES: tuple[str, ...] = (
    "x", "X", "xcoord", "x_coord", "pxl_col_in_fullres", "imagecol", "col", "array_col", "spatial_x", "x_centroid",
)
_Y_CANDIDATES: tuple[str, ...] = (
    "y", "Y", "ycoord", "y_coord", "pxl_row_in_fullres", "imagerow", "row", "array_row", "spatial_y", "y_centroid",
)
_VISIUM_POS_COLS: list[str] = [
    "barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres",
]


def _infer_sep(path: Path, sep: str | None) -> str:
    if sep is not None:
        return sep
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return "\t" if name.endswith((".tsv", ".txt")) else ","


def _read_parquet_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except ImportError as err:
        msg = f"Reading Parquet coordinates ({path.name}) requires 'pyarrow'; install with `pip install pyarrow`"
        raise ImportError(msg) from err


def _coords_from_anndata(
    obj: AnnData,
    *,
    barcode_col: str | None,
    x_col: str | None,
    y_col: str | None,
) -> pd.DataFrame:
    if x_col is None and y_col is None and barcode_col is None and "spatial" in obj.obsm:
        xy = np.asarray(obj.obsm["spatial"], dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] < 2:
            msg = f"obsm['spatial'] must have shape (n_obs, >=2), got {xy.shape}"
            raise ValueError(msg)
        out = pd.DataFrame({
            "barcode": obj.obs_names.astype(str).to_numpy(),
            "x": xy[:, 0],
            "y": xy[:, 1],
        })
        _check_unique_names(pd.Index(out["barcode"]), axis="obs", source="AnnData spatial coords")
        return out
    df = obj.obs.copy()
    if barcode_col is None and not any(c in df.columns for c in _BARCODE_CANDIDATES):
        df = df.reset_index(names="barcode")
    return _coords_from_frame(df, barcode_col=barcode_col, x_col=x_col, y_col=y_col)


def _coords_from_frame(
    df: pd.DataFrame,
    *,
    barcode_col: str | None,
    x_col: str | None,
    y_col: str | None,
) -> pd.DataFrame:
    def pick(explicit: str | None, candidates: tuple[str, ...], label: str) -> str:
        if explicit is not None:
            if explicit not in df.columns:
                msg = f"{label}={explicit!r} not in coords columns {list(df.columns)!r}"
                raise ValueError(msg)
            return explicit
        col = next((c for c in candidates if c in df.columns), None)
        if col is None:
            msg = (
                f"coords table has none of {candidates!r} (saw {list(df.columns)!r}); "
                "pass barcode_col= / x_col= / y_col="
            )
            raise ValueError(msg)
        return col

    b_col = pick(barcode_col, _BARCODE_CANDIDATES, "barcode_col")
    xc = pick(x_col, _X_CANDIDATES, "x_col")
    yc = pick(y_col, _Y_CANDIDATES, "y_col")
    if df[b_col].isna().any():
        msg = f"coords table column {b_col!r} contains missing/NaN barcodes"
        raise ValueError(msg)
    out = pd.DataFrame({
        "barcode": df[b_col].astype(str).to_numpy(),
        "x": pd.to_numeric(df[xc], errors="raise").to_numpy(dtype=np.float64),
        "y": pd.to_numeric(df[yc], errors="raise").to_numpy(dtype=np.float64),
    })
    _check_unique_names(pd.Index(out["barcode"]), axis="obs", source="coords table")
    return out


def _coords_table(
    coords: pd.DataFrame | AnnData | str | Path,
    *,
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str | None = None,
) -> pd.DataFrame:
    """Normalise a coordinates table (CSV/TSV/Parquet/``.h5ad``/DataFrame/AnnData) to ``[barcode, x, y]``."""
    if isinstance(coords, AnnData):
        return _coords_from_anndata(coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col)
    if isinstance(coords, pd.DataFrame):
        return _coords_from_frame(coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col)
    path = Path(coords)
    suffix = path.suffix.lower()
    if suffix == ".h5ad":
        return _coords_from_anndata(
            ad_mod.read_h5ad(path), barcode_col=barcode_col, x_col=x_col, y_col=y_col,
        )
    df = _read_parquet_table(path) if suffix == ".parquet" else pd.read_csv(path, sep=_infer_sep(path, sep))
    return _coords_from_frame(df, barcode_col=barcode_col, x_col=x_col, y_col=y_col)


def _transform_index(index: pd.Index, transform: Callable[[str], str], *, source: str) -> pd.Index:
    new_idx = pd.Index([str(transform(str(bc))) for bc in index])
    _check_unique_names(new_idx, axis="obs", source=f"{source} after barcode_transform")
    return new_idx


def _transform_ldata_barcodes(ldata: LongData, transform: Callable[[str], str]) -> None:
    """Rename ``obs_names`` across every modality in place while keeping ``obs['raw_barcode']``."""
    raw_bc = ldata.obs["raw_barcode"].to_numpy().copy() if "raw_barcode" in ldata.obs.columns else None
    for name, mod in ldata.mod.items():
        mod.obs_names = _transform_index(mod.obs_names, transform, source=f"mod[{name!r}]")
    ldata.update()
    if raw_bc is not None:
        ldata.obs["raw_barcode"] = raw_bc


def _attach_spatial_frame(
    ldata: LongData,
    coords: pd.DataFrame,
    *,
    require_all: bool,
    what: str = "coords row",
) -> LongData:
    """Write finite ``float64`` ``coords`` (``barcode``, ``x``, ``y``) to ``obsm['spatial']``."""
    xy = coords.set_index("barcode")[["x", "y"]].reindex(gene_modality(ldata).obs_names)
    arr = xy.to_numpy(dtype=np.float64)
    missing = ~(np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]))
    if missing.any():
        if require_all:
            bad = list(xy.index[missing][:3])
            msg = f"{int(missing.sum())} cells have no finite {what} (e.g. {bad!r})"
            raise ValueError(msg)
        if missing.all():
            msg = "no overlap between the container's cells and finite rows of the coords table"
            raise ValueError(msg)
        ldata = ldata[list(xy.index[~missing]), :].copy()
        arr = arr[~missing]
    gene_modality(ldata).obsm["spatial"] = arr
    mirror_obsm(ldata, "spatial")
    ldata.obsm["spatial"] = arr.copy()
    return ldata


def attach_spatial(
    ldata: LongData,
    coords: pd.DataFrame | AnnData | str | Path,
    *,
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str | None = None,
    require_all: bool = False,
    barcode_transform: Callable[[str], str] | None = None,
) -> LongData:
    """Attach 2D spatial coordinates onto ``obsm["spatial"]`` across every modality.

    Accepts a CSV / TSV / Parquet / ``.h5ad`` path, a :class:`pandas.DataFrame`,
    or an :class:`~anndata.AnnData` (reading ``obsm["spatial"]`` directly when
    present). Recognises standard Slide-seq (``barcodes``, ``xcoord``, ``ycoord``),
    Space Ranger (``pxl_col_in_fullres``, ``pxl_row_in_fullres``), Stereo-seq /
    Spl-ISO-Seq2, and Slide-tags column names, using the scverse ``[x=col, y=row]``
    convention.

    Parameters
    ----------
    ldata
        Target container.
    coords
        Coordinate file, DataFrame, or AnnData.
    barcode_col, x_col, y_col
        Explicit column names; ``None`` matches the standard upstream spellings.
    sep
        Delimiter for delimited text files; inferred from ``.csv`` vs ``.tsv``/``.txt`` when ``None``.
    require_all
        Raise when any cell lacks finite coordinates; otherwise subset to cells with coordinates.
    barcode_transform
        Optional callable applied to both ``coords`` and ``ldata`` barcodes before matching
        (e.g. ``lambda bc: bc.removesuffix("-1")``); preserves ``obs["raw_barcode"]``.

    Returns
    -------
    LongData with ``float64`` ``obsm["spatial"]`` on ``ldata`` and every modality.
    """
    table = _coords_table(coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col, sep=sep)
    if barcode_transform is not None:
        table = table.copy()
        table["barcode"] = _transform_index(
            pd.Index(table["barcode"]), barcode_transform, source="coords",
        ).to_numpy()
        _transform_ldata_barcodes(ldata, barcode_transform)
    return _attach_spatial_frame(ldata, table, require_all=require_all)


def _run_lr_reader(lr_reader: Callable[..., LongData], lr_path: str | Path, lr_kwargs: dict[str, Any]) -> LongData:
    ld = lr_reader(lr_path, **lr_kwargs)
    if not isinstance(ld, LongData):
        msg = f"lr_reader must return a LongData, got {type(ld).__name__}"
        raise ValueError(msg)
    return ld


def _read_visium_spatial(
    outs_dir: Path,
    *,
    library_id: str | None,
    h5_attrs: dict[str, Any],
    load_images: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str]:
    """Read Space Ranger v1/v2/v3 ``spatial/`` positions, scale factors, and optional tissue images."""
    spatial_dir = outs_dir / "spatial"
    if not spatial_dir.is_dir():
        msg = f"Space Ranger spatial/ directory not found under {outs_dir}"
        raise FileNotFoundError(msg)

    pos_parquet = spatial_dir / "tissue_positions.parquet"
    pos_csv = spatial_dir / "tissue_positions.csv"
    pos_list = spatial_dir / "tissue_positions_list.csv"
    if pos_parquet.is_file():
        pos = _read_parquet_table(pos_parquet)
    elif pos_csv.is_file() or pos_list.is_file():
        pos_file = pos_csv if pos_csv.is_file() else pos_list
        with open(pos_file, encoding="utf-8") as fh:
            first_token = fh.readline().split(",", 1)[0].strip().strip('"')
        has_header = first_token.lower() == "barcode"
        pos = pd.read_csv(pos_file, header=0 if has_header else None)
        if not has_header:
            if pos.shape[1] != 6:
                msg = f"{pos_file}: expected 6 Space Ranger tissue_positions columns, got {pos.shape[1]}"
                raise ValueError(msg)
            pos.columns = _VISIUM_POS_COLS
    else:
        msg = (
            f"no tissue_positions.{{parquet,csv}} or tissue_positions_list.csv "
            f"found under {spatial_dir}"
        )
        raise FileNotFoundError(msg)

    for req in ("barcode", "pxl_col_in_fullres", "pxl_row_in_fullres"):
        if req not in pos.columns:
            msg = f"{spatial_dir}: tissue_positions lacks required column {req!r}; saw {list(pos.columns)!r}"
            raise ValueError(msg)

    pos["barcode"] = pos["barcode"].astype(str)
    _check_unique_names(pd.Index(pos["barcode"]), axis="obs", source=f"{spatial_dir}/tissue_positions")
    coords = pd.DataFrame({
        "barcode": pos["barcode"].to_numpy(),
        "x": pd.to_numeric(pos["pxl_col_in_fullres"], errors="raise").to_numpy(dtype=np.float64),
        "y": pd.to_numeric(pos["pxl_row_in_fullres"], errors="raise").to_numpy(dtype=np.float64),
    })
    spot_meta_cols = [c for c in ("in_tissue", "array_row", "array_col") if c in pos.columns]
    spot_obs = pos.set_index("barcode")[spot_meta_cols]

    if library_id is None:
        lib_ids = h5_attrs.get("library_ids")
        if isinstance(lib_ids, list) and lib_ids:
            library_id = str(lib_ids[0])
        elif isinstance(lib_ids, str) and lib_ids:
            library_id = lib_ids
        else:
            library_id = outs_dir.name

    uns_block: dict[str, Any] = {"images": {}, "scalefactors": {}, "metadata": {}}
    sf_path = spatial_dir / "scalefactors_json.json"
    if sf_path.is_file():
        uns_block["scalefactors"] = json.loads(sf_path.read_text(encoding="utf-8"))

    if load_images:
        from PIL import Image

        for res in ("hires", "lowres"):
            img_path = spatial_dir / f"tissue_{res}_image.png"
            if img_path.is_file():
                with Image.open(img_path) as img:
                    uns_block["images"][res] = np.asarray(img)

    for key in ("chemistry_description", "software_version"):
        if key in h5_attrs:
            uns_block["metadata"][key] = h5_attrs[key]

    return coords, spot_obs, uns_block, library_id


def read_visium_lr(
    spaceranger_outs: str | Path,
    lr_path: str | Path,
    *,
    lr_reader: Callable[..., LongData],
    library_id: str | None = None,
    bin_size: str | None = None,
    use_filtered: bool = True,
    load_images: bool = True,
    require_all_spots: bool = False,
    barcode_transform: Callable[[str], str] | None = None,
    **lr_kwargs: Any,
) -> LongData:
    """Joint 10x Visium / Visium HD (short-read Space Ranger) + long-read reader.

    Reads Space Ranger counts (``.h5`` or MEX) via :func:`sclr.read_10x_sr`
    conventions (``var_names`` = gene IDs, ``var["gene_name"]`` = symbols),
    reads ``spatial/tissue_positions.{parquet,csv,_list.csv}`` directly into
    ``float64`` ``[pxl_col_in_fullres, pxl_row_in_fullres]`` coordinates, and
    loads ``scalefactors_json.json`` plus any existing tissue PNGs under
    ``uns["spatial"][library_id]``.

    Parameters
    ----------
    spaceranger_outs
        Space Ranger ``outs/`` directory (or a Visium HD ``binned_outputs/square_*`` directory).
    lr_path
        Path handed to ``lr_reader``.
    lr_reader
        One of the ``sclr.read_*`` readers.
    library_id
        Library identifier key under ``uns["spatial"]``; inferred from ``.h5``
        metadata or directory name when omitted.
    bin_size
        Optional Visium HD bin size (e.g. ``"008um"`` or ``"8um"``).
    use_filtered
        Read ``filtered_feature_bc_matrix`` (default) or ``raw_feature_bc_matrix``.
    load_images
        Load ``tissue_{hires,lowres}_image.png`` into ``uns["spatial"]`` when present.
    require_all_spots
        Raise when a long-read cell has no Visium spot; otherwise intersect.
    barcode_transform
        Optional callable applied to both Space Ranger and long-read barcodes before
        matching (e.g. ``lambda bc: bc.removesuffix("-1")`` for SiCeLoRe + Visium).
    **lr_kwargs
        Forwarded to ``lr_reader``.

    Returns
    -------
    LongData with ``mod["gene_sr"]``, ``float64`` ``obsm["spatial"]`` on every
    modality and ``ldata``, and Space Ranger metadata under ``uns["spatial"]``.
    """
    outs_dir = _resolve_10x_bin_dir(Path(spaceranger_outs), bin_size)
    sr, h5_attrs = _read_10x_counts(outs_dir, use_filtered=use_filtered, gex_only=True)
    coords, spot_obs, uns_block, lib_id = _read_visium_spatial(
        outs_dir, library_id=library_id, h5_attrs=h5_attrs, load_images=load_images,
    )
    sr.obs = sr.obs.join(spot_obs, how="left")
    sr_coords = coords[coords["barcode"].isin(sr.obs_names)]

    ldata = _run_lr_reader(lr_reader, lr_path, lr_kwargs)
    if barcode_transform is not None:
        sr.obs_names = _transform_index(sr.obs_names, barcode_transform, source="Visium gene_sr")
        sr_coords = sr_coords.copy()
        sr_coords["barcode"] = _transform_index(
            pd.Index(sr_coords["barcode"]), barcode_transform, source="Visium tissue_positions",
        ).to_numpy()
        _transform_ldata_barcodes(ldata, barcode_transform)

    ldata = _attach_spatial_frame(ldata, sr_coords, require_all=require_all_spots)
    attach_gene_sr(ldata, sr, platform="Illumina-Visium")
    ldata.uns["spatial"] = {lib_id: uns_block}
    return ldata


def read_slide_tags(  # noqa: PLR0913
    snrna: str | Path | AnnData,
    coords: str | Path | pd.DataFrame | AnnData,
    *,
    lr_path: str | Path | None = None,
    lr_reader: Callable[..., LongData] | None = None,
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str | None = None,
    platform: str = "10x-snRNA",
    require_all_spots: bool = False,
    barcode_transform: Callable[[str], str] | None = None,
    **lr_kwargs: Any,
) -> AnnData | LongData:
    """Slide-tags reader: snRNA-seq counts (``.h5ad``, 10x dir/``.h5``, or AnnData) plus coordinates.

    Without ``lr_reader`` the snRNA AnnData is returned with ``float64``
    ``obsm["spatial"]`` filled; with ``lr_reader`` and ``lr_path``, the
    long-read container is built, snRNA becomes ``mod["gene_sr"]``, and
    coordinates are attached to ``ldata`` and every modality.

    Parameters
    ----------
    snrna
        snRNA-seq ``.h5ad`` path, 10x directory/``.h5`` path, or in-memory AnnData.
    coords
        Per-cell coordinates file, DataFrame, or AnnData.
    lr_path, lr_reader, **lr_kwargs
        Optional long-read side; ``lr_path`` and ``lr_reader`` must be passed together.
    barcode_col, x_col, y_col, sep
        See :func:`attach_spatial`.
    platform
        Value stamped onto ``snrna.var["platform"]``.
    require_all_spots
        Raise when an snRNA cell lacks finite coordinates, or a long-read cell
        lacks a located snRNA nucleus; otherwise intersect.
    barcode_transform
        Optional callable applied to barcodes before matching.

    Returns
    -------
    AnnData (snRNA only) or LongData.
    """
    if (lr_path is None) != (lr_reader is None):
        msg = "lr_path and lr_reader must be passed together"
        raise ValueError(msg)

    if isinstance(snrna, AnnData):
        sn = snrna.copy()
    else:
        sn_path = Path(snrna)
        if sn_path.suffix.lower() == ".h5ad":
            sn = ad_mod.read_h5ad(sn_path)
        else:
            sn = read_10x_sr(sn_path, platform=platform)
    _check_unique_names(sn.obs_names, axis="obs", source="Slide-tags snRNA")

    table = _coords_table(coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col, sep=sep)
    if barcode_transform is not None:
        sn.obs_names = _transform_index(sn.obs_names, barcode_transform, source="Slide-tags snRNA")
        table = table.copy()
        table["barcode"] = _transform_index(
            pd.Index(table["barcode"]), barcode_transform, source="Slide-tags coords",
        ).to_numpy()

    xy = table.set_index("barcode")[["x", "y"]].reindex(sn.obs_names)
    arr = xy.to_numpy(dtype=np.float64)
    missing = ~(np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]))
    if missing.any():
        if require_all_spots:
            bad = list(xy.index[missing][:3])
            msg = f"{int(missing.sum())} snRNA cells have no finite coords (e.g. {bad!r})"
            raise ValueError(msg)
        if missing.all():
            msg = "no overlap between snRNA cells and finite rows of the coords table"
            raise ValueError(msg)
        sn = sn[~missing].copy()
        arr = arr[~missing]
    sn.obsm["spatial"] = arr
    sn.var["platform"] = platform

    if lr_reader is None:
        return sn

    ldata = _run_lr_reader(lr_reader, lr_path, lr_kwargs)
    if barcode_transform is not None:
        _transform_ldata_barcodes(ldata, barcode_transform)
    located = table[table["barcode"].isin(sn.obs_names)]
    ldata = _attach_spatial_frame(
        ldata, located, require_all=require_all_spots, what="located snRNA nucleus",
    )
    attach_gene_sr(ldata, sn, platform=platform)
    return ldata
