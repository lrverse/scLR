"""Joint spatial + long-read readers.

Spatial entry points share the same orchestration:

  1. Build the long-read :class:`LongData` via a caller-supplied LR
     reader (``read_flames``, ``read_sicelore``, ...). The caller
     decides which pipeline produced the LR matrices.
  2. Build the spatial side: ``scanpy.read_visium`` (Visium),
     direct coord-CSV (Slide-seq / Slide-tags), or
     ``stereopy`` (Stereo-seq).
  3. Merge the spatial side onto the :class:`LongData`:

     - The SR-companion gene matrix (when present) becomes
       ``mod["gene_sr"]`` via :func:`sclr.attach_gene_sr`.
     - The per-spot coords become ``obsm["spatial"]`` on every modality.
     - Tissue image + scale factors are stashed under
       ``uns["spatial"]`` (Visium only).

This module never invents data: when the spatial side carries fewer
spots than the LR side (or vice-versa), the intersection is taken
and missing rows are reported as ``ValueError`` rather than
silently zeroed — the caller decides whether to subset or harmonize
barcodes first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from lrdata import LongData, TranscriptCatalog
from sclr.core.readers import attach_gene_sr
from sclr._resolvers import gene_modality, mirror_obsm


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _coerce_coords_df(
    coords: pd.DataFrame | str | Path,
    *,
    barcode_col: str | None,
    x_col: str | None,
    y_col: str | None,
    sep: str = "\t",
) -> pd.DataFrame:
    """Load (or accept) a coords table and normalize to ``[barcode, x, y]``.

    The reader is lenient about column names but EXPLICIT about the
    resolution: caller-supplied ``barcode_col`` / ``x_col`` / ``y_col``
    wins; otherwise we try a fixed list of common names and raise if
    no unambiguous match is found.
    """
    if isinstance(coords, (str, Path)):
        path = Path(coords)
        if not path.exists():
            raise FileNotFoundError(f"coords file not found: {path}")
        # Compression auto-detected by pandas based on suffix.
        df = pd.read_csv(path, sep=sep)
    elif isinstance(coords, pd.DataFrame):
        df = coords.copy()
    else:
        raise ValueError(
            f"coords must be a DataFrame or file path; got {type(coords).__name__}."
        )

    bc = barcode_col or _pick_one_column(df, ("barcode", "cell", "spot_id", "cell_id"))
    xc = x_col or _pick_one_column(df, ("x", "imagerow", "row", "x_coord", "X"))
    yc = y_col or _pick_one_column(df, ("y", "imagecol", "col", "y_coord", "Y"))
    out = pd.DataFrame({
        "barcode": df[bc].astype(str).to_numpy(),
        "x": pd.to_numeric(df[xc], errors="raise").astype(float).to_numpy(),
        "y": pd.to_numeric(df[yc], errors="raise").astype(float).to_numpy(),
    })
    if out["barcode"].duplicated().any():
        n = int(out["barcode"].duplicated().sum())
        raise ValueError(
            f"coords table has {n} duplicate barcode rows. Deduplicate first."
        )
    return out


def _pick_one_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    """Pick the first column name from ``candidates`` present in ``df``.

    Raises if none match — we refuse to guess.
    """
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"coords table is missing all of {candidates!r}; "
        f"have {list(df.columns)!r}. Pass the column name explicitly "
        f"(e.g. `barcode_col=`, `x_col=`, `y_col=`)."
    )


def _attach_spatial(
    ldata: LongData,
    coords_df: pd.DataFrame,
    *,
    spatial_uns: dict[str, Any] | None = None,
    require_all: bool = True,
) -> LongData:
    """Attach (barcode → (x, y)) coords as ``obsm["spatial"]`` on every modality.

    Parameters
    ----------
    require_all
        When True (default), every ``ldata.mod["gene"].obs_name`` must have a
        row in ``coords_df``. Mismatches raise — silently dropping
        spots would hide data corruption. Set False to intersect (keep
        only cells with coords; remaining cells dropped from LongData).
    """
    coords_by_bc = dict(zip(coords_df["barcode"], zip(coords_df["x"], coords_df["y"])))
    cells = list(gene_modality(ldata).obs_names)
    missing = [c for c in cells if c not in coords_by_bc]
    if missing:
        if require_all:
            raise ValueError(
                f"_attach_spatial: {len(missing)} cells in LongData have no "
                f"coords row (first few: {missing[:3]!r}). "
                f"Either supply a complete coords table or pass "
                f"`require_all=False` to intersect."
            )
        keep = [c for c in cells if c in coords_by_bc]
        if not keep:
            raise ValueError(
                "_attach_spatial: no overlap between LongData cells and "
                "coords table."
            )
        ldata = _intersect_cells(ldata, keep)

    arr = np.asarray(
        [coords_by_bc[c] for c in gene_modality(ldata).obs_names], dtype=np.float64
    )
    gene_modality(ldata).obsm["spatial"] = arr
    mirror_obsm(ldata, "spatial")
    if spatial_uns is not None:
        ldata.uns["spatial"] = spatial_uns
    return ldata


def _intersect_cells(ldata: LongData, keep: list[str]) -> LongData:
    """Restrict every modality to the listed obs_names (preserving order)."""
    return ldata[keep, :].copy()


def _validate_lr_reader_result(obj: Any, reader_name: str) -> LongData:
    if not isinstance(obj, LongData):
        raise ValueError(
            f"{reader_name}: lr_reader must return a LongData; got "
            f"{type(obj).__name__}. Pass a callable like `sclr.read_flames` "
            f"or `sclr.read_isoquant`."
        )
    return obj


def _forwarded_contract_kwargs(
    *,
    catalog: "TranscriptCatalog | None",
    bam_path: "str | Path | None",
    sample_name: "str | None",
    sample_col: str,
    sample_meta: "Mapping[str, Any] | None",
) -> dict[str, Any]:
    """Pack LongData reader kwargs into a forwarding dict.

    Only includes entries whose value is non-default, so that an
    explicit ``lr_kwargs`` from the caller still wins via
    ``setdefault``. ``sample_col`` is forwarded only when it deviates
    from the default ``"sample_name"``.
    """
    out: dict[str, Any] = {}
    if catalog is not None:
        out["catalog"] = catalog
    if bam_path is not None:
        out["bam_path"] = bam_path
    if sample_name is not None:
        out["sample_name"] = sample_name
    if sample_col != "sample_name":
        out["sample_col"] = sample_col
    if sample_meta is not None:
        out["sample_meta"] = sample_meta
    return out


# ---------------------------------------------------------------------------
# 1) Visium + LR
# ---------------------------------------------------------------------------


def read_visium_lr(
    spaceranger_outs: str | Path,
    lr_path: str | Path,
    *,
    lr_reader: Callable[..., LongData],
    lr_kwargs: Mapping[str, Any] | None = None,
    library_id: str | None = None,
    sr_platform: str = "Illumina-Visium",
    count_file: str = "filtered_feature_bc_matrix.h5",
    load_images: bool = True,
    sr_strip_suffix: str | None = None,
    require_all_spots: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Joint 10x Visium (short-read) + long-read reader.

    Workflow:

      1. ``scanpy.read_visium(spaceranger_outs)`` reads the SR side
         (filtered_feature_bc_matrix.h5 + spatial/tissue_positions.csv
         + scalefactors.json + the hires/lowres images). Provides
         ``obsm["spatial"]`` (image coords) and ``uns["spatial"][lib]``.
      2. ``lr_reader(lr_path, **lr_kwargs)`` returns a :class:`LongData`
         with the long-read modalities.
      3. The SR matrix is attached as ``mod["gene_sr"]``.
      4. Spatial coords mirror to every modality; the tissue image +
         scalefactors stash on ``ldata.uns["spatial"]``.

    Parameters
    ----------
    spaceranger_outs
        Path to the Space Ranger ``outs/`` directory.
    lr_path
        Path forwarded to ``lr_reader``.
    lr_reader
        Callable returning a :class:`LongData` — typically one of the
        existing readers (``sclr.read_flames``, ``read_isoquant``,
        ``read_wf_single_cell``, ``read_scywalker``, ``read_sicelore``).
    lr_kwargs
        Forwarded to ``lr_reader`` (e.g. ``{"gtf": path, "build_catalog": True}``).
    library_id, count_file, load_images
        Forwarded to ``scanpy.read_visium``.
    sr_platform
        Stamped on ``mod["gene_sr"].var["platform"]``.
    sr_strip_suffix
        Literal suffix stripped from the Space Ranger barcodes before the
        short-read matrix is attached (e.g. ``"-1"`` when the long-read
        barcodes carry none). ``None`` (default) leaves them as read.
    require_all_spots
        When True, every LR cell must have a Visium spot; otherwise
        intersect.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Standard reader arguments, forwarded to ``lr_reader`` per the
        scLR Reader Contract; see :func:`read_flames`.

    Raises
    ------
    ImportError
        ``scanpy`` is not available.
    ValueError
        ``lr_reader`` returned a non-LongData, or cells have no overlap
        with Visium spots.
    """
    import scanpy as sc  # call-time

    spaceranger_outs = Path(spaceranger_outs)
    sr = sc.read_visium(
        spaceranger_outs,
        library_id=library_id,
        count_file=count_file,
        load_images=load_images,
    )
    sr.var_names_make_unique()

    merged_lr_kwargs = dict(lr_kwargs or {})
    for k, v in _forwarded_contract_kwargs(
        catalog=catalog, bam_path=bam_path, sample_name=sample_name,
        sample_col=sample_col, sample_meta=sample_meta,
    ).items():
        merged_lr_kwargs.setdefault(k, v)
    ldata = _validate_lr_reader_result(
        lr_reader(lr_path, **merged_lr_kwargs),
        reader_name="read_visium_lr",
    )

    if sr_strip_suffix:
        sr.obs_names = sr.obs_names.str.removesuffix(sr_strip_suffix)
    attach_gene_sr(ldata, sr, platform=sr_platform, intersect_cells=True)

    if "spatial" not in sr.obsm:
        raise ValueError(
            "read_visium_lr: scanpy.read_visium produced an AnnData "
            "without obsm['spatial']. Pass load_images=True and ensure "
            "Space Ranger output is complete."
        )
    coords_df = pd.DataFrame({
        "barcode": list(sr.obs_names),
        "x": np.asarray(sr.obsm["spatial"][:, 0], dtype=float),
        "y": np.asarray(sr.obsm["spatial"][:, 1], dtype=float),
    })
    spatial_uns = dict(sr.uns.get("spatial", {})) if "spatial" in sr.uns else None
    return _attach_spatial(
        ldata, coords_df,
        spatial_uns=spatial_uns,
        require_all=require_all_spots,
    )


# ---------------------------------------------------------------------------
# 2) Slide-seq + LR (Curio / Slide-seqV2)
# ---------------------------------------------------------------------------


def read_slide_seq_lr(
    coords: str | Path | pd.DataFrame,
    lr_path: str | Path,
    *,
    lr_reader: Callable[..., LongData],
    lr_kwargs: Mapping[str, Any] | None = None,
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str = ",",
    require_all_spots: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Joint Curio Slide-seq (V1/V2) + long-read reader.

    Slide-seq emits a per-bead "BeadLocations.csv" with ``barcode``,
    ``xcoord`` (or ``x``), ``ycoord`` (or ``y``). No image, no
    scalefactors. We honor that — ``uns["spatial"]`` stays empty.

    Parameters
    ----------
    coords
        Path to the bead-locations CSV (or a pre-loaded DataFrame).
    lr_path, lr_reader, lr_kwargs
        See :func:`read_visium_lr`.
    barcode_col, x_col, y_col
        Explicit column names; defaults pick from a small list of
        conventions (``barcode``, ``x``/``xcoord``, ``y``/``ycoord``).
    sep
        Field separator for the coords file. Default ``","`` (CSV).
        Use ``"\\t"`` for TSV.
    require_all_spots
        See :func:`read_visium_lr`.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to ``lr_reader``. Use
        ``lr_kwargs`` instead if you want to override the same kwarg
        with a different value per-reader.
    """
    coords_df = _coerce_coords_df(
        coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col, sep=sep
    )
    merged_lr_kwargs = dict(lr_kwargs or {})
    for k, v in _forwarded_contract_kwargs(
        catalog=catalog, bam_path=bam_path, sample_name=sample_name,
        sample_col=sample_col, sample_meta=sample_meta,
    ).items():
        merged_lr_kwargs.setdefault(k, v)
    ldata = _validate_lr_reader_result(
        lr_reader(lr_path, **merged_lr_kwargs),
        reader_name="read_slide_seq_lr",
    )
    return _attach_spatial(ldata, coords_df, require_all=require_all_spots)


# ---------------------------------------------------------------------------
# 3) Stereo-seq + LR (BGI)
# ---------------------------------------------------------------------------


def read_stereo_lr(
    coords: str | Path | pd.DataFrame,
    lr_path: str | Path,
    *,
    lr_reader: Callable[..., LongData],
    lr_kwargs: Mapping[str, Any] | None = None,
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str = "\t",
    require_all_spots: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> LongData:
    """Joint Stereo-seq (BGI) + long-read reader.

    Stereo-seq native format is GEM/GEF (binary); for that path we
    expect the caller to convert externally — see ``stereopy``. This
    reader takes the resulting per-bin coords TSV (columns
    ``barcode`` / ``x`` / ``y``, or your own names via ``*_col``)
    plus the LR matrix.

    Parameters
    ----------
    coords
        Per-spot coordinates — a delimited file (Stereo-seq ships TSV,
        hence the ``sep`` default) or an in-memory
        :class:`~pandas.DataFrame`.
    lr_path
        Path forwarded to ``lr_reader``.
    lr_reader
        Callable returning a :class:`LongData` — typically one of the
        ``sclr.read_*`` readers.
    lr_kwargs
        Extra keyword arguments for ``lr_reader``.
    barcode_col, x_col, y_col
        Column names in ``coords``. ``None`` auto-detects the usual
        spellings.
    sep
        Delimiter, when ``coords`` is a path.
    require_all_spots
        When True, every LR cell must have a coordinate; otherwise the
        two sides are intersected.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Forwarded to ``lr_reader``; see
        :func:`read_slide_seq_lr`.
    """
    coords_df = _coerce_coords_df(
        coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col, sep=sep
    )
    merged_lr_kwargs = dict(lr_kwargs or {})
    for k, v in _forwarded_contract_kwargs(
        catalog=catalog, bam_path=bam_path, sample_name=sample_name,
        sample_col=sample_col, sample_meta=sample_meta,
    ).items():
        merged_lr_kwargs.setdefault(k, v)
    ldata = _validate_lr_reader_result(
        lr_reader(lr_path, **merged_lr_kwargs),
        reader_name="read_stereo_lr",
    )
    return _attach_spatial(ldata, coords_df, require_all=require_all_spots)


# ---------------------------------------------------------------------------
# 4) Slide-tags (snRNA-seq + DBSCAN-derived bead coords)
# ---------------------------------------------------------------------------


def read_slide_tags(
    snrna_h5ad: str | Path,
    coords: str | Path | pd.DataFrame,
    *,
    lr_path: str | Path | None = None,
    lr_reader: Callable[..., LongData] | None = None,
    lr_kwargs: Mapping[str, Any] | None = None,
    sr_platform: str = "10x-snRNA",
    barcode_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    sep: str = ",",
    sr_strip_suffix: str | None = None,
    require_all_spots: bool = False,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
):
    """Slide-tags adapter.

    Accepts a standard snRNA-seq h5ad plus per-cell spatial coordinates
    in two modes:

    1. **SR-only** (``lr_reader=None``): returns an :class:`anndata.AnnData`
       — the snRNA-seq matrix with ``obsm["spatial"]`` populated. Use
       this when the LR side hasn't been produced yet; LR can be
       layered in later with :func:`attach_gene_sr` semantics inverted
       (i.e. the snRNA AnnData *is* ``mod["gene_sr"]``).

    2. **LR-joined** (``lr_reader`` supplied): runs the LR reader,
       attaches the snRNA AnnData as ``mod["gene_sr"]``, and mirrors
       coords. Returns :class:`LongData`.

    Parameters
    ----------
    snrna_h5ad
        Path to the snRNA-seq ``.h5ad``.
    coords
        Per-cell spatial coordinates — a delimited file or an in-memory
        :class:`~pandas.DataFrame`. Slide-tags gives coordinates per
        *cell*, not per capture spot, which is why they arrive
        separately instead of inside the matrix.
    lr_path, lr_reader, lr_kwargs
        The long-read side: a path, one of the ``sclr.read_*``
        callables, and extra keyword arguments for it. Supplying
        ``lr_reader`` is what switches the return type from
        :class:`~anndata.AnnData` to :class:`~sclr.LongData`.
    sr_platform
        Platform label recorded on the short-read modality.
    barcode_col, x_col, y_col
        Column names in ``coords``. ``None`` auto-detects the usual
        spellings.
    sep
        Delimiter, when ``coords`` is a path.
    sr_strip_suffix
        Literal suffix stripped from the snRNA barcodes before the matrix
        is attached to the long-read container (e.g. ``"-1"`` when the
        long-read barcodes carry none). ``None`` (default) leaves them.
    require_all_spots
        Raise when a cell in the matrix has no coordinate. The default
        keeps the run going and drops them — Slide-tags routinely
        fails to place a fraction of cells.
    catalog, bam_path, sample_name, sample_col, sample_meta
        Standard reader arguments, forwarded to the LR reader; they do
        nothing in SR-only mode.

    Returns
    -------
    AnnData | LongData
        Type depends on whether ``lr_reader`` is supplied.
    """
    import anndata as ad

    snrna = ad.read_h5ad(str(snrna_h5ad))
    coords_df = _coerce_coords_df(
        coords, barcode_col=barcode_col, x_col=x_col, y_col=y_col, sep=sep
    )
    coords_by_bc = dict(zip(coords_df["barcode"], zip(coords_df["x"], coords_df["y"])))
    snrna_cells = list(snrna.obs_names)
    missing = [c for c in snrna_cells if c not in coords_by_bc]
    if missing:
        if require_all_spots:
            raise ValueError(
                f"read_slide_tags: {len(missing)} snRNA cells have no "
                f"coords. Either drop them upstream or pass "
                f"require_all_spots=False to intersect."
            )
        keep = [c for c in snrna_cells if c in coords_by_bc]
        if not keep:
            raise ValueError(
                "read_slide_tags: no overlap between snRNA cells and coords."
            )
        snrna = snrna[keep].copy()
    coords_arr = np.asarray(
        [coords_by_bc[c] for c in snrna.obs_names], dtype=np.float64
    )
    snrna.obsm["spatial"] = coords_arr
    snrna.var["platform"] = sr_platform

    if lr_reader is None:
        return snrna

    if lr_path is None:
        raise ValueError(
            "read_slide_tags: `lr_reader` supplied without `lr_path`. "
            "Pass both or neither."
        )
    merged_lr_kwargs = dict(lr_kwargs or {})
    for k, v in _forwarded_contract_kwargs(
        catalog=catalog, bam_path=bam_path, sample_name=sample_name,
        sample_col=sample_col, sample_meta=sample_meta,
    ).items():
        merged_lr_kwargs.setdefault(k, v)
    ldata = _validate_lr_reader_result(
        lr_reader(lr_path, **merged_lr_kwargs),
        reader_name="read_slide_tags",
    )
    if sr_strip_suffix:
        snrna.obs_names = snrna.obs_names.str.removesuffix(sr_strip_suffix)
    attach_gene_sr(ldata, snrna, platform=sr_platform, intersect_cells=True)
    coords_for_lr = pd.DataFrame({
        "barcode": list(snrna.obs_names),
        "x": np.asarray(snrna.obsm["spatial"][:, 0]),
        "y": np.asarray(snrna.obsm["spatial"][:, 1]),
    })
    return _attach_spatial(ldata, coords_for_lr, require_all=require_all_spots)
