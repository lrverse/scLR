"""``sclr.read_10x_sr`` and ``sclr.attach_gene_sr``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.core._reader_utils import (
    _check_unique_names,
    _find,
    _gz,
    _read_mtx_triplet,
    _read_str_tsv,
    _validate_matrix_values,
)

_BIN_NUM_RE = re.compile(r"^(\d+)um$")


def _to_str_array(arr: np.ndarray) -> np.ndarray:
    return np.char.decode(arr, "utf-8") if arr.dtype.kind == "S" else arr.astype(str)


def _decode_attr(val: Any) -> Any:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    if isinstance(val, np.ndarray) and val.dtype.kind == "S":
        return [x.decode("utf-8") for x in val.tolist()]
    return val


def _resolve_10x_bin_dir(path: Path, bin_size: str | None) -> Path:
    """Resolve a Visium HD ``binned_outputs/square_<bin_size>/`` directory when requested."""
    if bin_size is None:
        return path
    m = _BIN_NUM_RE.match(bin_size)
    candidates = [bin_size]
    if m is not None:
        candidates.append(f"square_{int(m.group(1)):03d}um")
    elif not bin_size.startswith("square_"):
        candidates.append(f"square_{bin_size}")

    for base in (path / "binned_outputs", path):
        for name in candidates:
            cand = base / name
            if cand.is_dir():
                return cand
    avail = (
        sorted(p.name for p in (path / "binned_outputs").iterdir() if p.is_dir())
        if (path / "binned_outputs").is_dir()
        else []
    )
    msg = f"Visium HD bin_size={bin_size!r} not found under {path} (available: {avail!r})"
    raise FileNotFoundError(msg)


def _find_matrix_under(directory: Path, *, use_filtered: bool, sample_prefix: bool = False) -> Path | None:
    """Find ``[sample_]{filtered,raw}_feature_bc_matrix[.h5]`` under ``directory`` (preferring ``.h5``)."""
    stem = ("filtered" if use_filtered else "raw") + "_feature_bc_matrix"
    names = [f"sample_{stem}", stem] if sample_prefix else [stem, f"sample_{stem}"]
    for base in names:
        h5 = directory / f"{base}.h5"
        if h5.is_file():
            return h5
        mex = directory / base
        if mex.is_dir() and _find(mex, *_gz("matrix.mtx")) is not None:
            return mex
    return None


def _resolve_10x_source(
    path: Path, *, use_filtered: bool, sample: str | None, bin_size: str | None,
) -> Path:
    """Resolve a 10x `.h5` file or MEX directory across Cell Ranger count/multi & Space Ranger."""
    if path.is_file():
        return path
    if not path.is_dir():
        msg = f"10x path not found: {path}"
        raise FileNotFoundError(msg)

    work = _resolve_10x_bin_dir(path, bin_size)
    if _find(work, *_gz("matrix.mtx")) is not None:
        return work

    direct = _find_matrix_under(work, use_filtered=use_filtered)
    if direct is not None:
        return direct

    # Cell Ranger multi: outs/per_sample_outs/<sample>/[count/]sample_{filtered,raw}_feature_bc_matrix
    pso = work / "per_sample_outs"
    if pso.is_dir():
        if sample is not None:
            sample_dir = pso / sample
            if not sample_dir.is_dir():
                avail = sorted(p.name for p in pso.iterdir() if p.is_dir())
                msg = f"sample={sample!r} not found under {pso} (available: {avail!r})"
                raise FileNotFoundError(msg)
        else:
            dirs = sorted(p for p in pso.iterdir() if p.is_dir())
            if len(dirs) != 1:
                msg = f"found {len(dirs)} samples under {pso}: {[d.name for d in dirs]!r}; pass sample="
                raise (FileNotFoundError if not dirs else ValueError)(msg)
            sample_dir = dirs[0]

        for cand_dir in (sample_dir, sample_dir / "count"):
            if cand_dir.is_dir():
                hit = _find_matrix_under(cand_dir, use_filtered=use_filtered, sample_prefix=True)
                if hit is not None:
                    return hit

    if not use_filtered and (work / "multi" / "count").is_dir():
        hit = _find_matrix_under(work / "multi" / "count", use_filtered=False)
        if hit is not None:
            return hit

    stem = "filtered_feature_bc_matrix" if use_filtered else "raw_feature_bc_matrix"
    msg = (
        f"{work / stem}[.h5] not found; pass use_filtered={not use_filtered}, "
        "a sample= for cellranger multi, bin_size= for Visium HD, or the MEX/.h5 path directly"
    )
    raise FileNotFoundError(msg)


def _collect_h5_datasets(group: h5py.Group) -> dict[str, np.ndarray]:
    dsets: dict[str, np.ndarray] = {}
    for k, v in group.items():
        if isinstance(v, h5py.Dataset):
            dsets[k] = v[()]
        elif isinstance(v, h5py.Group):
            dsets.update(_collect_h5_datasets(v))
    return dsets


def _read_10x_h5(
    path: Path, *, genome: str | None, gex_only: bool,
) -> tuple[AnnData, dict[str, Any]]:
    """Read a 10x Cell Ranger / Space Ranger HDF5 matrix, always indexed by ``gene_ids``."""
    with h5py.File(path, "r") as f:
        attrs = {k: _decode_attr(v) for k, v in f.attrs.items()}
        if "matrix" in f:
            mat_grp = f["matrix"]
            if "features" not in mat_grp:
                msg = f"{path}: 10x v3 HDF5 has no '/matrix/features' group"
                raise ValueError(msg)
            dsets = _collect_h5_datasets(mat_grp)
            n_vars, n_obs = (int(x) for x in dsets["shape"])
            data = np.asarray(dsets["data"], dtype=np.float32)
            _validate_matrix_values(data, source=str(path))
            X = sp.csr_matrix(
                (data, dsets["indices"], dsets["indptr"]),
                shape=(n_obs, n_vars),
                dtype=np.float32,
            )
            X.eliminate_zeros()

            obs_df = pd.DataFrame(index=pd.Index(_to_str_array(dsets["barcodes"])))
            if "filtered_barcodes" in mat_grp:
                obs_df["filtered_barcodes"] = dsets["filtered_barcodes"].astype(bool)

            feat_grp = mat_grp["features"]
            var_index = pd.Index(_to_str_array(dsets["id"]))
            var_dict: dict[str, Any] = {
                "gene_name": _to_str_array(dsets["name"]),
                "feature_types": _to_str_array(dsets["feature_type"]),
            }
            if "gene_id" in dsets:
                var_dict["gene_id"] = _to_str_array(dsets["gene_id"])
            skip_keys = {"id", "name", "feature_type", "gene_id", "_all_tag_keys"}
            for key, item in feat_grp.items():
                if isinstance(item, h5py.Dataset) and key not in skip_keys:
                    arr = dsets[key]
                    var_dict[key] = arr.astype(bool) if item.dtype.kind == "b" else _to_str_array(arr)
            ad = AnnData(X=X, obs=obs_df, var=pd.DataFrame(var_dict, index=var_index))
        else:
            genomes = list(f.keys())
            if genome is None:
                if len(genomes) != 1:
                    msg = (
                        f"{path}: legacy 10x HDF5 contains {len(genomes)} genomes "
                        f"({genomes!r}); pass genome="
                    )
                    raise ValueError(msg)
                target_genome = genomes[0]
            elif genome not in genomes:
                msg = f"{path}: genome={genome!r} not found (available: {genomes!r})"
                raise ValueError(msg)
            else:
                target_genome = genome
            dsets = _collect_h5_datasets(f[target_genome])
            n_vars, n_obs = (int(x) for x in dsets["shape"])
            data = np.asarray(dsets["data"], dtype=np.float32)
            _validate_matrix_values(data, source=str(path))
            X = sp.csr_matrix(
                (data, dsets["indices"], dsets["indptr"]),
                shape=(n_obs, n_vars),
                dtype=np.float32,
            )
            X.eliminate_zeros()
            ad = AnnData(
                X=X,
                obs=pd.DataFrame(index=pd.Index(_to_str_array(dsets["barcodes"]))),
                var=pd.DataFrame(
                    {"gene_name": _to_str_array(dsets["gene_names"])},
                    index=pd.Index(_to_str_array(dsets["genes"])),
                ),
            )

    if genome is not None and "genome" in ad.var.columns:
        if genome not in set(ad.var["genome"].astype(str)):
            avail = sorted(ad.var["genome"].astype(str).unique().tolist())
            msg = f"{path}: genome={genome!r} not found (available: {avail!r})"
            raise ValueError(msg)
        ad = ad[:, ad.var["genome"] == genome].copy()
    if gex_only and "feature_types" in ad.var.columns:
        ad = ad[:, ad.var["feature_types"] == "Gene Expression"].copy()

    _check_unique_names(ad.obs_names, axis="obs", source=str(path))
    _check_unique_names(ad.var_names, axis="var", source=str(path))
    return ad, attrs


def _read_10x_mex(directory: Path, *, gex_only: bool) -> AnnData:
    """Read a 10x v2/v3 MEX directory, indexed by ``gene_ids``."""
    mtx = _find(directory, *_gz("matrix.mtx"))
    barcodes = _find(directory, *_gz("barcodes.tsv"))
    features = _find(directory, *_gz("features.tsv", "genes.tsv"))
    if mtx is None or barcodes is None or features is None:
        missing = [
            name for name, hit in (
                ("matrix.mtx[.gz]", mtx),
                ("barcodes.tsv[.gz]", barcodes),
                ("features.tsv[.gz]", features),
            )
            if hit is None
        ]
        msg = f"10x MEX triplet incomplete under {directory}: missing {missing}"
        raise FileNotFoundError(msg)

    ad = _read_mtx_triplet(
        mtx, barcodes, features, feature_col=0, orientation="features_by_cells",
    )
    feats = _read_str_tsv(features)
    if feats.shape[1] >= 2:
        ad.var["gene_name"] = feats[1].to_numpy()
    if feats.shape[1] >= 3:
        ad.var["feature_types"] = feats[2].to_numpy()
    if gex_only and "feature_types" in ad.var.columns:
        ad = ad[:, ad.var["feature_types"] == "Gene Expression"].copy()
    return ad


def _read_10x_counts(
    path: Path,
    *,
    use_filtered: bool = True,
    sample: str | None = None,
    bin_size: str | None = None,
    genome: str | None = None,
    gex_only: bool = True,
) -> tuple[AnnData, dict[str, Any]]:
    """Shared internal 10x loader returning ``(adata, h5_attrs)`` for ``read_10x_sr`` & ``read_visium_lr``."""
    src = _resolve_10x_source(path, use_filtered=use_filtered, sample=sample, bin_size=bin_size)
    if src.is_file():
        return _read_10x_h5(src, genome=genome, gex_only=gex_only)
    return _read_10x_mex(src, gex_only=gex_only), {}


def read_10x_sr(
    path: str | Path,
    *,
    use_filtered: bool = True,
    sample: str | None = None,
    bin_size: str | None = None,
    genome: str | None = None,
    gex_only: bool = True,
    platform: str | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> AnnData:
    """Read a 10x Cell Ranger or Space Ranger count matrix (``.h5`` or MEX) into an AnnData.

    Handles standard ``outs/{filtered,raw}_feature_bc_matrix[.h5]``, Cell Ranger
    ``multi`` ``outs/per_sample_outs/<sample>/[count/]sample_*``, Space Ranger
    Visium HD ``outs/binned_outputs/square_<bin_size>/``, or a direct ``.h5`` /
    MEX path. Always indexes ``var_names`` by gene ID (matching ``mod["gene"]``
    and :class:`~lrdata.TranscriptCatalog`) with symbols in ``var["gene_name"]``
    and 10x modality labels in ``var["feature_types"]``.

    Parameters
    ----------
    path
        Cell Ranger / Space Ranger ``outs/`` directory, a MEX directory, or a ``.h5`` file.
    use_filtered
        Read ``filtered_feature_bc_matrix`` (default) or ``raw_feature_bc_matrix``.
    sample
        Sample directory under ``per_sample_outs/`` for ``cellranger multi``
        (auto-detected when unique).
    bin_size
        Visium HD bin size under ``binned_outputs/`` (e.g. ``"008um"`` or ``"8um"``).
    genome
        Optional genome filter for multi-genome 10x ``.h5`` files.
    gex_only
        Keep only ``feature_types == "Gene Expression"`` rows (default ``True``).
    platform
        Optional value stamped onto ``var["platform"]``.
    sample_name, sample_col
        When given, stamped onto ``obs[sample_col]``.

    Returns
    -------
    AnnData indexed by gene ID, with ``obs["raw_barcode"]``, ``var["gene_name"]``
    and (when present) ``var["feature_types"]``.
    """
    ad, _ = _read_10x_counts(
        Path(path),
        use_filtered=use_filtered,
        sample=sample,
        bin_size=bin_size,
        genome=genome,
        gex_only=gex_only,
    )
    if platform is not None:
        ad.var["platform"] = platform
    ad.obs["raw_barcode"] = list(ad.obs_names)
    if sample_name is not None:
        ad.obs[sample_col] = sample_name
    return ad


def attach_gene_sr(
    ldata: LongData,
    sr_adata: AnnData,
    *,
    platform: str | None = None,
) -> AnnData:
    """Attach a short-read gene matrix as ``ldata.mod["gene_sr"]``.

    Cells are matched by ``obs_names``. Every cell of ``ldata`` needs a
    short-read row, since a cell the short-read library did not measure
    has no short-read counts, not zero counts: subset the container to
    the short-read cells first. Cells only in ``sr_adata`` are dropped;
    its ``obs`` / ``obsm`` (scirpy's ``obsm["airr"]`` included) come along.
    If ``mod["gene"]`` already carries ``obsm["spatial"]`` and ``sr_adata``
    does not, the coordinates are mirrored onto ``mod["gene_sr"]``.

    Parameters
    ----------
    ldata
        Target container.
    sr_adata
        Cells × genes short-read matrix whose ``obs_names`` already use
        ``ldata``'s barcode form.
    platform
        When given, stamped onto ``var["platform"]``.

    Returns
    -------
    The attached modality (``ldata.mod["gene_sr"]``).

    Raises
    ------
    ValueError
        ``sr_adata.obs_names`` has duplicates or a cell of ``ldata`` has no short-read row.
    """
    _check_unique_names(sr_adata.obs_names, axis="obs", source="sr_adata")
    gene = gene_modality(ldata)
    ref_cells = gene.obs_names
    missing = ref_cells.difference(sr_adata.obs_names)
    if len(missing):
        msg = (
            f"{len(missing)} of {len(ref_cells)} cells of mod['gene'] have no short-read row "
            f"(e.g. {list(missing[:2])!r}; short-read cells look like {list(sr_adata.obs_names[:2])!r}); "
            "subset the container to the short-read cells first"
        )
        raise ValueError(msg)
    sr = sr_adata[ref_cells].copy()
    if platform is not None:
        sr.var["platform"] = platform
    if "spatial" in gene.obsm and "spatial" not in sr.obsm:
        coords = gene.obsm["spatial"]
        sr.obsm["spatial"] = coords.copy() if hasattr(coords, "copy") else coords
    ldata.mod["gene_sr"] = sr
    return sr
