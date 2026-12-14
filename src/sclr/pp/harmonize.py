"""Barcode and feature-id harmonization across modalities and samples."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr.pp._mudata_utils import safe_update

# Anchored on an Ensembl accession so clone-based symbols such as
# ``AC079680.2`` are never treated as versioned ids.
_ENSEMBL_VERSION = re.compile(r"^(ENS[A-Z]*[GT]\d+)\.\d+$")

#: Modalities whose ``var_names`` are the catalog's own feature ids.
_CATALOG_KEYED = ("gene", "transcript", "junction", "event")

#: Modality ``var`` foreign keys rewritten together with the ids they point at.
_VAR_ID_COLUMNS = ("gene_id", "tx_id", "transcript_id")

#: Layers that are ratios/proportions/scores rather than additive counts.
_NON_ADDITIVE_LAYERS = frozenset({
    "proportion", "full_length_ratio", "utr3_length", "psi_imputed", "psi_missing_mask",
})


def harmonize_barcodes(
    ldata: LongData,
    *,
    strip_suffix: str | None = None,
    add_suffix: str | None = None,
    modalities: Iterable[str] | None = None,
    copy: bool = False,
) -> LongData | None:
    """Strip and/or append a literal suffix on ``obs_names``.

    Parameters
    ----------
    ldata
        Target container.
    strip_suffix
        Removed from barcodes that end with it (applied first).
    add_suffix
        Appended to every barcode.
    modalities
        Modalities to rename; ``None`` renames all. Every modality must
        end up with the same barcode set and order.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    if strip_suffix is None and add_suffix is None:
        msg = "pass at least one of strip_suffix / add_suffix"
        raise ValueError(msg)
    if strip_suffix is not None and (not isinstance(strip_suffix, str) or not strip_suffix):
        msg = f"strip_suffix must be a non-empty string, got {strip_suffix!r}"
        raise ValueError(msg)
    if add_suffix is not None and (not isinstance(add_suffix, str) or not add_suffix):
        msg = f"add_suffix must be a non-empty string, got {add_suffix!r}"
        raise ValueError(msg)

    targets = list(ldata.mod) if modalities is None else list(dict.fromkeys(modalities))
    if not targets:
        msg = "modalities must be non-empty"
        raise ValueError(msg)
    absent = [m for m in targets if m not in ldata.mod]
    if absent:
        msg = f"modalities {absent} not present; available: {sorted(ldata.mod)}"
        raise ValueError(msg)

    renamed: dict[str, pd.Index] = {}
    for name in targets:
        index = ldata.mod[name].obs_names
        if strip_suffix:
            index = index.str.removesuffix(strip_suffix)
        if add_suffix:
            index = index + add_suffix
        if (index == "").any():
            msg = f"the rename leaves empty obs_names on modality {name!r}"
            raise ValueError(msg)
        if index.has_duplicates:
            msg = f"the rename makes modality {name!r} obs_names non-unique (e.g. {list(index[index.duplicated()][:3])!r})"
            raise ValueError(msg)
        renamed[name] = index

    # Validate post-rename alignment across all modalities before any mutation.
    all_mods = list(ldata.mod)
    ref_name = all_mods[0]
    ref_post = renamed.get(ref_name, ldata.mod[ref_name].obs_names)
    for name in all_mods[1:]:
        post = renamed.get(name, ldata.mod[name].obs_names)
        if not post.equals(ref_post):
            msg = (
                f"renaming {targets!r} would leave modalities out of alignment: "
                f"{name!r} obs_names would not match {ref_name!r}"
            )
            raise ValueError(msg)

    if copy:
        ldata = ldata.copy()

    # Keep global ldata.obs columns (sample_name, raw_barcode, ...) aligned through update().
    ref_target = targets[0]
    old_to_new = dict(zip(ldata.mod[ref_target].obs_names.tolist(), renamed[ref_target].tolist(), strict=True))
    new_global_idx = pd.Index(
        [old_to_new.get(bc, bc) for bc in ldata._obs.index],
        name=ldata._obs.index.name,
    )
    obs_idx = None
    if not new_global_idx.equals(ref_post):
        cand = new_global_idx.get_indexer(ref_post)
        if (cand >= 0).all():
            obs_idx = cand

    ldata._obs.index = new_global_idx
    for name, index in renamed.items():
        ldata.mod[name].obs_names = index
    safe_update(ldata, obs_idx=obs_idx, preserve_obs=True, preserve_var=False)
    return ldata if copy else None


def _strip_ensembl_version(feature_id: str) -> str:
    m = _ENSEMBL_VERSION.match(str(feature_id))
    return m.group(1) if m else str(feature_id)


def _transform_column(values: pd.Series, transform: Callable[[str], str]) -> pd.Series:
    """Map ``transform`` over the string entries of an id column.

    NaN / non-string entries and a categorical dtype are kept.
    """
    out = values.astype(object).map(lambda v: transform(v) if isinstance(v, str) else v)
    return out.astype("category") if isinstance(values.dtype, pd.CategoricalDtype) else out


def _transform_names(names: pd.Index, transform: Callable[[str], str], *, where: str) -> list[str]:
    out = [transform(v) for v in names]
    bad = [v for v in out if not isinstance(v, str) or not v]
    if bad:
        msg = f"transform returned non-string or empty id(s) for {where} (e.g. {bad[:3]!r})"
        raise ValueError(msg)
    return out


def harmonize_ids(
    ldata: LongData,
    *,
    transform: Callable[[str], str] | None = None,
    modalities: Iterable[str] | None = None,
    copy: bool = False,
) -> LongData | None:
    """Rewrite feature ids through ``transform`` in the catalog and every modality.

    Features of a modality that map to the same id are summed (``X`` and
    every layer; ``varm`` / ``varp`` are dropped with a warning), and
    ``var`` foreign keys (``gene_id`` / ``tx_id`` / ``transcript_id``) are
    rewritten alongside. The catalog must stay one row per feature.

    Parameters
    ----------
    ldata
        Target container.
    transform
        Id → canonical id; the default strips an Ensembl version suffix
        (``ENSMUSG….3`` → ``ENSMUSG…``) and leaves every other id alone.
    modalities
        Modalities to rewrite; ``None`` rewrites all. A catalog-keyed
        modality (``gene`` / ``transcript`` / ``junction`` / ``event``)
        cannot be skipped while a catalog is attached.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    transform = transform or _strip_ensembl_version
    targets = list(ldata.mod) if modalities is None else list(dict.fromkeys(modalities))
    if not targets:
        msg = "modalities must be non-empty"
        raise ValueError(msg)
    absent = [m for m in targets if m not in ldata.mod]
    if absent:
        msg = f"modalities {absent} not present; available: {sorted(ldata.mod)}"
        raise ValueError(msg)
    if ldata.catalog is not None:
        skipped = [m for m in _CATALOG_KEYED if m in ldata.mod and m not in targets]
        if skipped:
            msg = f"the catalog is rewritten in full, so catalog-keyed modalities {skipped} cannot be skipped"
            raise ValueError(msg)

    # Validate catalog indices and transformed modality names before mutating anything.
    cat_indices = _validate_catalog_indices(ldata.catalog, transform) if ldata.catalog is not None else None
    transformed_vars = {
        name: _transform_names(ldata.mod[name].var_names, transform, where=f"mod[{name!r}].var_names")
        for name in targets
    }

    if copy:
        ldata = ldata.copy()
    if ldata.catalog is not None and cat_indices is not None:
        _apply_catalog_ids(ldata.catalog, transform, *cat_indices)

    # Phase 1: sum features that collapse onto one id, keeping their old
    # names so the container sees a pure filter. Phase 2: rename. MuData
    # cannot reconcile a filter and a rename in one update.
    collapsed = False
    for name in targets:
        ad = ldata.mod[name]
        new_names = transformed_vars[name]
        if len(set(new_names)) != len(new_names):
            dict.__setitem__(ldata.mod, name, _collapse_modality(ad, new_names))
            collapsed = True
    if collapsed:
        safe_update(ldata, preserve_obs=True, preserve_var=False)
    for name in targets:
        ad = ldata.mod[name]
        ad.var_names = pd.Index(_transform_names(ad.var_names, transform, where=f"mod[{name!r}].var_names"))
        for col in _VAR_ID_COLUMNS:
            if col in ad.var.columns:
                ad.var[col] = _transform_column(ad.var[col], transform)
    safe_update(ldata, preserve_obs=True, preserve_var=False)
    return ldata if copy else None


def _validate_catalog_indices(catalog, transform: Callable[[str], str]) -> tuple[pd.Index, pd.Index]:
    def checked(df: pd.DataFrame, what: str) -> pd.Index:
        new = pd.Index(_transform_names(df.index, transform, where=f"catalog.{what}.index"), name=df.index.name)
        if new.has_duplicates:
            msg = (
                f"the transform collapses distinct catalog {what} onto "
                f"{list(new[new.duplicated()].unique()[:3])!r}; deduplicate the annotation first"
            )
            raise ValueError(msg)
        return new

    return checked(catalog.genes, "genes"), checked(catalog.transcripts, "transcripts")


def _apply_catalog_ids(
    catalog, transform: Callable[[str], str], gene_index: pd.Index, tx_index: pd.Index,
) -> None:
    catalog.genes.index = gene_index
    catalog.transcripts.index = tx_index
    catalog.transcripts["gene_id"] = _transform_column(catalog.transcripts["gene_id"], transform)
    catalog.exons["tx_id"] = _transform_column(catalog.exons["tx_id"], transform)
    for table in (catalog.cds, catalog.utr):
        if table is not None:
            table["tx_id"] = _transform_column(table["tx_id"], transform)
    if "gene_id" in catalog.junctions.columns:
        catalog.junctions["gene_id"] = _transform_column(catalog.junctions["gene_id"], transform)
    if "gene_ids_all" in catalog.junctions.columns:
        catalog.junctions["gene_ids_all"] = catalog.junctions["gene_ids_all"].map(
            lambda ids: [transform(g) if isinstance(g, str) else g for g in ids]
            if isinstance(ids, (list, tuple, np.ndarray))
            else ids
        )
    if catalog.events is not None and "gene_id" in catalog.events.columns:
        catalog.events["gene_id"] = _transform_column(catalog.events["gene_id"], transform)


def _sum_columns(mat, reducer: sp.csr_matrix):
    """Right-multiply ``mat @ reducer`` preserving sparsity and floating dtype."""
    if hasattr(mat, "to_memory"):
        mat = mat.to_memory()
    is_sparse = sp.issparse(mat)
    out_dt = mat.dtype if np.issubdtype(mat.dtype, np.floating) else np.float64
    red = reducer.astype(out_dt, copy=False)
    if is_sparse:
        return (mat.tocsr(copy=False).astype(out_dt, copy=False) @ red).tocsr()
    return np.asarray(np.asarray(mat, dtype=out_dt) @ red, dtype=out_dt)


def _collapse_modality(adata: AnnData, new_names: list[str]) -> AnnData:
    """Sum the columns that share a post-transform id.

    The first occurrence's ``var`` row is kept under its pre-transform name.
    """
    codes, uniq = pd.factorize(np.asarray(new_names, dtype=object), sort=False)
    reducer = sp.csr_matrix(
        (np.ones(codes.size, dtype=np.float64), (np.arange(codes.size), codes)),
        shape=(codes.size, len(uniq)),
    )
    first = np.unique(codes, return_index=True)[1]
    if "log1p" in adata.uns:
        warnings.warn(
            "collapsing features on a log1p-transformed matrix sums log values rather than counts",
            UserWarning, stacklevel=3,
        )
    non_add = sorted(k for k in adata.layers if k in _NON_ADDITIVE_LAYERS)
    if non_add:
        warnings.warn(
            f"summing non-additive layer(s) {non_add!r} across collapsed features; recompute them afterwards",
            UserWarning, stacklevel=3,
        )
    if len(adata.varm) or len(adata.varp):
        warnings.warn(
            "features collapsed after the id transform; varm / varp cannot be summed and were dropped",
            UserWarning, stacklevel=3,
        )
    return AnnData(
        X=None if adata.X is None else _sum_columns(adata.X, reducer),
        obs=adata.obs.copy(),
        var=adata.var.iloc[np.sort(first)].copy(),
        layers={k: _sum_columns(v, reducer) for k, v in adata.layers.items()},
        obsm=dict(adata.obsm),
        obsp=dict(adata.obsp),
        uns=dict(adata.uns),
    )


def qualify_modality_ids(
    ldata: LongData, modality: str, *, prefix: str, copy: bool = False,
) -> LongData | None:
    """Prefix one modality's ``var_names`` to keep them globally unique for :func:`sclr.concat`.

    This is for two modalities sharing a namespace (``gene`` / ``gene_sr``).

    A catalog-keyed modality cannot be prefixed while a catalog is
    attached; use :func:`harmonize_ids` to re-namespace both together.
    """
    if not isinstance(prefix, str) or not prefix:
        msg = f"prefix must be a non-empty string, got {prefix!r}"
        raise ValueError(msg)
    ad = ldata.require(modality)
    if modality in _CATALOG_KEYED and ldata.catalog is not None:
        msg = f"{modality!r} is keyed by the attached catalog; qualify the companion modality instead"
        raise ValueError(msg)
    if copy:
        ldata = ldata.copy()
        ad = ldata.mod[modality]
    ad.var_names = prefix + ad.var_names
    safe_update(ldata, preserve_obs=True, preserve_var=False)
    return ldata if copy else None


def harmonize_junction_ids(
    ldata: LongData,
    *,
    start_offset: int = -1,
    end_offset: int = 1,
    copy: bool = False,
) -> LongData | None:
    """Rename exon-boundary-keyed junction ids to the catalog's intron-span ids.

    Each catalog junction's id is rebuilt as
    ``chrom:(start + start_offset)-(end + end_offset):strand`` from its own
    coordinates; ``mod["junction"].var_names`` equal to a rebuilt id are
    renamed to the catalog id, the rest are left unchanged.

    Parameters
    ----------
    ldata
        Container with ``mod["junction"]`` and a catalog.
    start_offset, end_offset
        The external convention's shift; the defaults match SUPPA2-style
        ``chrom:exon_end-exon_start:strand`` exon-boundary keys.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    if ldata.catalog is None:
        msg = "ldata.catalog is required"
        raise ValueError(msg)
    jc = ldata.require("junction")
    j = ldata.catalog.junctions
    req_cols = {"chrom", "start", "end", "strand"}
    missing_cols = sorted(req_cols - set(j.columns))
    if missing_cols:
        msg = f"catalog.junctions is missing required column(s): {missing_cols}"
        raise ValueError(msg)
    if j[["chrom", "start", "end", "strand"]].isna().any().any():
        msg = "catalog.junctions contains missing chrom/start/end/strand coordinates"
        raise ValueError(msg)

    shifted = (
        j["chrom"].astype(str) + ":" + (j["start"].astype(np.int64) + int(start_offset)).astype(str)
        + "-" + (j["end"].astype(np.int64) + int(end_offset)).astype(str) + ":" + j["strand"].astype(str)
    )
    if shifted.duplicated().any():
        dup = list(shifted[shifted.duplicated()].unique()[:3])
        msg = f"shifted catalog junction ids are non-unique (e.g. {dup!r})"
        raise ValueError(msg)
    rename = dict(zip(shifted, j.index.astype(str), strict=True))
    orig = jc.var_names.astype(str)
    new_names = pd.Index([rename.get(v, v) for v in orig])
    if (new_names == orig).all():
        msg = (
            f"no junction id matched a catalog junction shifted by ({start_offset}, {end_offset}); "
            f"e.g. modality {list(jc.var_names[:2])!r} vs shifted catalog {list(shifted[:2])!r}"
        )
        raise ValueError(msg)
    if new_names.has_duplicates:
        msg = f"renaming makes var_names non-unique (e.g. {list(new_names[new_names.duplicated()][:3])!r})"
        raise ValueError(msg)
    if copy:
        ldata = ldata.copy()
    ldata.mod["junction"].var_names = new_names
    safe_update(ldata, preserve_obs=True, preserve_var=False)
    return ldata if copy else None
