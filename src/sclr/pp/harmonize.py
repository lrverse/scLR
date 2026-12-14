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

# Anchored on an Ensembl accession so clone-based symbols such as
# ``AC079680.2`` are never treated as versioned ids.
_ENSEMBL_VERSION = re.compile(r"^(ENS[A-Z]*[GT]\d+)\.\d+$")

#: Modalities whose ``var_names`` are the catalog's own feature ids.
_CATALOG_KEYED = ("gene", "transcript", "junction", "event")

#: Modality ``var`` foreign keys rewritten together with the ids they point at.
_VAR_ID_COLUMNS = ("gene_id", "tx_id", "transcript_id")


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
        end up with the same barcode set.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    if strip_suffix is None and add_suffix is None:
        msg = "pass at least one of strip_suffix / add_suffix"
        raise ValueError(msg)
    targets = list(ldata.mod) if modalities is None else list(modalities)
    absent = [m for m in targets if m not in ldata.mod]
    if absent:
        msg = f"modalities {absent} not present; available: {sorted(ldata.mod)}"
        raise ValueError(msg)
    renamed = {}
    for name in targets:
        index = ldata.mod[name].obs_names
        if strip_suffix:
            index = index.str.removesuffix(strip_suffix)
        if add_suffix:
            index = index + add_suffix
        if index.has_duplicates:
            msg = f"the rename makes modality {name!r} obs_names non-unique (e.g. {list(index[index.duplicated()][:3])!r})"
            raise ValueError(msg)
        renamed[name] = index
    if copy:
        ldata = ldata.copy()
    for name, index in renamed.items():
        ldata.mod[name].obs_names = index
    ldata.update()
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
    targets = list(ldata.mod) if modalities is None else list(modalities)
    absent = [m for m in targets if m not in ldata.mod]
    if absent:
        msg = f"modalities {absent} not present; available: {sorted(ldata.mod)}"
        raise ValueError(msg)
    if ldata.catalog is not None:
        skipped = [m for m in _CATALOG_KEYED if m in ldata.mod and m not in targets]
        if skipped:
            msg = f"the catalog is rewritten in full, so catalog-keyed modalities {skipped} cannot be skipped"
            raise ValueError(msg)
    if copy:
        ldata = ldata.copy()
    if ldata.catalog is not None:
        _harmonize_catalog_ids(ldata.catalog, transform)

    # Phase 1: sum features that collapse onto one id, keeping their old
    # names so the container sees a pure filter. Phase 2: rename. MuData
    # cannot reconcile a filter and a rename in one update.
    collapsed = False
    for name in targets:
        ad = ldata.mod[name]
        new_names = [transform(v) for v in ad.var_names]
        if len(set(new_names)) != len(new_names):
            dict.__setitem__(ldata.mod, name, _collapse_modality(ad, new_names))
            collapsed = True
    if collapsed:
        ldata.update()
    for name in targets:
        ad = ldata.mod[name]
        ad.var_names = pd.Index([transform(v) for v in ad.var_names])
        for col in _VAR_ID_COLUMNS:
            if col in ad.var.columns:
                ad.var[col] = _transform_column(ad.var[col], transform)
    ldata.update()
    return ldata if copy else None


def _harmonize_catalog_ids(catalog, transform: Callable[[str], str]) -> None:
    def renamed(df, what):
        new = pd.Index([transform(v) for v in df.index], name=df.index.name)
        if new.has_duplicates:
            msg = (
                f"the transform collapses distinct catalog {what} onto "
                f"{list(new[new.duplicated()].unique()[:3])!r}; deduplicate the annotation first"
            )
            raise ValueError(msg)
        return new

    gene_index = renamed(catalog.genes, "genes")
    tx_index = renamed(catalog.transcripts, "transcripts")
    catalog.genes.index = gene_index
    catalog.transcripts.index = tx_index
    catalog.transcripts["gene_id"] = catalog.transcripts["gene_id"].map(transform)
    catalog.exons["tx_id"] = catalog.exons["tx_id"].map(transform)
    for table in (catalog.cds, catalog.utr):
        if table is not None:
            table["tx_id"] = table["tx_id"].map(transform)
    if "gene_id" in catalog.junctions.columns:
        catalog.junctions["gene_id"] = catalog.junctions["gene_id"].map(transform)
    if "gene_ids_all" in catalog.junctions.columns:
        catalog.junctions["gene_ids_all"] = catalog.junctions["gene_ids_all"].map(
            lambda ids: [transform(g) for g in ids]
        )
    if catalog.events is not None and "gene_id" in catalog.events.columns:
        catalog.events["gene_id"] = catalog.events["gene_id"].map(transform)


def _collapse_modality(adata: AnnData, new_names: list) -> AnnData:
    """Sum the columns that share a post-transform id.

    The first occurrence's ``var`` row is kept under its pre-transform name.
    """
    codes, uniq = pd.factorize(np.asarray(new_names, dtype=object))
    reducer = sp.csr_matrix(
        (np.ones(codes.size), (np.arange(codes.size), codes)), shape=(codes.size, len(uniq)),
    )
    first = np.unique(codes, return_index=True)[1]
    if len(adata.varm) or len(adata.varp):
        warnings.warn(
            "features collapsed after the id transform; varm / varp cannot be summed and were dropped",
            stacklevel=3,
        )
    return AnnData(
        X=None if adata.X is None else (reducer.T @ adata.X.T).T,
        obs=adata.obs.copy(),
        var=adata.var.iloc[np.sort(first)].copy(),
        layers={k: (reducer.T @ v.T).T for k, v in adata.layers.items()},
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
    ad = ldata.require(modality)
    if modality in _CATALOG_KEYED and ldata.catalog is not None:
        msg = f"{modality!r} is keyed by the attached catalog; qualify the companion modality instead"
        raise ValueError(msg)
    if copy:
        ldata = ldata.copy()
        ad = ldata.mod[modality]
    ad.var_names = prefix + ad.var_names
    ldata.update()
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
    shifted = (
        j["chrom"].astype(str) + ":" + (j["start"].astype(int) + start_offset).astype(str)
        + "-" + (j["end"].astype(int) + end_offset).astype(str) + ":" + j["strand"].astype(str)
    )
    rename = dict(zip(shifted, j.index.astype(str), strict=False))
    new_names = pd.Index([rename.get(v, v) for v in jc.var_names.astype(str)])
    if (new_names == jc.var_names.astype(str)).all():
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
    ldata.update()
    return ldata if copy else None
