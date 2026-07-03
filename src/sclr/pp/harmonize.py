"""Cell-barcode and feature-id harmonization across modalities / samples.

Systematic id mismatches are fixed by explicit calls here, never
auto-fixed inside :class:`LongData.__init__` (too magical, too lossy):

- :func:`harmonize_barcodes` — obs axis: short-read ``AAACCC-1`` vs
  long-read ``AAACCC`` and other suffix mismatches.
- :func:`harmonize_ids` — var axis: Ensembl version suffixes
  (``ENSMUST…`` vs ``ENSMUST….1``) across the catalog and modalities, so
  replicates built with different id conventions become mergeable.
- :func:`qualify_modality_ids` — var axis: prefix one modality's feature
  ids so two modalities sharing a namespace (e.g. ``gene`` / ``gene_sr``)
  yield a globally-unique ``var`` axis for :func:`lrdata.concat`.
"""

from __future__ import annotations

import re
import warnings
from typing import Callable, Iterable, Optional

import mudata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from lrdata import LongData


def harmonize_barcodes(
    ldata: LongData,
    *,
    strip_suffix: Optional[str] = None,
    add_suffix: Optional[str] = None,
    modalities: Optional[Iterable[str]] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Adjust ``obs_names`` across modalities by suffix-strip / suffix-add.

    Parameters
    ----------
    strip_suffix
        If a cell barcode ends with this string, remove it. Applied
        before ``add_suffix`` if both are given.
    add_suffix
        Append this to every barcode. Applied after ``strip_suffix``.
    modalities
        Iterable of modality names to touch. If ``None`` (default),
        applies to all modalities — typical when LongData was constructed
        from a multi-platform input where every modality carries the same
        suffix convention.
    copy
        ``False`` (default) mutates in place and returns ``None``;
        ``True`` returns a harmonized deep copy.

    Notes
    -----
    After harmonization, all targeted modalities should agree on barcodes;
    we re-run the alignment check (the same one ``__init__`` uses) against
    the first modality and raise :class:`ValueError` if any disagreement
    remains.

    Raises
    ------
    ValueError
        Both ``strip_suffix`` and ``add_suffix`` are ``None`` (nothing to
        do — likely a caller mistake), or an unknown modality name was
        passed.
    ValueError
        Post-harmonization barcodes still don't agree across modalities.
    """
    if strip_suffix is None and add_suffix is None:
        raise ValueError(
            "harmonize_barcodes: at least one of `strip_suffix` or "
            "`add_suffix` must be provided."
        )

    targets = list(ldata.mod) if modalities is None else list(modalities)
    absent = [m for m in targets if m not in ldata.mod]
    if absent:
        raise ValueError(
            f"harmonize_barcodes: modalities {absent} not present; "
            f"available: {sorted(ldata.mod)}."
        )
    if copy:
        ldata = ldata.copy()

    with mudata.set_options(pull_on_update=False):
        for name in targets:
            ad = ldata.mod[name]
            names = list(ad.obs_names)
            if strip_suffix:
                names = [
                    n[: -len(strip_suffix)] if n.endswith(strip_suffix) else n
                    for n in names
                ]
            if add_suffix:
                names = [n + add_suffix for n in names]
            ad.obs_names = pd.Index(names)
        ldata.update()

    ref_name = next(iter(ldata.mod))
    ref_set = set(ldata.mod[ref_name].obs_names)
    for name, ad in ldata.mod.items():
        if set(ad.obs_names) != ref_set:
            raise ValueError(
                f"harmonize_barcodes: modality {name!r} obs_names still "
                f"disagree with {ref_name!r} after harmonization. "
                f"Check that your strip/add suffixes are correct, and that "
                f"you included every modality that needs fixing in "
                f"`modalities=`."
            )
    return ldata if copy else None


_ENSEMBL_VERSION = re.compile(r"\.\d+$")


def _strip_ensembl_version(feature_id: str) -> str:
    """Drop a trailing Ensembl version suffix (``ENSMUSG….3`` → ``ENSMUSG…``)."""
    return _ENSEMBL_VERSION.sub("", str(feature_id))


def harmonize_ids(
    ldata: LongData,
    *,
    transform: Optional[Callable[[str], str]] = None,
    modalities: Optional[Iterable[str]] = None,
    copy: bool = False,
) -> Optional[LongData]:
    """Normalize feature ids across the catalog and modality ``var_names``.

    Replicates are often built with different id *representations* of the
    same annotation — most commonly Ensembl version suffixes (``ENSMUST…``
    vs ``ENSMUST….1``). Such replicates cannot be merged
    (:func:`lrdata.concat`) because their features and catalogs never
    align. This rewrites every feature id through ``transform`` so the
    conventions match.

    Parameters
    ----------
    transform
        Callable mapping an id to its canonical form. Default: strip a
        trailing Ensembl version suffix (the ``.<digits>`` at the end of
        ``ENSMUSG…`` / ``ENSMUST…``). Coordinate-style ids (junctions,
        editing sites) are passed through unchanged by the default.
    modalities
        Which modalities' ``var_names`` to rewrite. ``None`` (default) →
        all modalities.
    copy
        ``False`` (default) mutates in place and returns ``None``;
        ``True`` returns a harmonized deep copy.

    Notes
    -----
    Rewrites the catalog's ``genes`` / ``transcripts`` indices, the
    ``transcripts.gene_id`` / ``exons.tx_id`` / ``cds.tx_id`` / ``utr.tx_id``
    foreign keys, the ``junctions.gene_id`` / ``gene_ids_all`` (and
    ``events.gene_id``) columns, and each targeted modality's
    ``var_names``.

    When ``transform`` maps several of a modality's features to the same
    id (e.g. two versions of one gene were both quantified), those columns
    are **summed** (``X`` and every layer) and the first feature's ``var``
    row is kept. A ``transform`` that collapses distinct *catalog* features
    raises — the catalog is expected to hold one row per feature.

    Raises
    ------
    ValueError
        An unknown modality name, or ``transform`` collapses distinct
        catalog features to the same id.
    """
    if transform is None:
        transform = _strip_ensembl_version
    targets = list(ldata.mod) if modalities is None else list(modalities)
    absent = [m for m in targets if m not in ldata.mod]
    if absent:
        raise ValueError(
            f"harmonize_ids: modalities {absent} not present; "
            f"available: {sorted(ldata.mod)}."
        )
    if copy:
        ldata = ldata.copy()

    if ldata.catalog is not None:
        _harmonize_catalog_ids(ldata.catalog, transform)

    # Phase 1 — collapse (sum + drop) any modality whose ids stop being
    # unique after ``transform``. Names are NOT changed here, so the edit is
    # a pure filter that ``MuData.update`` can reconcile by name.
    with mudata.set_options(pull_on_update=False):
        collapsed = False
        for name in targets:
            ad = ldata.mod[name]
            new_names = [transform(v) for v in ad.var_names]
            if len(set(new_names)) != len(new_names):
                dict.__setitem__(
                    ldata.mod, name, _collapse_modality(ad, new_names),
                )
                collapsed = True
        if collapsed:
            ldata.update()

    # Phase 2 — pure rename of ``var_names`` across all targets. A rename
    # with an unchanged count is reconcilable; doing it separately from the
    # filter above is what keeps ``MuData.update`` from giving up (it refuses
    # a simultaneous rename + filter).
    with mudata.set_options(pull_on_update=False):
        for name in targets:
            ad = ldata.mod[name]
            ad.var_names = pd.Index([transform(v) for v in ad.var_names])
        ldata.update()

    return ldata if copy else None


def _harmonize_catalog_ids(catalog, transform: Callable[[str], str]) -> None:
    """Rewrite every id-bearing column/index of a catalog through ``transform``."""
    def _rename_index(df, what):
        new = pd.Index([transform(v) for v in df.index], name=df.index.name)
        if new.has_duplicates:
            ex = list(new[new.duplicated()].unique()[:3])
            raise ValueError(
                f"harmonize_ids: the transform collapsed distinct catalog "
                f"{what} to duplicate id(s) {ex!r}. The catalog is expected "
                f"to hold one row per feature; deduplicate the source "
                f"annotation before harmonizing."
            )
        df.index = new

    _rename_index(catalog.genes, "gene(s)")
    _rename_index(catalog.transcripts, "transcript(s)")
    catalog.transcripts["gene_id"] = catalog.transcripts["gene_id"].map(transform)
    catalog.exons["tx_id"] = catalog.exons["tx_id"].map(transform)
    if catalog.cds is not None:
        catalog.cds["tx_id"] = catalog.cds["tx_id"].map(transform)
    if catalog.utr is not None:
        catalog.utr["tx_id"] = catalog.utr["tx_id"].map(transform)
    if "gene_id" in catalog.junctions.columns:
        catalog.junctions["gene_id"] = catalog.junctions["gene_id"].map(transform)
    if "gene_ids_all" in catalog.junctions.columns:
        catalog.junctions["gene_ids_all"] = catalog.junctions["gene_ids_all"].map(
            lambda s: ",".join(transform(t) for t in str(s).split(","))
        )
    if catalog.events is not None and "gene_id" in catalog.events.columns:
        catalog.events["gene_id"] = catalog.events["gene_id"].map(transform)


def _collapse_modality(adata: AnnData, new_names: list) -> AnnData:
    """Sum the columns ``transform`` will merge, keeping first occurrences.

    Returns a new modality whose ``var`` holds only the first occurrence of
    each post-transform id — **with its original (pre-transform) name**, so
    the change reads as a pure filter — and whose ``X`` / layers are the
    per-group sums. The rename to the transformed ids happens separately in
    :func:`harmonize_ids`; splitting sum-and-drop from rename is what lets
    ``MuData.update`` reconcile each step (it refuses both at once).
    """
    uniq = list(dict.fromkeys(new_names))
    pos = {g: i for i, g in enumerate(uniq)}
    cols = np.fromiter(
        (pos[v] for v in new_names), dtype=np.int64, count=len(new_names)
    )
    reducer = sp.csr_matrix(
        (np.ones(len(new_names)), (np.arange(len(new_names)), cols)),
        shape=(len(new_names), len(uniq)),
    )

    def _sum_collapsed(matrix):
        return (reducer.T @ matrix.T).T

    first: dict[str, int] = {}
    for i, v in enumerate(new_names):
        first.setdefault(v, i)
    var = adata.var.iloc[[first[u] for u in uniq]].copy()
    if len(adata.varm) or len(adata.varp):
        warnings.warn(
            "harmonize_ids: features collapsed after the id transform; "
            "varm/varp on the aggregated modality were dropped (they cannot "
            "be summed).",
            stacklevel=3,
        )
    return AnnData(
        X=None if adata.X is None else _sum_collapsed(adata.X),
        obs=adata.obs.copy(),
        var=var,
        layers={k: _sum_collapsed(v) for k, v in adata.layers.items()},
        obsm=dict(adata.obsm),
        obsp=dict(adata.obsp),
        uns=dict(adata.uns),
    )


def qualify_modality_ids(
    ldata: LongData,
    modality: str,
    *,
    prefix: str,
    copy: bool = False,
) -> Optional[LongData]:
    """Prefix one modality's ``var_names`` so they don't collide with others'.

    :func:`lrdata.concat` requires globally-unique feature ids across
    modalities. When two modalities share a namespace (e.g. long-read
    ``gene`` and short-read ``gene_sr`` both keyed by Ensembl gene ids),
    prefix one of them here so the merged ``var`` axis is unique. Strip the
    prefix downstream when you need to join the two by shared id.

    Parameters
    ----------
    modality
        Name of the modality whose ``var_names`` to prefix.
    prefix
        String prepended to every feature id (e.g. ``"sr:"``).
    copy
        ``False`` (default) mutates in place and returns ``None``;
        ``True`` returns a deep copy.

    Raises
    ------
    ValueError
        ``modality`` is not present.
    """
    if modality not in ldata.mod:
        raise ValueError(
            f"qualify_modality_ids: modality {modality!r} not present; "
            f"available: {sorted(ldata.mod)}."
        )
    if copy:
        ldata = ldata.copy()
    ad = ldata.mod[modality]
    with mudata.set_options(pull_on_update=False):
        ad.var_names = pd.Index([f"{prefix}{v}" for v in ad.var_names])
        ldata.update()
    return ldata if copy else None
