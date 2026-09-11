"""Cell-barcode and feature-id harmonization across modalities / samples.

Systematic id mismatches are fixed by explicit calls here, never
auto-fixed inside :class:`LongData.__init__` (too magical, too lossy):

- :func:`harmonize_barcodes` — obs axis: short-read ``AAACCC-1`` vs
  long-read ``AAACCC`` and other suffix mismatches.
- :func:`harmonize_junction_ids` — var axis of ``mod['junction']``:
  rename ids keyed by exon boundaries (sicelore / SUPPA2) to the
  catalog's intron-span ids.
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
    ldata
        Target container. Every modality is touched unless
        ``modalities=`` narrows it.
    strip_suffix
        **Literal** string (not a regex): a barcode ending with it has it
        removed, barcodes that don't end with it are left alone. Applied
        before ``add_suffix`` if both are given.
    add_suffix
        Literal string appended to every barcode, after ``strip_suffix``.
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
    The rename is validated **before** anything is written, so a rejected
    call leaves ``ldata`` (and, with ``copy=True``, the original) exactly
    as it was — a half-renamed container would be worse than no rename.

    Two conditions are checked, both fatal:

    - **Uniqueness.** ``strip_suffix`` is not injective: if both
      ``AAACCC-1`` and ``AAACCC`` are present, stripping ``-1`` collapses
      them onto one barcode. Duplicate ``obs_names`` silently break the
      shared-cell invariant (``get_indexer`` then raises
      ``InvalidIndexError``, or worse, mis-pairs cells), so this raises.
    - **Agreement.** Every modality — targeted or not — must end up with
      the same barcode set, which is what catches "you forgot to list a
      modality in ``modalities=``".

    Raises
    ------
    ValueError
        Both ``strip_suffix`` and ``add_suffix`` are ``None`` (nothing to
        do — likely a caller mistake), or an unknown modality name was
        passed.
    ValueError
        The rename would make ``obs_names`` non-unique, or would leave
        modalities disagreeing on their barcode set.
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

    def _rename(index: pd.Index) -> pd.Index:
        if strip_suffix:
            index = index.str.removesuffix(strip_suffix)
        if add_suffix:
            index = index + add_suffix
        return index

    todo = {name: _rename(ldata.mod[name].obs_names) for name in targets}
    final = {
        name: todo.get(name, ad.obs_names) for name, ad in ldata.mod.items()
    }

    ref_name = next(iter(final))
    ref_set = set(final[ref_name])
    for name, index in final.items():
        if index.has_duplicates:
            dup = list(index[index.duplicated()].unique()[:3])
            raise ValueError(
                f"harmonize_barcodes: the requested strip/add makes "
                f"modality {name!r} obs_names non-unique (e.g. {dup!r}). "
                f"Duplicate barcodes break the shared-cell invariant; the "
                f"suffix you are stripping is what distinguishes those "
                f"cells, so drop or rename them upstream instead."
            )
        if set(index) != ref_set:
            raise ValueError(
                f"harmonize_barcodes: modality {name!r} obs_names would "
                f"still disagree with {ref_name!r} after harmonization. "
                f"Check that your strip/add suffixes are correct, and that "
                f"you included every modality that needs fixing in "
                f"`modalities=`."
            )

    if copy:
        ldata = ldata.copy()
    for name, index in todo.items():
        ldata.mod[name].obs_names = index
    ldata.update()
    return ldata if copy else None


# Anchored so symbol-style ids ending in ``.<digit>`` (``AC079680.2``) never
# match — see ``_strip_ensembl_version`` and its regression test.
_ENSEMBL_VERSION = re.compile(r"^(ENS[A-Z]*[GT]\d+)\.\d+$")

#: Modalities whose ``var_names`` are the catalog's own feature ids. Their
#: ids may only be rewritten together with the catalog, never on their own.
_CATALOG_KEYED = ("gene", "transcript", "junction", "event")

# Modality ``var`` foreign keys, rewritten together with the ids they point at.
_VAR_ID_COLUMNS = ("gene_id", "tx_id", "transcript_id")


def _transform_id_column(values: pd.Series, transform: Callable[[str], str]) -> pd.Series:
    """Map ``transform`` over an id column, leaving non-strings alone.

    NaN, ``None`` and list-valued entries are passed through untouched; a
    categorical column stays categorical.
    """
    out = values.astype(object).map(
        lambda v: transform(v) if isinstance(v, str) else v
    )
    return out.astype("category") if isinstance(values.dtype, pd.CategoricalDtype) else out


def _strip_ensembl_version(feature_id: str) -> str:
    """Drop a trailing Ensembl version suffix (``ENSMUSG….3`` → ``ENSMUSG…``).

    Only rewrites ids that already look like an Ensembl gene/transcript
    accession; anything else (coordinate ids, gene symbols, clone-based
    ids that merely end in ``.<digit>``) is returned unchanged.
    """
    feature_id = str(feature_id)
    m = _ENSEMBL_VERSION.match(feature_id)
    return m.group(1) if m else feature_id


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
    ldata
        Target container. Every modality is touched unless
        ``modalities=`` narrows it.
    transform
        Callable mapping an id to its canonical form. Default: strip a
        trailing Ensembl version suffix (the ``.<digits>`` at the end of
        ``ENSMUSG…`` / ``ENSMUST…``). Coordinate-style ids (junctions,
        editing sites) are passed through unchanged by the default.
    modalities
        Which modalities' ``var_names`` to rewrite. ``None`` (default) →
        all modalities. The catalog is **always** rewritten in full when
        one is attached, so a narrowed list may not omit a catalog-keyed
        modality (``gene`` / ``transcript`` / ``junction`` / ``event``)
        that is present — that would leave the catalog transformed and the
        modality not. Narrowing is for the extras (``gene_sr``, ``apa``, …).
    copy
        ``False`` (default) mutates in place and returns ``None``;
        ``True`` returns a harmonized deep copy.

    Notes
    -----
    Rewrites the catalog's ``genes`` / ``transcripts`` indices, the
    ``transcripts.gene_id`` / ``exons.tx_id`` / ``cds.tx_id`` / ``utr.tx_id``
    foreign keys, the ``junctions.gene_id`` / ``gene_ids_all`` (and
    ``events.gene_id``) columns, and each targeted modality's
    ``var_names`` **plus its ``var`` foreign keys** (``gene_id`` / ``tx_id``
    / ``transcript_id``) — those point at ids the catalog just changed, and
    :func:`sclr._resolvers.resolve_gene_groups` groups transcripts by
    ``transcript.var['gene_id']``, so a stale copy would silently regroup
    DTU / DIE by ids nothing else in the container uses.

    When ``transform`` maps several of a modality's features to the same
    id (e.g. ``ENSG1.1`` and ``ENSG1.2`` were both quantified), those
    columns are **summed** (``X`` and every layer) and the first feature's
    ``var`` row is kept, so the resulting ``var_names`` are always unique —
    never silently duplicated, which is what would make ``concat`` and
    ``get_indexer`` blow up or mis-match downstream. ``varm`` / ``varp`` on
    a collapsed modality are dropped with a warning (they cannot be
    summed). A ``transform`` that collapses distinct *catalog* features
    raises instead — the catalog is expected to hold one row per feature —
    and is rejected before any catalog table is rewritten.

    Raises
    ------
    ValueError
        An unknown modality name, a narrowed ``modalities`` that would
        desync an attached catalog, or a ``transform`` that collapses
        distinct catalog features to the same id.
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
    if ldata.catalog is not None:
        skipped = [
            m for m in _CATALOG_KEYED if m in ldata.mod and m not in targets
        ]
        if skipped:
            raise ValueError(
                f"harmonize_ids: the attached catalog is always rewritten in "
                f"full, so skipping catalog-keyed modalit(ies) {skipped} via "
                f"`modalities=` would leave them keyed by un-transformed ids. "
                f"Either include them, or pass modalities=None for all."
            )
    if copy:
        ldata = ldata.copy()

    if ldata.catalog is not None:
        _harmonize_catalog_ids(ldata.catalog, transform)

    # Phase 1 — collapse (sum + drop) any modality whose ids stop being
    # unique after ``transform``. Names are NOT changed here, so the edit is
    # a pure filter that ``MuData.update`` can reconcile by name.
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

    # Phase 2 — pure rename of ``var_names`` (and ``var`` foreign keys)
    # across all targets. A rename with an unchanged count is reconcilable;
    # doing it separately from the filter above is what keeps
    # ``MuData.update`` from giving up (it refuses a rename + filter at once).
    for name in targets:
        ad = ldata.mod[name]
        ad.var_names = pd.Index([transform(v) for v in ad.var_names])
        for col in _VAR_ID_COLUMNS:
            if col in ad.var.columns:
                ad.var[col] = _transform_id_column(ad.var[col], transform)
    ldata.update()

    return ldata if copy else None


def _harmonize_catalog_ids(catalog, transform: Callable[[str], str]) -> None:
    """Rewrite every id-bearing column/index of a catalog through ``transform``.

    Both index renames are computed and validated before either is
    applied, so a rejected transform leaves the catalog untouched rather
    than with version-stripped genes still keyed by versioned transcripts.
    """
    def _renamed_index(df, what):
        new = pd.Index([transform(v) for v in df.index], name=df.index.name)
        if new.has_duplicates:
            ex = list(new[new.duplicated()].unique()[:3])
            raise ValueError(
                f"harmonize_ids: the transform collapsed distinct catalog "
                f"{what} to duplicate id(s) {ex!r}. The catalog is expected "
                f"to hold one row per feature; deduplicate the source "
                f"annotation before harmonizing."
            )
        return new

    gene_index = _renamed_index(catalog.genes, "gene(s)")
    tx_index = _renamed_index(catalog.transcripts, "transcript(s)")

    catalog.genes.index = gene_index
    catalog.transcripts.index = tx_index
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
            lambda gene_ids: [transform(g) for g in gene_ids]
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

    Only the target modality's ``var_names`` change. The catalog is
    deliberately **not** rewritten — it annotates the long-read
    ``gene`` / ``transcript`` / ``junction`` / ``event`` axes, and the
    modality you are meant to qualify is the *other* one (``gene_sr``,
    ``apa``, …). Prefixing a catalog-keyed modality would leave the catalog
    pointing at ids no modality carries any more, so it is rejected; use
    :func:`harmonize_ids`, which rewrites catalog and modalities together,
    if you really need to re-namespace that axis.

    Parameters
    ----------
    ldata
        Target container. Every modality is touched unless
        ``modalities=`` narrows it.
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
        ``modality`` is not present, or it is a catalog-keyed modality
        while ``ldata.catalog`` is attached.
    """
    if modality not in ldata.mod:
        raise ValueError(
            f"qualify_modality_ids: modality {modality!r} not present; "
            f"available: {sorted(ldata.mod)}."
        )
    if modality in _CATALOG_KEYED and ldata.catalog is not None:
        raise ValueError(
            f"qualify_modality_ids: {modality!r} is keyed by the attached "
            f"TranscriptCatalog, which this function does not rewrite — "
            f"prefixing it would desync the two. Qualify the companion "
            f"modality instead (e.g. 'gene_sr'), or re-namespace catalog "
            f"and modalities together with "
            f"pp.harmonize_ids(transform=lambda i: {prefix!r} + i)."
        )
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
) -> Optional[LongData]:
    """Rename externally keyed junction ids to the catalog's junction ids.

    lrdata keys a junction by its 1-based inclusive intron span
    (``chrom:start-end:strand``). External junction matrices often key
    the same junction by the flanking exon boundaries instead — sicelore
    and SUPPA2 use ``start-1`` / ``end+1``. Every catalog junction's id
    is rebuilt under that shifted convention from the catalog's own
    ``chrom`` / ``start`` / ``end`` / ``strand`` columns, and each
    ``mod['junction'].var_names`` entry equal to one of those shifted ids
    is renamed to the catalog id. Ids that match no catalog junction are
    left unchanged.

    Parameters
    ----------
    ldata
        Container with a ``junction`` modality and a catalog.
    start_offset, end_offset
        How the external convention shifts the intron start and end.
        The defaults ``(-1, +1)`` are the exon-boundary convention.
    copy
        Standard scLR semantics.

    Raises
    ------
    ValueError
        No catalog attached, no ``var_names`` entry matched a shifted
        catalog id, or the renaming would make ``var_names`` non-unique.
    """
    if ldata.catalog is None:
        raise ValueError("pp.harmonize_junction_ids: ldata has no catalog.")
    jc_ad = ldata.require("junction")
    j = ldata.catalog.junctions
    shifted = (
        j["chrom"].astype(str) + ":"
        + (j["start"].astype(int) + start_offset).astype(str) + "-"
        + (j["end"].astype(int) + end_offset).astype(str) + ":"
        + j["strand"].astype(str)
    )
    rename = dict(zip(shifted, j.index.astype(str)))
    new_names = pd.Index([rename.get(v, v) for v in jc_ad.var_names.astype(str)])
    n_renamed = int((new_names != jc_ad.var_names.astype(str)).sum())
    if n_renamed == 0:
        raise ValueError(
            "pp.harmonize_junction_ids: no junction id matched a catalog "
            f"junction shifted by ({start_offset}, {end_offset}); e.g. "
            f"modality {list(jc_ad.var_names[:2])!r} vs shifted catalog "
            f"{list(shifted[:2])!r}."
        )
    if new_names.has_duplicates:
        dup = list(new_names[new_names.duplicated()].unique()[:3])
        raise ValueError(
            "pp.harmonize_junction_ids: renaming makes var_names non-unique "
            f"(e.g. {dup!r}); the modality already holds those catalog ids."
        )
    if copy:
        ldata = ldata.copy()
    ldata.mod["junction"].var_names = new_names
    ldata.update()
    return ldata if copy else None
