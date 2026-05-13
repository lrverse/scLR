"""The :class:`LongData` container.

A thin :class:`mudata.MuData` subclass that enforces the scLR modality
contract and hosts the structural :class:`~sclr.core.catalog.TranscriptCatalog`.

The class itself never invokes upstream pipelines, plotting, or stats — it
is a pure data structure. Domain operations live in ``sclr.pp / .tl / .pl``.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, Mapping

import mudata
from anndata import AnnData
from mudata import MuData

from sclr._constants import (
    ALL_MODALITIES,
    EVENT,
    GENE,
    JUNCTION,
    TRANSCRIPT,
)
from sclr._exceptions import (
    CatalogError,
    CellAlignmentError,
    ModalityMissingError,
    ValidationError,
)

if TYPE_CHECKING:
    from sclr.core.catalog import TranscriptCatalog


class LongData(MuData):
    """Top-level container for long-read single-cell transcriptomics data.

    Parameters
    ----------
    modalities
        Mapping from modality name to :class:`anndata.AnnData`. Must contain
        the key ``"gene"``. May additionally contain ``"transcript"``,
        ``"junction"``, ``"event"``. Other keys raise
        :class:`~sclr._exceptions.ValidationError`.
    catalog
        Optional structural :class:`TranscriptCatalog`. Can be assigned
        later via ``ldata.catalog = cat``.
    strict
        If ``True`` (default), modalities must agree on ``obs_names`` both as
        a set and in order. If ``False``, modalities that match as a set but
        not in order are silently reordered to match the ``"gene"`` modality;
        set disagreement always raises.

    Raises
    ------
    ModalityMissingError
        ``"gene"`` modality not in ``modalities``.
    ValidationError
        Unknown modality key, or a value is not an :class:`AnnData`.
    CellAlignmentError
        Modality ``obs_names`` disagree (with set mismatch always raising,
        order mismatch raising only when ``strict``).
    """

    # MuData itself doesn't restrict __slots__; we don't either.

    def __init__(
        self,
        modalities: Mapping[str, AnnData],
        catalog: "TranscriptCatalog | None" = None,
        *,
        strict: bool = True,
    ) -> None:
        self._validate_modalities(modalities)
        aligned = self._align_cells(dict(modalities), strict=strict)
        # mudata >=0.4 will drop "pull obs/var columns from modalities" by
        # default; we already track all cell-level metadata on gene.obs, so
        # we opt into the new behavior to avoid the deprecation warning and
        # the implicit cross-modality column duplication.
        with mudata.set_options(pull_on_update=False):
            super().__init__(aligned)
        if catalog is not None:
            self.catalog = catalog  # uses setter, runs type check

    # ------------------------------------------------------------------
    # Catalog
    # ------------------------------------------------------------------

    @property
    def catalog(self) -> "TranscriptCatalog":
        """The structural :class:`TranscriptCatalog`.

        Raises
        ------
        CatalogError
            No catalog has been assigned.
        """
        if "catalog" not in self.uns:
            raise CatalogError(
                "LongData has no catalog. Build one via "
                "`TranscriptCatalog.from_gtf(...)` and assign it: "
                "`ldata.catalog = cat`."
            )
        return self.uns["catalog"]

    @catalog.setter
    def catalog(self, value: "TranscriptCatalog") -> None:
        # local import to avoid circulars at module import time
        from sclr.core.catalog import TranscriptCatalog

        if not isinstance(value, TranscriptCatalog):
            raise ValidationError(
                f"catalog must be a TranscriptCatalog instance, "
                f"got {type(value).__name__}."
            )
        self.uns["catalog"] = value

    # ------------------------------------------------------------------
    # Modality aliases — convenience accessors that fail clearly when absent
    # ------------------------------------------------------------------

    @property
    def gene(self) -> AnnData:
        """The gene-level AnnData (always present)."""
        return self.mod[GENE]

    @property
    def tx(self) -> AnnData:
        """The transcript-level AnnData. Raises if absent."""
        self.require(TRANSCRIPT, _caller="LongData.tx")
        return self.mod[TRANSCRIPT]

    @property
    def jc(self) -> AnnData:
        """The junction-level AnnData. Raises if absent."""
        self.require(JUNCTION, _caller="LongData.jc")
        return self.mod[JUNCTION]

    @property
    def event(self) -> AnnData:
        """The event-level AnnData (PSI matrix). Raises if absent."""
        self.require(EVENT, _caller="LongData.event")
        return self.mod[EVENT]

    # ------------------------------------------------------------------
    # Presence queries
    # ------------------------------------------------------------------

    @property
    def has_transcripts(self) -> bool:
        return TRANSCRIPT in self.mod

    @property
    def has_junctions(self) -> bool:
        return JUNCTION in self.mod

    @property
    def has_events(self) -> bool:
        return EVENT in self.mod

    @property
    def has_catalog(self) -> bool:
        return "catalog" in self.uns

    # ------------------------------------------------------------------
    # Contract enforcement helper
    # ------------------------------------------------------------------

    def require(
        self,
        *modalities: str,
        _caller: str | None = None,
    ) -> None:
        """Assert that all named modalities are present.

        Public API for downstream functions. Every ``pp``/``tl``/``pl``
        function that needs a non-gene modality must call this on entry.

        Parameters
        ----------
        *modalities
            Modality names to require.
        _caller
            Name of the calling function, surfaced in the error message.

        Raises
        ------
        ModalityMissingError
            Any named modality is absent; the message names every missing
            one and gives a hint about how to obtain it.
        """
        missing = [m for m in modalities if m not in self.mod]
        if not missing:
            return

        hints: dict[str, str] = {
            TRANSCRIPT: (
                "load the transcript matrix via "
                "`read_flames(..., load_transcripts=True)`, "
                "`read_isoquant(...)`, `read_wf_single_cell(...)`, "
                "`read_scywalker(...)`, or `read_sicelore(...)`; or assign "
                "directly via `ldata.mod['transcript'] = adata`"
            ),
            JUNCTION: (
                "only `read_sicelore(...)` currently loads junctions natively; "
                "FLAMES, IsoQuant, wf-single-cell, and Scywalker do not emit a "
                "cells × junctions matrix. Provide one by re-running upstream "
                "with a junction-quantifying pipeline, or assign a junction "
                "AnnData via `ldata.mod['junction'] = adata`"
            ),
            EVENT: (
                "call `lr.pp.compute_psi(ldata)` first "
                "(requires the junction modality and a catalog)"
            ),
            GENE: "the gene modality is required at construction time",
        }
        parts = ", ".join(repr(m) for m in missing)
        hint = "; ".join(hints.get(m, "") for m in missing if hints.get(m))
        caller = f" by {_caller}" if _caller else ""
        raise ModalityMissingError(
            f"Modality {parts} required{caller}." + (f" To provide: {hint}." if hint else "")
        )

    # ------------------------------------------------------------------
    # Convenience: mirror obsm across modalities
    # ------------------------------------------------------------------

    def mirror_obsm(self, key: str = "spatial") -> None:
        """Copy ``gene.obsm[key]`` to every other modality's ``obsm``.

        Useful for spatial coordinates that you want present on all modalities
        so that any tool can plot from any AnnData directly. Not auto-invoked
        in ``__init__`` (to avoid surprising mutation of caller-owned data).

        Silently no-ops if ``gene.obsm`` has no entry under ``key``.
        """
        if key not in self.gene.obsm:
            return
        coords = self.gene.obsm[key]
        for name, ad in self.mod.items():
            if name == GENE:
                continue
            ad.obsm[key] = coords.copy() if hasattr(coords, "copy") else coords

    # ------------------------------------------------------------------
    # IO — h5mu round-trip
    # ------------------------------------------------------------------

    def write_h5mu(
        self,
        filename: str,
        *,
        on_catalog: Literal["serialize", "raise", "drop"] = "serialize",
        **kwargs: Any,
    ) -> None:
        """Write to an ``.h5mu`` file, optionally round-tripping the catalog.

        Parameters
        ----------
        filename
            Destination path.
        on_catalog
            Behavior when ``self.uns['catalog']`` is set:

            - ``"serialize"`` (default) — write the catalog into a
              ``uns/catalog/`` h5 group via :meth:`TranscriptCatalog.to_h5`,
              so :meth:`read_h5mu` recovers it losslessly.
            - ``"raise"`` — refuse to write; raise :class:`CatalogError`.
              Useful when the caller wants to be told there's a catalog and
              hasn't decided yet what to do with it.
            - ``"drop"``  — write the file without the catalog and emit a
              :class:`UserWarning`. The on-disk file will not round-trip the
              catalog; the in-memory ``LongData`` is unchanged.
        **kwargs
            Forwarded to :meth:`mudata.MuData.write_h5mu`.

        Notes
        -----
        Never mutates ``self``: when a catalog is present, the file is
        written from a transient :class:`MuData` view that shares the
        modality references but excludes ``uns['catalog']`` (which holds a
        Python object, not h5-serializable). For ``"serialize"``, the
        catalog is then appended via a second h5py pass into
        ``/uns/catalog/``.
        """
        if "catalog" not in self.uns:
            with mudata.set_options(pull_on_update=False):
                super().write_h5mu(filename, **kwargs)
            return

        if on_catalog == "raise":
            raise CatalogError(
                "LongData has a TranscriptCatalog and `on_catalog='raise'`. "
                "Pass `on_catalog='serialize'` (default) to write the catalog "
                "alongside the modalities, or `on_catalog='drop'` to write "
                "without it."
            )

        if on_catalog not in ("serialize", "drop"):
            raise ValueError(
                f"on_catalog={on_catalog!r}; expected 'serialize', 'raise', or 'drop'."
            )

        # Build a transient MuData carrying everything except the catalog.
        catalog = self.uns["catalog"]
        with mudata.set_options(pull_on_update=False):
            transient = MuData({name: ad for name, ad in self.mod.items()})
            for key, val in self.uns.items():
                if key == "catalog":
                    continue
                transient.uns[key] = val
            transient.write_h5mu(filename, **kwargs)

        if on_catalog == "drop":
            warnings.warn(
                f"Catalog dropped from {filename!r} "
                f"({catalog!r}); in-memory catalog is unchanged.",
                UserWarning,
                stacklevel=2,
            )
            return

        # on_catalog == "serialize": post-process the freshly-written file
        # to append the catalog under /uns/catalog/.
        #
        # Why under /uns/ and not at the top level?
        # - Top-level groups become kwargs to `MuData.__init__` during
        #   mudata.read_h5mu — an extra group like /catalog/ crashes with
        #   "unexpected keyword argument 'catalog'".
        # - Inside /uns/, an unknown subgroup is handled by anndata's
        #   old-format fallback (treats it as a nested dict and emits
        #   OldFormatWarning). We suppress those warnings in read_h5mu and
        #   discard the auto-parsed dict, then re-read the catalog
        #   properly via h5py.
        # We intentionally do NOT set an `encoding-type` attr — that would
        # route anndata to its IO registry, which raises on unknown types.
        import h5py

        with h5py.File(filename, "r+") as f:
            uns_grp = f.require_group("uns")
            if "catalog" in uns_grp:
                del uns_grp["catalog"]
            cat_grp = uns_grp.create_group("catalog")
            cat_grp.attrs["sclr-catalog-version"] = "1"
            catalog.to_h5(cat_grp)

    @classmethod
    def read_h5mu(cls, filename: str, **kwargs: Any) -> "LongData":
        """Read an ``.h5mu`` file and return a :class:`LongData`.

        :func:`mudata.read_h5mu` returns a plain :class:`mudata.MuData`; this
        method re-instantiates as :class:`LongData` so the subclass surface
        (aliases, ``require``, catalog) is preserved.

        If the file contains a ``/uns/catalog/`` group written by
        :meth:`write_h5mu` under ``on_catalog="serialize"``, the catalog is
        deserialized via :meth:`TranscriptCatalog.from_h5` and attached.

        anndata auto-parses the unknown ``uns/catalog`` subgroup as a
        nested dict (and emits OldFormatWarning for every dataset inside);
        we suppress those warnings here and replace the parsed dict with a
        proper :class:`TranscriptCatalog` reconstructed via h5py.
        """
        import h5py

        from sclr.core.catalog import TranscriptCatalog

        with mudata.set_options(pull_on_update=False), warnings.catch_warnings():
            # Filter the per-dataset old-format warnings raised by anndata
            # when it parses our catalog subgroup (encoding-less by design).
            warnings.filterwarnings(
                "ignore", message=r"Element .* was written without encoding metadata"
            )
            mdata = mudata.read_h5mu(filename, **kwargs)
        ld = cls.from_mudata(mdata)

        # Discard the auto-parsed nested dict — we want the typed object.
        if "catalog" in ld.uns:
            del ld.uns["catalog"]

        with h5py.File(filename, "r") as f:
            if "uns" in f and "catalog" in f["uns"]:
                ld.catalog = TranscriptCatalog.from_h5(f["uns/catalog"])
        return ld

    @classmethod
    def from_mudata(cls, mdata: MuData) -> "LongData":
        """Construct a :class:`LongData` from a generic :class:`MuData`.

        Modality keys must satisfy the scLR contract (``gene`` required,
        others limited to the optional set). ``uns`` is copied over.
        """
        modalities = {name: ad for name, ad in mdata.mod.items()}
        obj = cls(modalities)
        for key, val in mdata.uns.items():
            obj.uns[key] = val
        return obj

    def copy(self) -> "LongData":
        """Return a deep copy as a new :class:`LongData`.

        Overrides :meth:`mudata.MuData.copy`, whose default
        ``_init_from_dict_`` path passes the modality dict under the
        keyword ``data=``; our ``__init__`` expects ``modalities=``, so the
        inherited path raises ``TypeError``. Equally, plain
        :func:`copy.deepcopy` trips on AnnData's backing-file ``weakref``
        machinery. This method sidesteps both: each modality is duplicated
        via :meth:`anndata.AnnData.copy` and the resulting dict is fed
        through our own constructor.
        """
        import copy as _copy

        modalities = {name: ad.copy() for name, ad in self.mod.items()}
        new = type(self)(modalities)
        for key, val in self.uns.items():
            new.uns[key] = _copy.deepcopy(val)
        return new

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        # Reuse MuData's structured repr, but mark the subclass and the catalog.
        base = super().__repr__()
        # MuData starts with "MuData object with n_obs × n_vars = ..."
        # Replace the leading token so users see the right class.
        if base.startswith("MuData object"):
            base = f"LongData object" + base[len("MuData object"):]
        catalog_line = "\n  catalog: present" if self.has_catalog else "\n  catalog: <none>"
        return base + catalog_line

    # ------------------------------------------------------------------
    # Private validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_modalities(modalities: Mapping[str, AnnData]) -> None:
        if GENE not in modalities:
            raise ModalityMissingError(
                f"LongData requires a {GENE!r} modality. "
                f"Got {sorted(modalities)!r}."
            )
        unknown = set(modalities) - ALL_MODALITIES
        if unknown:
            raise ValidationError(
                f"Unknown modality keys: {sorted(unknown)!r}. "
                f"Allowed: {sorted(ALL_MODALITIES)!r}."
            )
        for name, adata in modalities.items():
            if not isinstance(adata, AnnData):
                raise ValidationError(
                    f"Modality {name!r} must be AnnData, got "
                    f"{type(adata).__name__}."
                )

    @staticmethod
    def _align_cells(
        modalities: dict[str, AnnData],
        *,
        strict: bool,
    ) -> dict[str, AnnData]:
        """Enforce that every modality has the same ``obs_names`` as ``gene``.

        Set mismatch → :class:`CellAlignmentError`.
        Order mismatch with ``strict=True`` → :class:`CellAlignmentError`.
        Order mismatch with ``strict=False`` → reorder by ``[gene_obs_names].copy()``.
        """
        ref = list(modalities[GENE].obs_names)
        ref_set = set(ref)

        for k, ad in list(modalities.items()):
            cur = list(ad.obs_names)
            cur_set = set(cur)

            if cur_set != ref_set:
                only_in_ref = ref_set - cur_set
                only_in_mod = cur_set - ref_set
                raise CellAlignmentError(
                    f"Modality {k!r} obs_names disagree with {GENE!r}: "
                    f"{len(only_in_ref)} in gene-only, "
                    f"{len(only_in_mod)} in {k}-only. "
                    f"Fix upstream barcodes (e.g. `pp.harmonize_barcodes(...)`) "
                    f"before constructing LongData."
                )

            if cur != ref:
                if strict:
                    raise CellAlignmentError(
                        f"Modality {k!r} obs_names match {GENE!r} as a set but "
                        f"not in order. Pass `strict=False` to reorder silently."
                    )
                modalities[k] = ad[ref].copy()

        return modalities
