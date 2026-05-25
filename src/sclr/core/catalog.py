"""Structural transcript / gene / junction catalog.

A self-contained, serializable registry of genomic structure plus the
cross-feature linkages that downstream tools (DTU, sashimi, PSI, event
detection) need. Lives at ``LongData.uns['catalog']``.

Implements GTF parsing (via :mod:`sclr.core.gtf`), event detection (via
:mod:`sclr.core.events`), in-memory queries, and round-trippable h5
serialization for the seven tables + the ``tx2junctions`` sparse map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._constants import EVENT_TYPES
from sclr._exceptions import ValidationError


# ---------------------------------------------------------------------------
# h5 IO helpers (catalog-private)
#
# Convention:
#   - Each DataFrame → its own h5 group: one dataset per column, plus an
#     ``_index`` dataset for the index. Each dataset carries a ``dtype`` attr
#     (``"int" | "float" | "bool" | "str" | "list_str"``) for unambiguous
#     reconstruction. The group also stores ``_index.attrs["name"]`` when the
#     DataFrame has a named index (e.g. events.index.name == "event_id").
#   - List-of-string columns (events.{inclusion,exclusion}_junctions) are
#     JSON-encoded per row into a single variable-length string dataset.
#   - The ``tx2junctions`` CSR matrix → a group with ``data``/``indices``/
#     ``indptr`` datasets and a ``shape`` attr.
#
# This format is not anndata-compatible by design; the catalog is our own
# data structure and we control both ends of the IO.
# ---------------------------------------------------------------------------


def _str_dtype() -> h5py.Datatype:
    return h5py.string_dtype(encoding="utf-8")


def _decode(value):
    """h5py returns bytes for vlen-str datasets on some configs; normalize to str."""
    return value.decode() if isinstance(value, bytes) else value


def _write_column(
    group: h5py.Group, name: str, series: pd.Series, *, is_list: bool
) -> None:
    """Write a pandas Series under ``group/name`` with a self-describing dtype attr."""
    values = series.values
    if is_list:
        encoded = np.asarray(
            ["" if v is None else json.dumps(list(v)) for v in values],
            dtype=object,
        )
        ds = group.create_dataset(name, data=encoded, dtype=_str_dtype())
        ds.attrs["dtype"] = "list_str"
        return

    kind = values.dtype.kind
    if values.dtype == bool or kind == "b":
        ds = group.create_dataset(name, data=values.astype(bool))
        ds.attrs["dtype"] = "bool"
    elif kind in ("i", "u"):
        ds = group.create_dataset(name, data=np.asarray(values, dtype=np.int64))
        ds.attrs["dtype"] = "int"
    elif kind == "f":
        ds = group.create_dataset(name, data=np.asarray(values, dtype=np.float64))
        ds.attrs["dtype"] = "float"
    elif kind in ("O", "U", "S"):
        strs = np.asarray(
            [
                ""
                if v is None or (isinstance(v, float) and np.isnan(v))
                else str(v)
                for v in values
            ],
            dtype=object,
        )
        ds = group.create_dataset(name, data=strs, dtype=_str_dtype())
        ds.attrs["dtype"] = "str"
    else:
        raise ValidationError(
            f"unsupported column dtype {values.dtype!r} for column {name!r}"
        )


def _read_column(group: h5py.Group, name: str):
    """Reverse of :func:`_write_column`. Returns a list/array matching the original."""
    ds = group[name]
    arr = ds[...]
    hint = ds.attrs.get("dtype")
    if isinstance(hint, bytes):
        hint = hint.decode()

    if hint == "list_str":
        return [
            json.loads(_decode(s)) if _decode(s) else []
            for s in arr
        ]
    if hint == "bool":
        return arr.astype(bool)
    if hint == "int":
        return np.asarray(arr, dtype=np.int64)
    if hint == "float":
        return np.asarray(arr, dtype=np.float64)
    if hint == "str" or arr.dtype.kind in ("O", "S"):
        return [_decode(s) for s in arr]
    return arr


def _write_df(
    group: h5py.Group, df: pd.DataFrame, *, list_cols: tuple[str, ...] = ()
) -> None:
    """Write a DataFrame to ``group``: ``_index`` + one dataset per column.

    Column order is pinned via the ``columns`` group attribute (h5py
    ``group.keys()`` does not guarantee insertion order across versions /
    storage backends; without this attr, round-tripping can shuffle cols).
    """
    _write_column(group, "_index", pd.Series(np.asarray(df.index)), is_list=False)
    if df.index.name is not None:
        group["_index"].attrs["name"] = str(df.index.name)
    cols = list(df.columns)
    group.attrs["columns"] = np.asarray(cols, dtype=object)
    list_col_set = set(list_cols)
    for col in cols:
        _write_column(group, col, df[col], is_list=col in list_col_set)


def _read_df(group: h5py.Group) -> pd.DataFrame:
    """Reverse of :func:`_write_df`. List-of-str columns are recovered from the
    per-dataset ``dtype`` attribute, so the caller doesn't need to pre-declare them."""
    index = _read_column(group, "_index")
    idx_name = group["_index"].attrs.get("name")
    if isinstance(idx_name, bytes):
        idx_name = idx_name.decode()

    cols_attr = group.attrs.get("columns")
    if cols_attr is not None:
        cols = [c.decode() if isinstance(c, bytes) else c for c in cols_attr]
    else:
        # legacy / hand-written groups without the attr — fall back to
        # whatever order the backend gives us
        cols = [k for k in group.keys() if k != "_index"]

    data = {col: _read_column(group, col) for col in cols}
    return pd.DataFrame(data, index=pd.Index(index, name=idx_name))


def _write_csr(group: h5py.Group, mat: sp.csr_matrix) -> None:
    group.create_dataset("data", data=mat.data)
    group.create_dataset("indices", data=np.asarray(mat.indices, dtype=np.int64))
    group.create_dataset("indptr", data=np.asarray(mat.indptr, dtype=np.int64))
    group.attrs["shape"] = np.asarray(mat.shape, dtype=np.int64)


def _read_csr(group: h5py.Group) -> sp.csr_matrix:
    data = group["data"][...]
    indices = group["indices"][...]
    indptr = group["indptr"][...]
    shape = tuple(int(x) for x in group.attrs["shape"])
    return sp.csr_matrix((data, indices, indptr), shape=shape)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


class TranscriptCatalog:
    """Registry of genomic structure and cross-feature linkages.

    Parameters
    ----------
    genes
        Indexed by ``gene_id``. Columns include
        ``chrom``, ``start``, ``end``, ``strand``, ``biotype``, ``name``.
    transcripts
        Indexed by ``tx_id``. Columns include
        ``gene_id``, ``chrom``, ``start``, ``end``, ``strand``,
        ``length``, ``biotype``, etc.
    exons
        Long-form table; one row per exon. Columns: ``tx_id``, ``exon_number``,
        ``chrom``, ``start``, ``end``.
    junctions
        Indexed by ``junction_id`` (``chrom:start-end:strand``). Columns
        include ``chrom``, ``start``, ``end``, ``strand``, ``motif``,
        ``canonical``, ``novel``, ``gene_id``, ``gene_ids_all``.
    tx2junctions
        Boolean CSR of shape ``(n_transcripts, n_junctions)``. Row order
        matches ``transcripts.index``; column order matches ``junctions.index``.
    cds, utr
        Optional long-form tables with CDS / UTR coordinates per transcript.
    events
        Optional ``pd.DataFrame`` populated by :meth:`detect_events`. Indexed
        by SUPPA2-format ``event_id``.
    """

    def __init__(
        self,
        *,
        genes: pd.DataFrame,
        transcripts: pd.DataFrame,
        exons: pd.DataFrame,
        junctions: pd.DataFrame,
        tx2junctions: sp.csr_matrix,
        cds: pd.DataFrame | None = None,
        utr: pd.DataFrame | None = None,
        events: pd.DataFrame | None = None,
    ) -> None:
        self.genes = genes
        self.transcripts = transcripts
        self.exons = exons
        self.junctions = junctions
        self.tx2junctions = tx2junctions
        self.cds = cds
        self.utr = utr
        self.events = events
        self._validate()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        n_tx = len(self.transcripts)
        n_jc = len(self.junctions)

        if not sp.issparse(self.tx2junctions):
            raise ValidationError("tx2junctions must be a scipy.sparse matrix.")
        if self.tx2junctions.shape != (n_tx, n_jc):
            raise ValidationError(
                f"tx2junctions shape {self.tx2junctions.shape} does not match "
                f"(n_transcripts={n_tx}, n_junctions={n_jc})."
            )

        # transcripts.gene_id must reference rows in genes
        if "gene_id" not in self.transcripts.columns:
            raise ValidationError("transcripts must have a 'gene_id' column.")
        missing_genes = set(self.transcripts["gene_id"]) - set(self.genes.index)
        if missing_genes:
            raise ValidationError(
                f"{len(missing_genes)} gene_id(s) in transcripts not present in "
                f"genes table (e.g. {sorted(missing_genes)[:3]!r})."
            )

    # ------------------------------------------------------------------
    # Construction from GTF — stub
    # ------------------------------------------------------------------

    @classmethod
    def from_gtf(
        cls,
        path: str | Path,
    ) -> "TranscriptCatalog":
        """Build a catalog from a GTF / GFF file.

        Parameters
        ----------
        path
            Path to a GTF or GFF (gzipped accepted, auto-detected by suffix).

        Returns
        -------
        TranscriptCatalog
            A fully populated catalog with genes, transcripts, exons,
            junctions, and the ``tx2junctions`` sparse mapping. CDS / UTR
            tables are populated only if those features are present in
            the input file. ``events`` is left as ``None`` until
            :meth:`detect_events` is called.

        Raises
        ------
        FileNotFoundError
            ``path`` does not exist.
        ValidationError
            The file is malformed, lacks required attributes, or has
            pathological exon overlaps.
        """
        from sclr.core.gtf import parse_gtf

        tables = parse_gtf(path)
        return cls(
            genes=tables["genes"],
            transcripts=tables["transcripts"],
            exons=tables["exons"],
            junctions=tables["junctions"],
            tx2junctions=tables["tx2junctions"],
            cds=tables["cds"],
            utr=tables["utr"],
        )

    # ------------------------------------------------------------------
    # Event detection — stub
    # ------------------------------------------------------------------

    def detect_events(
        self,
        types: Iterable[str] = EVENT_TYPES,
        *,
        min_transcripts_per_gene: int = 2,
    ) -> pd.DataFrame:
        """Populate :attr:`events` with SUPPA2-style local splicing events.

        Parameters
        ----------
        types
            Iterable of event type names to detect. Default: all seven
            (``SE``, ``A5SS``, ``A3SS``, ``RI``, ``MX``, ``AF``, ``AL``).
        min_transcripts_per_gene
            Skip genes with fewer than this many transcripts.

        Returns
        -------
        pandas.DataFrame
            Events indexed by SUPPA2-format event_id. Also stored on
            ``self.events``. Re-running overwrites the previous events table.
        """
        from sclr.core.events import detect_events as _detect

        self.events = _detect(
            self.transcripts,
            self.exons,
            self.junctions,
            types=types,
            min_transcripts_per_gene=min_transcripts_per_gene,
        )
        return self.events

    # ------------------------------------------------------------------
    # Productivity (FLAIR-style PRO/PTC/NST/NGO)
    # ------------------------------------------------------------------

    def predict_productivity(
        self,
        *,
        ptc_window_nt: int = 55,
        fasta: str | Path | None = None,
        write: bool = True,
    ) -> pd.Series:
        """Classify every transcript as PRO/PTC/NST/NGO.

        See :func:`sclr.core.productivity.predict_productivity` for the
        full contract. When ``write=True`` (default), the result is
        attached to ``self.transcripts['productivity']`` (Categorical)
        and ``self.transcripts['nmd']`` (bool shorthand) is overwritten
        with ``productivity == 'PTC'``.
        """
        from sclr.core.productivity import predict_productivity as _impl

        return _impl(
            self,
            ptc_window_nt=ptc_window_nt,
            fasta=fasta,
            write=write,
        )

    # ------------------------------------------------------------------
    # Splice-site motif scoring (MaxEntScan / SpliceAI)
    # ------------------------------------------------------------------

    def score_motifs(
        self,
        fasta: "str | Path",
        *,
        method: str = "maxent",
        write: bool = True,
        spliceai_batch_size: int = 16,
        spliceai_n_jobs_models: int = 5,
    ) -> pd.DataFrame:
        """Annotate every junction with donor + acceptor motif strength.

        Thin wrapper over
        :func:`sclr.core.junction_motif.score_motifs`. See that
        function's docstring for full semantics, output column names,
        the SpliceAI license caveat, and the warnings emitted on
        chrom-naming mismatches / chromosome-edge truncation /
        unresolved strand.

        Parameters
        ----------
        fasta
            Path to a reference FASTA matching ``self.junctions['chrom']``.
        method
            ``"maxent"`` (default) uses the inline MaxEntScan
            implementation and writes columns ``maxent_5p`` /
            ``maxent_3p`` on ``self.junctions`` when ``write=True``.
            ``"spliceai"`` requires ``pip install sclr[spliceai]`` and
            writes ``spliceai_donor`` / ``spliceai_acceptor``.
        write
            When True (default), the score columns are added to
            ``self.junctions`` in place. The returned DataFrame is
            populated either way.
        spliceai_batch_size, spliceai_n_jobs_models
            Forwarded to the SpliceAI branch; ignored for
            ``method="maxent"``. See
            :func:`sclr.core.junction_motif.score_motifs` for details.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``self.junctions.index`` with the two score
            columns matching ``method``.
        """
        from sclr.core.junction_motif import score_motifs as _impl
        return _impl(
            self, fasta,
            method=method, write=write,
            spliceai_batch_size=spliceai_batch_size,
            spliceai_n_jobs_models=spliceai_n_jobs_models,
        )

    # ------------------------------------------------------------------
    # Splice graph + bubble detection
    # ------------------------------------------------------------------

    def build_splice_graph(
        self,
        gene_id: str,
        *,
        include_termini: bool = True,
        max_paths_per_bubble: int = 8,
    ):
        """Build a per-gene splice graph and detect alternative-splicing
        bubbles. See :func:`sclr.core.splice_graph.build_splice_graph`.
        """
        from sclr.core.splice_graph import build_splice_graph as _impl

        return _impl(
            self, gene_id,
            include_termini=include_termini,
            max_paths_per_bubble=max_paths_per_bubble,
        )

    # ------------------------------------------------------------------
    # Per-process transcript-geometry cache
    # ------------------------------------------------------------------

    def register(self, tx_id: str, data=None):
        """Cache or fetch parsed transcript geometry on the catalog.

        DESIGN §5. Plotting loops (``pl.tracks`` / ``pl.read_stack`` /
        ``pl.coverage``) call this with ``tx_id`` only to fetch a
        memoized geometry record (exons, CDS, UTR coords + mRNA
        length). The first call for a given ``tx_id`` builds the
        record from ``self.exons`` / ``cds`` / ``utr`` and stores it;
        subsequent calls return it without re-walking the catalog
        tables.

        Parameters
        ----------
        tx_id
            Transcript identifier in ``self.transcripts.index``.
        data
            Optional dict to register directly (used by tests / loaders
            that already have the geometry). When ``None``, computed
            from the catalog.

        Returns
        -------
        dict
            ``{"exons": DataFrame, "cds": DataFrame, "utr": DataFrame,
            "strand": str, "chrom": str, "mrna_len": int}``.

        Raises
        ------
        KeyError
            ``tx_id`` not in ``self.transcripts.index``.
        """
        if tx_id not in self.transcripts.index:
            raise KeyError(f"transcript {tx_id!r} not in catalog.")
        if not hasattr(self, "_register_cache"):
            self._register_cache: dict[str, dict] = {}
        if data is not None:
            self._register_cache[tx_id] = data
            return data
        if tx_id in self._register_cache:
            return self._register_cache[tx_id]
        ex = self.exons[self.exons["tx_id"] == tx_id].sort_values("start")
        if ex.empty:
            raise ValidationError(
                f"register: transcript {tx_id!r} has no exons in catalog.exons."
            )
        cds = (
            self.cds[self.cds["tx_id"] == tx_id]
            if self.cds is not None else pd.DataFrame()
        )
        utr = (
            self.utr[self.utr["tx_id"] == tx_id]
            if self.utr is not None else pd.DataFrame()
        )
        record = {
            "exons": ex,
            "cds": cds,
            "utr": utr,
            "strand": str(ex.iloc[0]["strand"]),
            "chrom": str(ex.iloc[0]["chrom"]),
            "mrna_len": int((ex["end"] - ex["start"] + 1).sum()),
        }
        self._register_cache[tx_id] = record
        return record

    def clear_register(self) -> None:
        """Drop the transcript-geometry cache. Useful when the catalog mutates."""
        if hasattr(self, "_register_cache"):
            self._register_cache.clear()

    # ------------------------------------------------------------------
    # SQANTI3 novelty classification
    # ------------------------------------------------------------------

    def classify_sqanti(
        self,
        reference: "TranscriptCatalog",
        *,
        tss_tolerance: int = 50,
        polya_tolerance: int = 50,
        fasta: str | Path | None = None,
        write: bool = True,
    ) -> pd.DataFrame:
        """Assign SQANTI3-style novelty category against a reference catalog.

        See :func:`sclr.core.sqanti.classify_sqanti` for the full
        contract. When ``write=True`` (default), the seven result
        columns are merged into ``self.transcripts``.
        """
        from sclr.core.sqanti import classify_sqanti as _impl

        return _impl(
            self,
            reference,
            tss_tolerance=tss_tolerance,
            polya_tolerance=polya_tolerance,
            fasta=fasta,
            write=write,
        )

    # ------------------------------------------------------------------
    # Coordinate mapping (intron-compressed display)
    # ------------------------------------------------------------------

    @property
    def coords(self) -> "_CoordsFactory":
        """Factory for :class:`~sclr.core.coords.GenomicMapper` instances.

        Use as ``catalog.coords.from_gene(gene_id, intron_scale=0.15)``.
        See :class:`~sclr.core.coords.GenomicMapper` for the full
        signature.
        """
        return _CoordsFactory(self)

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def get_exons(self, tx_id: str) -> pd.DataFrame:
        """All exons of a given transcript, ordered by ``exon_number``."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        out = self.exons[self.exons["tx_id"] == tx_id]
        if "exon_number" in out.columns:
            out = out.sort_values("exon_number")
        return out

    def get_cds(self, tx_id: str) -> pd.DataFrame:
        """CDS regions of a transcript. Empty if no CDS table."""
        if self.cds is None:
            return pd.DataFrame()
        return self.cds[self.cds["tx_id"] == tx_id]

    def get_utr(
        self,
        tx_id: str,
        side: Literal["5p", "3p"] | None = None,
    ) -> pd.DataFrame:
        """UTR regions of a transcript, optionally filtered by side."""
        if self.utr is None:
            return pd.DataFrame()
        out = self.utr[self.utr["tx_id"] == tx_id]
        if side is not None:
            out = out[out["side"] == side]
        return out

    def get_junctions(self, tx_id: str) -> list[str]:
        """All junction IDs used by a given transcript."""
        if tx_id not in self.transcripts.index:
            raise KeyError(f"{tx_id!r} not in transcripts.")
        idx = self.transcripts.index.get_loc(tx_id)
        col_indices = self.tx2junctions[idx].nonzero()[1]
        return list(self.junctions.index[col_indices])

    def txs_containing(self, junction_id: str) -> list[str]:
        """All transcript IDs that use a given junction."""
        if junction_id not in self.junctions.index:
            raise KeyError(f"{junction_id!r} not in junctions.")
        idx = self.junctions.index.get_loc(junction_id)
        row_indices = self.tx2junctions[:, idx].nonzero()[0]
        return list(self.transcripts.index[row_indices])

    # ------------------------------------------------------------------
    # IO — h5 round-trip
    # ------------------------------------------------------------------

    # Columns that hold lists of strings (currently only on the events
    # table). Centralized here so `from_h5` doesn't need a separate hint
    # for which columns to JSON-decode — the per-dataset `dtype` attr
    # written by `_write_column` is authoritative on read.
    _EVENT_LIST_COLS = ("inclusion_junctions", "exclusion_junctions")

    def to_h5(self, group: h5py.Group) -> None:
        """Serialize the catalog into ``group``.

        Layout under ``group``::

            genes/         _index + per-column datasets
            transcripts/   "
            exons/         "  (RangeIndex serialized as 0..N-1)
            junctions/     "
            cds/           "  (optional, only if self.cds is not None)
            utr/           "  (optional)
            events/        "  (optional; list-of-str cols JSON-encoded)
            tx2junctions/  data + indices + indptr datasets, shape attr

        Round-trips losslessly via :meth:`from_h5` for the dtypes we
        support (str, int, bool, list[str]).
        """
        _write_df(group.create_group("genes"), self.genes)
        _write_df(group.create_group("transcripts"), self.transcripts)
        _write_df(group.create_group("exons"), self.exons)
        _write_df(group.create_group("junctions"), self.junctions)
        if self.cds is not None:
            _write_df(group.create_group("cds"), self.cds)
        if self.utr is not None:
            _write_df(group.create_group("utr"), self.utr)
        if self.events is not None:
            _write_df(
                group.create_group("events"),
                self.events,
                list_cols=self._EVENT_LIST_COLS,
            )
        _write_csr(group.create_group("tx2junctions"), self.tx2junctions)

    @classmethod
    def from_h5(cls, group: h5py.Group) -> "TranscriptCatalog":
        """Reconstruct a catalog previously written by :meth:`to_h5`.

        Tables with a RangeIndex on write (``exons``, ``cds``, ``utr``)
        are restored with a fresh RangeIndex; tables with a string index
        (``genes``, ``transcripts``, ``junctions``, ``events``) preserve
        their index values and name.
        """
        genes = _read_df(group["genes"])
        transcripts = _read_df(group["transcripts"])
        exons = _read_df(group["exons"]).reset_index(drop=True)
        junctions = _read_df(group["junctions"])
        cds = _read_df(group["cds"]).reset_index(drop=True) if "cds" in group else None
        utr = _read_df(group["utr"]).reset_index(drop=True) if "utr" in group else None
        events = _read_df(group["events"]) if "events" in group else None
        tx2junctions = _read_csr(group["tx2junctions"])
        return cls(
            genes=genes,
            transcripts=transcripts,
            exons=exons,
            junctions=junctions,
            tx2junctions=tx2junctions,
            cds=cds,
            utr=utr,
            events=events,
        )

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        n_events = 0 if self.events is None else len(self.events)
        return (
            f"<TranscriptCatalog: "
            f"{len(self.genes)} genes, "
            f"{len(self.transcripts)} transcripts, "
            f"{len(self.exons)} exons, "
            f"{len(self.junctions)} junctions, "
            f"{n_events} events>"
        )


class _CoordsFactory:
    """Thin accessor returned by :attr:`TranscriptCatalog.coords`.

    Holds a reference to the parent catalog so users can write
    ``catalog.coords.from_gene(gene_id)`` without re-passing the
    catalog argument. Construction is delegated to
    :class:`~sclr.core.coords.GenomicMapper`.
    """

    __slots__ = ("_catalog",)

    def __init__(self, catalog: TranscriptCatalog) -> None:
        self._catalog = catalog

    def from_gene(self, gene_id: str, **kwargs):
        """Build a :class:`GenomicMapper` for ``gene_id``.

        Forwards all kwargs to :meth:`GenomicMapper.from_gene`.
        """
        from sclr.core.coords import GenomicMapper

        return GenomicMapper.from_gene(self._catalog, gene_id, **kwargs)

    def from_intervals(self, exons, **kwargs):
        """Build a :class:`GenomicMapper` from an arbitrary exon list."""
        from sclr.core.coords import GenomicMapper

        return GenomicMapper.from_intervals(exons, **kwargs)
