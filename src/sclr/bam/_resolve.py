"""Resolve BAM paths from a :class:`~lrdata.LongData` BAM-provenance table.

Every BAM-consuming entry point in :mod:`sclr.bam` and BAM-backed plot
functions routes path resolution through this helper. The contract:

- The provenance lives in ``ldata.obs[sample_col]`` (cell → sample
  identifier) plus ``ldata.uns["bams"]`` (sample identifier → path).
- The cell barcode used to look up alignments comes from
  ``ldata.obs["raw_barcode"]``. Readers must populate this column.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import pandas as pd

from lrdata import LongData
from sclr._resolvers import gene_modality


class BamSlice(NamedTuple):
    """A BAM file plus the cells whose reads come from it.

    ``sample_name``
        Value from ``obs[sample_col]`` shared by the listed cells.
    ``path``
        Filesystem path of the BAM (as a string).
    ``cells``
        ``obs_names`` belonging to this BAM.
    ``raw_barcodes``
        Per-cell raw barcode string from ``obs["raw_barcode"]`` for
        every cell in ``cells``, in the same order. BAM walkers use
        this to map alignment ``CB`` tags back to ``ldata`` rows.
    """

    sample_name: str
    path: str
    cells: list[str]
    raw_barcodes: list[str]


@dataclass(slots=True)
class BamContext:
    """Pre-resolved bookkeeping shared by every BAM walker.

    Construct via :func:`resolve_bam_context` — never instantiate directly.

    The barcode → cell lookup is **scoped per BAM** (``bc_by_path`` /
    :meth:`bc_map_for`), not global: two samples routinely reuse the same
    10x / Visium barcode whitelist, so after :func:`sclr.concat` the same
    ``raw_barcode`` names a different cell in each sample. Which BAM a read
    comes from is what disambiguates it, and ``obs[sample_col]`` +
    ``ldata.bams`` record exactly that. A collision *within* one BAM's own
    cell set is still ambiguous and still raises.
    """

    paths: list[str]  # unique BAM paths, in first-seen slice order
    cells: list[str]
    cell_to_idx: dict[str, int]
    n_cells: int
    bc_by_path: dict[str, dict[str, str]]
    sample_col: str
    slices: list[BamSlice]  # raw slices for per-sample iteration

    def bc_map_for(self, path: str) -> dict[str, str]:
        """The ``{raw_barcode -> obs_name}`` map for one BAM's own cells.

        Walkers must match a read only against the map of the BAM the read
        came from — matching against another BAM's map (or a global one)
        would mis-assign reads whenever samples share barcode strings.
        """
        try:
            return self.bc_by_path[str(path)]
        except KeyError:
            known = list(self.bc_by_path)
            raise ValueError(
                f"BamContext.bc_map_for: {path!r} is not one of this "
                f"context's BAMs ({known!r}). Pass a path from ctx.paths."
            ) from None


def resolve_bam_slices(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    cells: Iterable[str] | None = None,
) -> list[BamSlice]:
    """Return one :class:`BamSlice` per sample whose cells must be walked.

    Parameters
    ----------
    ldata
        Source LongData with ``ldata.bams`` populated.
    sample_col
        Column on ``ldata.obs`` carrying the per-cell sample identifier.
        Default ``"sample_name"``.
    cells
        Optional iterable of ``obs_names`` to restrict to. When ``None``
        (default), all cells contribute. When provided, every entry must
        exist on ``ldata.obs``; otherwise :class:`ValueError`.

    Raises
    ------
    ValueError
        ``ldata.bams`` is ``None`` (no BAM provenance attached);
        ``sample_col`` not in ``ldata.obs.columns``; ``raw_barcode``
        not in ``ldata.obs.columns``; one or more requested cells
        lack a sample tag or a matching BAM row.
    """
    bams = ldata.bams
    if bams is None:
        raise ValueError(
            "BAM-consuming operations require ldata.bams to be set. "
            "Call ldata.add_bam(path, sample_name=...) or pass "
            "bam_path=... to the reader."
        )
    if sample_col not in ldata.obs.columns:
        raise ValueError(
            f"ldata.obs has no column {sample_col!r}. Populate it via "
            f"`ldata.add_bam(...)` or pass sample_col= to override."
        )
    if "raw_barcode" not in ldata.obs.columns:
        raise ValueError(
            "ldata.obs has no column 'raw_barcode'. BAM walkers match "
            "alignment CB tags via this column; populate it from the "
            "upstream BAM (readers do this automatically)."
        )

    relevant_bams = bams[bams["sample_col"] == sample_col]
    sample_to_path: dict[str, str] = dict(
        zip(relevant_bams["sample_name"], relevant_bams["path"])
    )

    if cells is None:
        cell_index = ldata.obs.index
    else:
        cell_list = list(cells)
        unknown = [c for c in cell_list if c not in ldata.obs.index]
        if unknown:
            raise ValueError(
                f"resolve_bam_slices: {len(unknown)} cell(s) not in "
                f"obs.index (e.g. {unknown[:3]!r})."
            )
        cell_index = pd.Index(cell_list)

    sub = ldata.obs.loc[cell_index, [sample_col, "raw_barcode"]]
    missing_sample = sub[sample_col].isna()
    if missing_sample.any():
        n = int(missing_sample.sum())
        offenders = list(sub.index[missing_sample][:3])
        raise ValueError(
            f"{n} cell(s) have no value in obs[{sample_col!r}] "
            f"(e.g. {offenders!r}); cannot resolve their BAM file."
        )

    out: list[BamSlice] = []
    # observed=True: a categorical sample column keeps every category after
    # subsetting, and an unused one would otherwise arrive here as an empty
    # group and be reported as cells with no matching ldata.bams row.
    for sample_name, grp in sub.groupby(sample_col, sort=False, observed=True):
        if sample_name not in sample_to_path:
            raise ValueError(
                f"{len(grp)} cell(s) carry sample_name={sample_name!r} "
                f"but ldata.bams has no row for this (sample_col, "
                f"sample_name) pair. Call ldata.add_bam(...)."
            )
        out.append(BamSlice(
            sample_name=str(sample_name),
            path=str(sample_to_path[sample_name]),
            cells=list(grp.index),
            raw_barcodes=list(grp["raw_barcode"]),
        ))
    return out


def resolve_bam_context(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    cells: Iterable[str] | None = None,
) -> BamContext:
    """Resolve the shared BAM-walk bookkeeping in one call.

    Every ``bam.*`` entry point needs the same five lines of preamble
    (resolve slices → paths → cells → bc map → cell index).  This
    function returns them as a single :class:`BamContext` so callers
    can destructure::

        ctx = resolve_bam_context(ldata, sample_col="sample_name")
        for path in ctx.paths:
            with open_bam(path, ...) as bh:
                ...

    A multi-sample container (e.g. from :func:`sclr.concat`) is fully
    supported: each BAM gets its own barcode map covering only the cells
    whose ``obs[sample_col]`` points at it, so barcodes recycled across
    samples (the norm for 10x / Visium sections) resolve unambiguously.

    Parameters
    ----------
    ldata
        Source :class:`LongData` with ``.bams`` and ``obs["raw_barcode"]``.
    sample_col
        Column on ``ldata.obs`` carrying the per-cell sample identifier.
    cells
        Optional subset of ``obs_names``.  When ``None``, all cells
        from ``ldata.mod["gene"].obs_names`` are used.

    Raises
    ------
    ValueError
        BAM provenance or ``raw_barcode`` column is missing;
        ``cells`` contains entries not in ``ldata.obs``; two cells
        assigned to the **same** BAM share a raw barcode (that read
        really is ambiguous).
    """
    slices = resolve_bam_slices(ldata, sample_col=sample_col, cells=cells)
    cell_list = list(gene_modality(ldata).obs_names) if cells is None else list(cells)
    from sclr.bam._bc import build_bam_bc_to_cell

    # One barcode map per BAM, over every slice pointing at it.
    paths: list[str] = []
    grouped: dict[str, tuple[list[str], list[str]]] = {}
    for s in slices:
        if s.path not in grouped:
            paths.append(s.path)
            grouped[s.path] = ([], [])
        grouped[s.path][0].extend(s.cells)
        grouped[s.path][1].extend(s.raw_barcodes)
    bc_by_path: dict[str, dict[str, str]] = {}
    for path, (path_cells, path_raws) in grouped.items():
        try:
            bc_by_path[path] = build_bam_bc_to_cell(path_cells, path_raws)
        except ValueError as err:
            raise ValueError(
                f"resolve_bam_context: cells assigned to BAM {path!r} are "
                f"ambiguous — {err}"
            ) from err
    return BamContext(
        paths=paths,
        cells=cell_list,
        cell_to_idx={c: i for i, c in enumerate(cell_list)},
        n_cells=len(cell_list),
        bc_by_path=bc_by_path,
        sample_col=sample_col,
        slices=slices,
    )
