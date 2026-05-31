"""Resolve BAM paths from a :class:`~lrdata.LongData` BAM-provenance table.

Every BAM-consuming entry point in :mod:`sclr.bam` (and BAM-backed plot
functions) routes path resolution through this helper instead of
accepting a ``bam_paths=`` kwarg. The contract:

- The provenance lives in ``ldata.obs[sample_col]`` (cell → sample
  identifier) plus ``ldata.uns["bams"]`` (sample identifier → path).
- The cell barcode used to look up alignments comes from
  ``ldata.obs["raw_barcode"]`` (canonical column per
  plan D17). Readers must populate this column.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import pandas as pd

from lrdata import LongData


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
    for sample_name, grp in sub.groupby(sample_col, sort=False):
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
