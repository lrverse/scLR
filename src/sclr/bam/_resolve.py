"""Resolve BAM paths, cells and barcode maps from a :class:`~lrdata.LongData`.

Provenance is ``ldata.obs[sample_col]`` (cell -> sample) plus ``ldata.bams``
(sample -> path); reads are matched to cells through ``ldata.obs["raw_barcode"]``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.bam._bc import build_bam_bc_to_cell


@dataclass(slots=True)
class BamContext:
    """Paths, cells and per-BAM barcode maps shared by every BAM walker.

    The barcode -> cell map is scoped per BAM (``bc_by_path`` /
    :meth:`bc_map_for`): samples routinely reuse one barcode whitelist, so
    after :func:`sclr.concat` the same raw barcode names a different cell
    in each sample, and the BAM a read comes from is what disambiguates it.
    """

    paths: list[str]
    cells: list[str]
    cell_to_idx: dict[str, int]
    n_cells: int
    bc_by_path: dict[str, dict[str, str]]

    def bc_map_for(self, path: str) -> dict[str, str]:
        """``{raw_barcode -> obs_name}`` for the cells of one BAM in this context."""
        try:
            return self.bc_by_path[str(path)]
        except KeyError:
            msg = f"{path!r} is not one of this context's BAMs ({list(self.bc_by_path)!r}); pass a path from ctx.paths"
            raise ValueError(msg) from None


def resolve_bam_context(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    cells: Iterable[str] | None = None,
) -> BamContext:
    """Build the :class:`BamContext` for ``cells`` (default: ``ldata.mod["gene"].obs_names``).

    Raises
    ------
    ValueError
        ``ldata.bams`` is unset, ``sample_col`` or ``raw_barcode`` is not an
        ``obs`` column, a cell is unknown, a cell's sample has no BAM row, or
        two cells of the **same** BAM share a raw barcode.
    """
    bams = ldata.bams
    if bams is None:
        msg = "BAM-consuming operations require ldata.bams; call ldata.add_bam(path, sample_name=...) or pass bam_path= to the reader"
        raise ValueError(msg)
    for col in (sample_col, "raw_barcode"):
        if col not in ldata.obs.columns:
            msg = f"ldata.obs has no column {col!r}"
            raise ValueError(msg)
    relevant = bams[bams["sample_col"] == sample_col]
    sample_to_path = dict(zip(relevant["sample_name"], relevant["path"], strict=False))

    if cells is None:
        cell_index = ldata.obs.index
        cell_list = list(gene_modality(ldata).obs_names)
    else:
        cell_list = list(cells)
        cell_index = pd.Index(cell_list)
        unknown = cell_index.difference(ldata.obs.index)
        if len(unknown):
            msg = f"{len(unknown)} cell(s) not in obs.index (e.g. {list(unknown[:3])!r})"
            raise ValueError(msg)

    sub = ldata.obs.loc[cell_index, [sample_col, "raw_barcode"]]
    missing = sub[sample_col].isna()
    if missing.any():
        msg = f"{int(missing.sum())} cell(s) have no value in obs[{sample_col!r}] (e.g. {list(sub.index[missing][:3])!r})"
        raise ValueError(msg)
    grouped: dict[str, tuple[list[str], list[str]]] = {}
    # observed=True: an unused category of a categorical sample column is not a sample without a BAM.
    for sample_name, grp in sub.groupby(sample_col, sort=False, observed=True):
        if sample_name not in sample_to_path:
            msg = f"{len(grp)} cell(s) carry {sample_col}={sample_name!r} but ldata.bams has no row for it; call ldata.add_bam(...)"
            raise ValueError(msg)
        path_cells, path_raws = grouped.setdefault(str(sample_to_path[sample_name]), ([], []))
        path_cells.extend(grp.index)
        path_raws.extend(grp["raw_barcode"])
    bc_by_path: dict[str, dict[str, str]] = {}
    for path, (path_cells, path_raws) in grouped.items():
        try:
            bc_by_path[path] = build_bam_bc_to_cell(path_cells, path_raws)
        except ValueError as err:
            msg = f"cells assigned to BAM {path!r} are ambiguous: {err}"
            raise ValueError(msg) from err
    return BamContext(
        paths=list(grouped),
        cells=cell_list,
        cell_to_idx={c: i for i, c in enumerate(cell_list)},
        n_cells=len(cell_list),
        bc_by_path=bc_by_path,
    )


def resolve_gene_ids(catalog, genes: Sequence[str] | None) -> list[str]:
    """Every catalog gene id, or ``genes`` checked against the catalog, each once (a gene walked twice would count twice)."""
    if genes is None:
        return [str(g) for g in catalog.genes.index]
    gene_list = list(dict.fromkeys(str(g) for g in genes))
    unknown = [g for g in gene_list if g not in catalog.genes.index]
    if unknown:
        msg = f"{len(unknown)} unknown gene_id(s) (first: {unknown[:3]!r})"
        raise ValueError(msg)
    return gene_list
