"""Resolve ``ldata.bams`` and ``ldata.obs["raw_barcode"]`` into a :class:`BamContext`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd
from lrdata import LongData

from sclr.bam._bc import build_bam_bc_to_cell


@dataclass(frozen=True, slots=True)
class BamContext:
    """Resolved BAM paths, cell list, and per-BAM ``{raw_barcode -> obs_name}`` maps.

    Every BAM walker opens ``paths``, matches reads against
    ``bc_map_for(path)`` and maps cell names to matrix rows through
    ``cell_to_idx``.

    Barcode maps are scoped **per BAM** (``bc_by_path`` /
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
        bc_map = self.bc_by_path.get(str(path))
        if bc_map is None:
            msg = f"{path!r} is not one of this context's BAMs ({list(self.bc_by_path)!r}); pass a path from ctx.paths"
            raise ValueError(msg)
        return bc_map


def resolve_bam_context(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    cells: Iterable[str] | None = None,
) -> BamContext:
    """Build the :class:`BamContext` for ``cells`` (default: ``ldata.obs.index``).

    Raises
    ------
    ValueError
        ``ldata.bams`` is unset, ``sample_col`` or ``raw_barcode`` is not an
        ``obs`` column, ``cells`` contains unknown or duplicate ids, a cell's
        sample has no (or conflicting) BAM row, or two cells of the **same**
        BAM share a raw barcode.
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
    sample_to_path: dict[object, str] = {}
    for sample_name, path in zip(relevant["sample_name"], relevant["path"], strict=True):
        path_s = str(path)
        prev = sample_to_path.get(sample_name)
        if prev is not None and prev != path_s:
            msg = f"ldata.bams has conflicting paths for {sample_col}={sample_name!r}: {prev!r} vs {path_s!r}"
            raise ValueError(msg)
        sample_to_path[sample_name] = path_s

    if cells is None:
        cell_index = ldata.obs.index
        cell_list = list(cell_index)
    else:
        cell_list = list(cells)
        cell_index = pd.Index(cell_list)
        if cell_index.has_duplicates:
            dups = list(cell_index[cell_index.duplicated()][:3])
            msg = f"`cells` contains duplicate cell id(s) (e.g. {dups!r}); pass unique obs_names"
            raise ValueError(msg)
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
        path_cells, path_raws = grouped.setdefault(sample_to_path[sample_name], ([], []))
        path_cells.extend(grp.index)
        path_raws.extend(grp["raw_barcode"])
    bc_by_path: dict[str, dict[str, str]] = {}
    for path, (path_cells, path_raws) in grouped.items():
        try:
            bc_by_path[path] = build_bam_bc_to_cell(path_cells, path_raws)
        except ValueError as err:
            msg = f"invalid raw_barcode map for BAM {path!r}: {err}"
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
        msg = f"{len(unknown)} unknown gene_id(s) not in the catalog (first: {unknown[:3]!r})"
        raise ValueError(msg)
    return gene_list
