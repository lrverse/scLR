"""``{raw_barcode -> cell_name}`` maps from ``ldata.obs["raw_barcode"]``."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def build_bam_bc_to_cell(
    cells: Sequence[str],
    raw_barcodes: Sequence[str],
) -> dict[str, str]:
    """Map every raw barcode to its cell; position ``i`` of both inputs is one cell.

    Raises
    ------
    ValueError
        Lengths differ, a raw barcode is blank, or two cells share one
        raw barcode (the reads would be ambiguous).
    """
    cells_list, raws = list(cells), list(raw_barcodes)
    if len(cells_list) != len(raws):
        msg = f"cells has {len(cells_list)} entries but raw_barcodes has {len(raws)}; they must align by position"
        raise ValueError(msg)
    out: dict[str, str] = {}
    collisions: dict[str, list[str]] = {}
    blanks: list[str] = []
    for cell, raw in zip(cells_list, raws, strict=False):
        if raw is None or (isinstance(raw, float) and math.isnan(raw)) or raw == "":
            blanks.append(cell)
            continue
        raw_str = str(raw)
        if raw_str in out and out[raw_str] != cell:
            collisions.setdefault(raw_str, [out[raw_str]]).append(cell)
            continue
        out[raw_str] = cell
    if blanks:
        msg = f"{len(blanks)} cell(s) have a missing or empty raw_barcode (e.g. {blanks[:3]!r})"
        raise ValueError(msg)
    if collisions:
        examples = ", ".join(f"{raw!r} -> {names!r}" for raw, names in list(collisions.items())[:3])
        msg = f"{len(collisions)} raw-barcode collision(s): distinct cells share one obs['raw_barcode'] ({examples})"
        raise ValueError(msg)
    return out


def build_bam_bc_to_cell_from_obs(obs, *, cells: Iterable[str] | None = None) -> dict[str, str]:
    """:func:`build_bam_bc_to_cell` over ``obs["raw_barcode"]`` for ``cells`` (default: all rows)."""
    if "raw_barcode" not in obs.columns:
        msg = "obs has no 'raw_barcode' column; readers populate it, or assign it before BAM analyses"
        raise ValueError(msg)
    idx = list(obs.index) if cells is None else list(cells)
    return build_bam_bc_to_cell(idx, obs.loc[idx, "raw_barcode"].tolist())
