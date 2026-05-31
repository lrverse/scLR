"""Cell-barcode plumbing between :class:`~lrdata.LongData` cells and BAM tag values.

scLR readers populate ``ldata.obs["raw_barcode"]`` with the canonical
barcode string the upstream BAM emits in ``CB`` / ``BC`` tags (plan D17).
This module turns that column into a ``{raw_barcode -> obs_name}`` map
that BAM walkers consume.

The legacy strip-suffix-from-obs_names path is gone: any reader that
produces a ``LongData`` must populate ``obs["raw_barcode"]`` explicitly
(every shipped reader does so).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def build_bam_bc_to_cell(
    cells: Sequence[str],
    raw_barcodes: Sequence[str],
) -> dict[str, str]:
    """Build ``{raw_barcode -> canonical cell name}``.

    Parameters
    ----------
    cells
        Canonical cell identifiers (``obs_names`` of the LongData rows
        being analyzed).
    raw_barcodes
        The string each cell's reads carry in the BAM's barcode tag,
        aligned by position with ``cells``. Must have the same length
        as ``cells``; the i-th raw_barcode belongs to the i-th cell.

    Returns
    -------
    dict
        Maps every distinct raw barcode to its canonical cell name.

    Raises
    ------
    ValueError
        ``cells`` and ``raw_barcodes`` have different lengths; a
        raw barcode is empty / missing; two cells share a raw
        barcode (we refuse to pick a winner silently — caller must
        dedupe upstream).
    """
    cells_list = list(cells)
    raws = list(raw_barcodes)
    if len(cells_list) != len(raws):
        raise ValueError(
            f"build_bam_bc_to_cell: cells has {len(cells_list)} entries "
            f"but raw_barcodes has {len(raws)}; they must align by "
            f"position."
        )
    out: dict[str, str] = {}
    collisions: dict[str, list[str]] = {}
    blanks: list[str] = []
    for cell, raw in zip(cells_list, raws):
        if raw is None or (isinstance(raw, float) and raw != raw) or raw == "":
            blanks.append(cell)
            continue
        raw_str = str(raw)
        if raw_str in out and out[raw_str] != cell:
            collisions.setdefault(raw_str, [out[raw_str]]).append(cell)
            continue
        out[raw_str] = cell

    if blanks:
        raise ValueError(
            f"build_bam_bc_to_cell: {len(blanks)} cell(s) have a missing "
            f"or empty raw_barcode (e.g. {blanks[:3]!r}). Every cell "
            f"in a BAM-consuming operation must carry its raw barcode in "
            f"obs['raw_barcode']."
        )
    if collisions:
        examples = ", ".join(
            f"{raw!r} → {names!r}"
            for raw, names in list(collisions.items())[:3]
        )
        raise ValueError(
            f"build_bam_bc_to_cell: {len(collisions)} raw-barcode "
            f"collision(s) — distinct cells share the same "
            f"obs['raw_barcode']. First few: {examples}. Dedupe "
            f"upstream before calling BAM analyses."
        )
    return out


def build_bam_bc_to_cell_from_obs(obs, *, cells: Iterable[str] | None = None) -> dict[str, str]:
    """Convenience: pull ``raw_barcode`` straight off ``ldata.obs``.

    Parameters
    ----------
    obs
        A pandas DataFrame indexed by cell name with a ``raw_barcode``
        column (i.e. ``ldata.obs``).
    cells
        Optional iterable restricting the result to those cells. When
        ``None``, all rows of ``obs`` are used.

    Raises
    ------
    ValueError
        ``obs`` has no ``raw_barcode`` column; one of the requested
        cells is missing from ``obs``.
    """
    if "raw_barcode" not in obs.columns:
        raise ValueError(
            "build_bam_bc_to_cell_from_obs: obs has no 'raw_barcode' "
            "column. Populate it via a reader, or assign manually "
            "before invoking BAM analyses."
        )
    if cells is None:
        idx = list(obs.index)
    else:
        cell_list = list(cells)
        missing = [c for c in cell_list if c not in obs.index]
        if missing:
            raise ValueError(
                f"build_bam_bc_to_cell_from_obs: {len(missing)} cell(s) "
                f"not in obs.index (e.g. {missing[:3]!r})."
            )
        idx = cell_list
    return build_bam_bc_to_cell(idx, obs.loc[idx, "raw_barcode"].tolist())
