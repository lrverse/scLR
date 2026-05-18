"""Cell-barcode plumbing between LongData obs_names and BAM tag values.

LongData ``obs_names`` are typically 10x-style ``<16bp>-<lane>``
(``AAACAAGTATCTCCCA-1``). Different upstream pipelines store the cell
barcode under different SAM tags AND with different suffix conventions:

  - 10x Cell Ranger / Space Ranger : ``CB`` tag, suffix kept
  - sicelore v1 / v2               : ``BC`` tag, suffix stripped
  - wf-single-cell                 : ``CB`` tag, suffix variant per release

:func:`build_bam_bc_to_cell` produces a ``{bam_bc_raw -> obs_name}``
lookup so any iterator over BAM reads can map back to a canonical
LongData cell ID. The raw key is constructed by applying ``strip_regex``
to every obs_name; ambiguous collisions (two cells collapsing to the
same raw key) raise — we do NOT pick a winner silently.

This is the only place in ``sclr.bam`` that knows about barcode
suffixes; everything else asks this lookup.
"""

from __future__ import annotations

import re
from typing import Iterable

from sclr._exceptions import ValidationError


_DEFAULT_STRIP_REGEX = r"-\d+$"


def build_bam_bc_to_cell(
    obs_names: Iterable[str],
    *,
    strip_regex: str = _DEFAULT_STRIP_REGEX,
) -> dict[str, str]:
    """Build ``{bam_raw_barcode -> canonical_cell_name}``.

    Parameters
    ----------
    obs_names
        The canonical cell names — typically ``ldata.gene.obs_names``.
    strip_regex
        Regex applied (as ``re.sub(strip_regex, "", name)``) to each
        obs_name to obtain the BAM-side raw barcode key. Default strips
        a trailing ``-<digits>`` (10x convention). Pass an empty string
        or a regex that matches nothing if the BAM stores the suffix
        unchanged.

    Returns
    -------
    dict
        Maps every distinct raw barcode to its canonical obs_name.

    Raises
    ------
    ValidationError
        Two distinct obs_names collapse to the same raw key — we refuse
        to pick a winner silently. The caller must rename / dedupe one
        of the cells, or pass a different ``strip_regex``.
    """
    pat = re.compile(strip_regex) if strip_regex else None
    out: dict[str, str] = {}
    collisions: dict[str, list[str]] = {}
    for c in obs_names:
        raw = pat.sub("", c) if pat is not None else c
        if raw in out:
            if out[raw] != c:
                collisions.setdefault(raw, [out[raw]]).append(c)
            continue
        out[raw] = c

    if collisions:
        examples = ", ".join(
            f"{raw!r} → {names!r}" for raw, names in list(collisions.items())[:3]
        )
        raise ValidationError(
            f"build_bam_bc_to_cell: {len(collisions)} raw-barcode collisions "
            f"after applying strip_regex={strip_regex!r}. "
            f"First few: {examples}. "
            f"Either pass a different `strip_regex`, or harmonize obs_names "
            f"so suffixes are unique."
        )
    return out
