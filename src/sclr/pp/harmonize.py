"""Cell-barcode harmonization across modalities / platforms.

Closes DESIGN §6.7: short-read ``AAACCC-1`` vs long-read ``AAACCC`` (or
other systematic suffix mismatches) are surfaced via an explicit call to
this function, never auto-fixed inside :class:`LongData.__init__` (too
magical, too lossy).
"""

from __future__ import annotations

from typing import Iterable, Optional

import mudata
import pandas as pd

from sclr._constants import ALL_MODALITIES
from sclr._exceptions import CellAlignmentError, ValidationError
from sclr.core.longdata import LongData


def harmonize_barcodes(
    ldata: LongData,
    *,
    strip_suffix: Optional[str] = None,
    add_suffix: Optional[str] = None,
    modalities: Optional[Iterable[str]] = None,
) -> None:
    """Adjust ``obs_names`` across modalities by suffix-strip / suffix-add.

    Parameters
    ----------
    strip_suffix
        If a cell barcode ends with this string, remove it. Applied
        before ``add_suffix`` if both are given.
    add_suffix
        Append this to every barcode. Applied after ``strip_suffix``.
    modalities
        Iterable of modality names to touch. If ``None`` (default),
        applies to all modalities — typical when LongData was constructed
        from a multi-platform input where every modality carries the same
        suffix convention.

    Notes
    -----
    Mutates ``obs_names`` in place. After harmonization, all targeted
    modalities should agree on barcodes; we re-run the alignment check
    (the same one ``__init__`` uses) and raise :class:`CellAlignmentError`
    if any disagreement remains.

    Raises
    ------
    ValidationError
        Both ``strip_suffix`` and ``add_suffix`` are ``None`` (nothing to
        do — likely a caller mistake), or an unknown modality name was
        passed.
    CellAlignmentError
        Post-harmonization barcodes still don't agree across modalities.
    """
    if strip_suffix is None and add_suffix is None:
        raise ValidationError(
            "harmonize_barcodes: at least one of `strip_suffix` or "
            "`add_suffix` must be provided."
        )

    targets = list(ldata.mod) if modalities is None else list(modalities)
    unknown = [m for m in targets if m not in ALL_MODALITIES or m not in ldata.mod]
    if unknown:
        raise ValidationError(
            f"harmonize_barcodes: unknown / absent modalities {unknown}; "
            f"available: {sorted(ldata.mod)}."
        )

    with mudata.set_options(pull_on_update=False):
        for name in targets:
            ad = ldata.mod[name]
            names = list(ad.obs_names)
            if strip_suffix:
                names = [
                    n[: -len(strip_suffix)] if n.endswith(strip_suffix) else n
                    for n in names
                ]
            if add_suffix:
                names = [n + add_suffix for n in names]
            ad.obs_names = pd.Index(names)
        ldata.update()

    # Re-validate alignment — set equality across all modalities; if user
    # only harmonized a subset, that's their problem to surface.
    gene_set = set(ldata.gene.obs_names)
    for name, ad in ldata.mod.items():
        if set(ad.obs_names) != gene_set:
            raise CellAlignmentError(
                f"harmonize_barcodes: modality {name!r} obs_names still "
                f"disagree with {'gene'!r} after harmonization. "
                f"Check that your strip/add suffixes are correct, and that "
                f"you included every modality that needs fixing in "
                f"`modalities=`."
            )
