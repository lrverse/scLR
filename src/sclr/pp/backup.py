"""Back up ``.X`` to a layer before in-place transformations.

Scanpy-style: ``.X`` evolves through the pipeline (counts → normalized
→ log1p), and raw counts are preserved by the user — typically via
``adata.layers["counts"] = adata.X.copy()`` before the first call to
:func:`sclr.pp.normalize_total`. This helper does exactly that on
``mod[modality]``, with a guard against clobbering an existing backup.
"""

from __future__ import annotations

from typing import Optional

from lrdata import LongData


def backup_counts(
    ldata: LongData,
    *,
    modality: str = "gene",
    to_layer: str = "counts",
    overwrite: bool = False,
    copy: bool = False,
) -> Optional[LongData]:
    """Copy ``mod[modality].X`` into ``layers[to_layer]`` so it survives normalization.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to back up. Defaults to ``"gene"``.
    to_layer
        Destination layer name. Defaults to ``"counts"`` — the scanpy
        convention so downstream tools that accept ``layer="counts"``
        find it where they expect.
    overwrite
        If ``False`` (default), raise :class:`ValueError` when
        ``layers[to_layer]`` already exists. This is what makes a second
        call after :func:`~sclr.pp.normalize_total` an error instead of
        irreversibly replacing the raw counts with the normalized ``.X``.
        ``True`` opts into that replacement.
    copy
        If ``True``, return a new object instead of mutating in place.

    Returns
    -------
    LongData | None
        ``None`` when ``copy=False`` (default); a new object otherwise.

    Notes
    -----
    Everything is validated against the input before ``copy=True`` clones
    it, so a rejected call neither mutates nor spends a deep copy.

    Raises
    ------
    ValueError
        Unknown ``modality``, empty ``.X``, or a layer collision with
        ``overwrite=False``.
    """
    if modality not in ldata.mod:
        raise ValueError(
            f"backup_counts: modality {modality!r} not in ldata.mod "
            f"(have: {sorted(ldata.mod)!r})."
        )
    target = ldata.mod[modality]
    if to_layer in target.layers and not overwrite:
        raise ValueError(
            f"backup_counts: layer {to_layer!r} already exists on "
            f"mod[{modality!r}]. Pass overwrite=True to replace it — but only "
            f"if you know .X still holds raw counts, because overwriting a "
            f"counts backup with a normalized .X cannot be undone."
        )
    if target.X is None:
        raise ValueError(f"backup_counts: mod[{modality!r}] has no .X to back up.")

    if copy:
        ldata = ldata.copy()
        target = ldata.mod[modality]
    target.layers[to_layer] = target.X.copy()
    return ldata if copy else None
