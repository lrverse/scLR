"""Back up ``.X`` to a layer before in-place transformations.

This is the scanpy-style entry into scLR's layer policy (see DESIGN §1.3):
``.X`` evolves through the pipeline (counts → normalized → log1p), and
raw counts are preserved by the user — typically via
``adata.layers["counts"] = adata.X.copy()`` before the first call to
:func:`sclr.pp.normalize_total`. This helper does exactly that, with
``LongData`` / ``AnnData`` dispatch and a guard against clobbering an
existing backup.
"""

from __future__ import annotations

from typing import Union

from anndata import AnnData
from mudata import MuData

from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData


def backup_counts(
    data: Union[AnnData, LongData],
    *,
    modality: str = "gene",
    to_layer: str = "counts",
    overwrite: bool = False,
    copy: bool = False,
) -> Union[AnnData, LongData, None]:
    """Copy ``.X`` into ``layers[to_layer]`` so it survives normalization.

    Parameters
    ----------
    data
        Either an :class:`anndata.AnnData` (acts on that object directly,
        ``modality`` is ignored) or a :class:`~sclr.LongData` (acts on
        ``data.mod[modality]``).
    modality
        Modality to back up when ``data`` is a :class:`LongData`. Ignored
        for plain :class:`AnnData` input. Defaults to ``"gene"``.
    to_layer
        Destination layer name. Defaults to ``"counts"`` — the scanpy
        convention so downstream tools that accept ``layer="counts"``
        find it where they expect.
    overwrite
        If ``False`` (default), raise :class:`ValidationError` when
        ``layers[to_layer]`` already exists, to prevent silently
        clobbering an existing backup with possibly-already-normalized
        ``.X``. If ``True``, overwrite.
    copy
        If ``True``, return a new object instead of mutating in place.

    Returns
    -------
    AnnData | LongData | None
        ``None`` when ``copy=False`` (default); a new object otherwise.

    Raises
    ------
    ValidationError
        Unsupported ``data`` type, or layer collision with
        ``overwrite=False``.
    """
    if copy:
        data = data.copy()

    if isinstance(data, LongData):
        if modality not in data.mod:
            raise ValidationError(
                f"backup_counts: modality {modality!r} not in ldata.mod "
                f"(have: {sorted(data.mod)!r})."
            )
        target = data.mod[modality]
    elif isinstance(data, AnnData):
        target = data
    elif isinstance(data, MuData):
        # Plain MuData isn't supported — we need the scLR modality contract
        # to know which key is "gene" / "transcript".
        raise ValidationError(
            "backup_counts: plain mudata.MuData is not supported; "
            "construct a LongData first."
        )
    else:
        raise ValidationError(
            f"backup_counts: data must be AnnData or LongData, got "
            f"{type(data).__name__}."
        )

    if to_layer in target.layers and not overwrite:
        raise ValidationError(
            f"backup_counts: layer {to_layer!r} already exists on "
            f"{'mod[' + repr(modality) + ']' if isinstance(data, LongData) else 'AnnData'}. "
            f"Pass overwrite=True to replace it (this will discard the "
            f"existing backup)."
        )

    target.layers[to_layer] = target.X.copy()
    return data if copy else None
