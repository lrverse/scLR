"""Back up ``.X`` to a layer before in-place transformations.

Scanpy-style: ``.X`` evolves through the pipeline (counts → normalized
→ log1p), and raw counts are preserved by the user — typically via
``adata.layers["counts"] = adata.X.copy()`` before the first call to
:func:`sclr.pp.normalize_total`. This helper does exactly that, with
``LongData`` / ``AnnData`` dispatch and a guard against clobbering an
existing backup.
"""

from __future__ import annotations

from typing import Union

from anndata import AnnData
from mudata import MuData

from lrdata import LongData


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
        If ``False`` (default), raise :class:`ValueError` when
        ``layers[to_layer]`` already exists. This is what makes a second
        call after :func:`~sclr.pp.normalize_total` an error instead of
        irreversibly replacing the raw counts with the normalized ``.X``.
        ``True`` opts into that replacement.
    copy
        If ``True``, return a new object instead of mutating in place.

    Returns
    -------
    AnnData | LongData | None
        ``None`` when ``copy=False`` (default); a new object otherwise.

    Notes
    -----
    Everything is validated against the input before ``copy=True`` clones
    it, so a rejected call neither mutates nor spends a deep copy.

    Raises
    ------
    ValueError
        Unsupported ``data`` type, unknown ``modality``, empty ``.X``, or
        a layer collision with ``overwrite=False``.
    """
    if isinstance(data, LongData):
        if modality not in data.mod:
            raise ValueError(
                f"backup_counts: modality {modality!r} not in ldata.mod "
                f"(have: {sorted(data.mod)!r})."
            )
        where = f"mod[{modality!r}]"
    elif isinstance(data, AnnData):
        where = "the AnnData"
    elif isinstance(data, MuData):
        # Plain MuData lacks the scLR modality contract that tells us
        # which key is "gene" / "transcript".
        raise ValueError(
            "backup_counts: plain mudata.MuData is not supported; "
            "construct a LongData first."
        )
    else:
        raise ValueError(
            f"backup_counts: data must be AnnData or LongData, got "
            f"{type(data).__name__}."
        )

    def _target(obj):
        return obj.mod[modality] if isinstance(obj, LongData) else obj

    target = _target(data)
    if to_layer in target.layers and not overwrite:
        raise ValueError(
            f"backup_counts: layer {to_layer!r} already exists on {where}. "
            f"Pass overwrite=True to replace it — but only if you know .X "
            f"still holds raw counts, because overwriting a counts backup "
            f"with a normalized .X cannot be undone."
        )
    if target.X is None:
        raise ValueError(
            f"backup_counts: {where} has no .X to back up."
        )

    if copy:
        data = data.copy()
        target = _target(data)
    target.layers[to_layer] = target.X.copy()
    return data if copy else None
