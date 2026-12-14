"""Back up ``.X`` to a layer before it is normalized."""

from __future__ import annotations

from lrdata import LongData

from sclr._resolvers import require_layer


def backup_counts(
    ldata: LongData,
    *,
    modality: str = "gene",
    to_layer: str = "counts",
    overwrite: bool = False,
    copy: bool = False,
) -> LongData | None:
    """Copy ``mod[modality].X`` into ``layers[to_layer]``.

    Parameters
    ----------
    ldata
        Target container.
    modality
        Modality to back up.
    to_layer
        Destination layer.
    overwrite
        Replace an existing layer; by default a collision raises so a
        counts backup is never overwritten with a normalized ``.X``.
    copy
        Return a modified copy instead of mutating in place.

    Returns
    -------
    ``None`` (or the copy).
    """
    target = ldata.require(modality)
    if to_layer in target.layers and not overwrite:
        msg = f"layer {to_layer!r} already exists on mod[{modality!r}]; pass overwrite=True to replace it"
        raise ValueError(msg)
    require_layer(target, None, modality=modality)
    if copy:
        ldata = ldata.copy()
        target = ldata.mod[modality]
    x = target.X
    target.layers[to_layer] = x.to_memory() if hasattr(x, "to_memory") else x.copy()
    return ldata if copy else None
