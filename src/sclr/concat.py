"""Multi-sample :func:`sclr.concat`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import lrdata
from lrdata import LongData


def concat(
    ldatas: Sequence[LongData] | Mapping[str, LongData],
    *,
    keys: Sequence[str] | None = None,
    label: str = "sample_name",
    index_unique: str | None = "-",
    join: Literal["inner", "outer"] = "outer",
    **kwargs: Any,
) -> LongData:
    """Stack per-sample containers along cells.

    This is :func:`lrdata.concat` with ``join="outer"``, a ``sample_name``
    label and ``-``-suffixed barcodes.

    Parameters
    ----------
    ldatas
        Sequence or ``{key: LongData}`` mapping (the mapping's keys are the sample keys).
    keys
        Sample key per input; ``None`` reads each input's uniform ``obs[label]``.
    label
        ``obs`` column recording the sample key on the result.
    index_unique
        Separator between barcode and key in the result's ``obs_names``;
        ``None`` keeps raw barcodes (duplicates across samples then collide).
    join
        ``"outer"`` keeps the union of features, ``"inner"`` the intersection.
    **kwargs
        Forwarded to :func:`lrdata.concat`.

    Returns
    -------
    The merged LongData (catalogs and ``uns["bams"]`` merged by lrdata).
    """
    if isinstance(ldatas, Mapping):
        keys, items = list(ldatas), list(ldatas.values())
    else:
        items = list(ldatas)
    if keys is None:
        keys = []
        for i, item in enumerate(items):
            values = item.obs[label].dropna().unique() if label in item.obs.columns else []
            if len(values) != 1:
                msg = f"input #{i} has no uniform obs[{label!r}]; pass keys="
                raise ValueError(msg)
            keys.append(str(values[0]))
    else:
        keys = [str(k) for k in keys]
        if len(keys) != len(items):
            msg = f"len(keys)={len(keys)} does not match the number of inputs ({len(items)})."
            raise ValueError(msg)
        for i, (item, key) in enumerate(zip(items, keys, strict=False)):
            if label not in item.obs.columns:
                continue
            values = set(item.obs[label].dropna().astype(str))
            if values and values != {key}:
                msg = (
                    f"input #{i} has obs[{label!r}] = {sorted(values)[:3]}, which does not "
                    f"match keys[{i}]={key!r}; the sample label must agree with uns['bams']."
                )
                raise ValueError(msg)
    return lrdata.concat(
        items, join=join, label=label, keys=list(keys), index_unique=index_unique, **kwargs,
    )
