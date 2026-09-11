"""Multi-sample :func:`sclr.concat` — owns sample-name tracking.

Thin wrapper over :func:`lrdata.concat` that defaults to
``join="outer"`` (scanpy convention for cell-axis stacking),
``label="sample_name"`` (so the result has the canonical sample-tag
column), and ``index_unique="-"`` (so per-sample raw barcodes don't
collide). BAM provenance merging is handled by :func:`lrdata.concat`.
"""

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
    """Concatenate per-sample :class:`~lrdata.LongData` objects.

    Parameters
    ----------
    ldatas
        Sequence or mapping of LongData inputs. When a mapping is
        passed, its keys are used as ``keys`` (and override anything
        passed via the ``keys`` kwarg).
    keys
        Per-input sample identifiers. When ``None``, each input must
        already carry a uniform ``obs[label]`` column whose values are
        used as keys. When provided explicitly, ``len(keys)`` must
        equal ``len(ldatas)``. If an input already has ``obs[label]``,
        the column must be uniform and equal to the corresponding key.
    label
        Column on the result's ``obs`` that records the sample tag.
        Default ``"sample_name"``.
    index_unique
        Delimiter that ``mudata.concat`` uses to build unique cell
        names as ``"{raw_barcode}{index_unique}{key}"``. Default
        ``"-"``; pass ``None`` to keep raw barcodes unchanged. Colliding
        barcodes then do **not** raise — ``mudata`` only warns and the
        result carries duplicated ``obs_names``, which silently breaks
        every name-keyed lookup downstream (and every ``sclr.bam.*``
        call, which resolves cells through ``obs['raw_barcode']``).
        Keep the default unless the inputs' barcodes are already
        globally unique.
    join
        ``"outer"`` (default, scanpy convention) keeps the union of
        modality-vars across inputs; ``"inner"`` keeps the
        intersection.
    **kwargs
        Forwarded to :func:`lrdata.concat`.

    Raises
    ------
    ValueError
        ``keys`` length disagrees with inputs; an input has a
        non-uniform ``obs[label]``; an input's ``obs[label]`` conflicts
        with the supplied key.
    """
    if isinstance(ldatas, Mapping):
        keys_eff = list(ldatas.keys())
        items = list(ldatas.values())
    else:
        items = list(ldatas)
        keys_eff = list(keys) if keys is not None else None

    if not items:
        raise ValueError("sclr.concat: cannot concatenate an empty collection.")

    if keys_eff is None:
        keys_eff = []
        for i, item in enumerate(items):
            if label not in item.obs.columns:
                raise ValueError(
                    f"sclr.concat: input #{i} has no obs[{label!r}] and no "
                    f"explicit `keys` provided. Pass keys=[...] or set "
                    f"obs[{label!r}] on every input."
                )
            vals = item.obs[label].dropna().unique()
            if len(vals) != 1:
                raise ValueError(
                    f"sclr.concat: input #{i} obs[{label!r}] is not uniform "
                    f"(found {len(vals)} distinct value(s): {list(vals)[:3]!r}). "
                    f"sclr.concat expects one sample per input."
                )
            keys_eff.append(str(vals[0]))
    else:
        if len(keys_eff) != len(items):
            raise ValueError(
                f"sclr.concat: len(keys)={len(keys_eff)} does not match "
                f"number of inputs ({len(items)})."
            )
        # If an input already has obs[label], it must agree with its key.
        # Missing columns are left untouched; lrdata.concat receives
        # explicit keys and creates the result label column.
        for i, (item, key) in enumerate(zip(items, keys_eff)):
            if label not in item.obs.columns:
                continue
            vals = item.obs[label].dropna().unique()
            if len(vals) == 0:
                continue
            if len(vals) > 1 or str(vals[0]) != str(key):
                raise ValueError(
                    f"sclr.concat: input #{i} already has obs[{label!r}] "
                    f"with value(s) {list(vals)[:3]!r}, which conflicts "
                    f"with the corresponding key {key!r}."
                )

    return lrdata.concat(
        items,
        join=join,
        label=label,
        keys=keys_eff,
        index_unique=index_unique,
        **kwargs,
    )
