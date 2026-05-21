"""Compatibility migration for pre-1.0 LongData h5mu files.

Before scLR 1.0, three ``tl.*`` tools wrote their results into the
**transcript** modality's ``uns`` even though the result tables were
gene-indexed:

    tl.dtu     → ldata.tx.uns["dtu"]
    tl.die     → ldata.tx.uns["die"]
    tl.switch  → ldata.tx.uns["switch"]

The addon §2.4 contract requires those payloads to live on the
**feature-axis** modality — for these three tools, ``mod["gene"]``.
:func:`migrate_v0_to_v1` performs the in-place relocation and stamps
each payload with the canonical schema fields (``schema_version``,
``source_modality``, ``feature_axis``).

The migration is **idempotent**: a payload already at v1.0 is left
alone, so re-reading a file twice produces the same object.

The function is wired into :meth:`LongData.read_h5mu`: legacy files are
detected on read and migrated with a one-shot UserWarning so callers
can update their code paths. Writes always emit v1.0.
"""

from __future__ import annotations

import warnings

from sclr._constants import GENE, RESULT_SCHEMA_VERSION, TRANSCRIPT


__all__ = ["migrate_v0_to_v1"]


# Map old-location modality → (key → new modality, source_modality, feature_axis)
_RELOCATIONS = {
    TRANSCRIPT: {
        "dtu":    (GENE, "transcript", "gene"),
        "die":    (GENE, "transcript", "gene"),
        "switch": (GENE, "transcript", "gene"),
    },
}


def _is_v0_payload(payload) -> bool:
    """Pre-1.0 payloads were ``{"params": ..., "results": <DataFrame>}``;
    v1.0 has ``schema_version`` at the top level."""
    return (
        isinstance(payload, dict)
        and "schema_version" not in payload
        and "results" in payload
    )


def _is_v1_payload(payload) -> bool:
    return (
        isinstance(payload, dict)
        and "schema_version" in payload
    )


def _to_v1(
    payload: dict, *, source_modality: str, feature_axis: str
) -> dict:
    """Upgrade a v0 payload dict to the v1.0 shape in place.

    v0 stored ``{"params": ..., "results": <DataFrame>}``. v1 stores
    ``{"params", "schema_version", "source_modality", "feature_axis",
    "tables", "summary"}`` plus a top-level ``results`` for backward
    convenience.
    """
    results = payload.get("results")
    params = dict(payload.get("params", {}))
    tables = {"results": results} if results is not None else {}
    new = {
        "params": params,
        "schema_version": RESULT_SCHEMA_VERSION,
        "source_modality": source_modality,
        "feature_axis": feature_axis,
        "tables": tables,
        "summary": {},
    }
    if results is not None:
        new["results"] = results
    return new


def migrate_v0_to_v1(ldata) -> int:
    """Relocate and upgrade pre-1.0 ``tl.*`` payloads in place.

    Returns
    -------
    int
        Number of payload keys that were relocated and/or upgraded.
        ``0`` means the LongData was already at v1.0.
    """
    moved = 0
    for src_mod, key_map in _RELOCATIONS.items():
        if src_mod not in ldata.mod:
            continue
        src_uns = ldata.mod[src_mod].uns
        for key, (dst_mod, source_modality, feature_axis) in list(key_map.items()):
            if key not in src_uns:
                continue
            payload = src_uns[key]
            # v1 in old location ⇒ relocate, no shape change.
            if _is_v1_payload(payload):
                if dst_mod not in ldata.mod:
                    continue
                ldata.mod[dst_mod].uns[key] = payload
                del src_uns[key]
                moved += 1
                continue
            if _is_v0_payload(payload):
                if dst_mod not in ldata.mod:
                    continue
                if key in ldata.mod[dst_mod].uns:
                    # Collision: refuse to silently overwrite.
                    raise ValueError(
                        f"migrate_v0_to_v1: cannot move "
                        f"mod[{src_mod!r}].uns[{key!r}] to "
                        f"mod[{dst_mod!r}].uns[{key!r}] — destination "
                        f"already exists. Resolve manually."
                    )
                new = _to_v1(
                    payload,
                    source_modality=source_modality,
                    feature_axis=feature_axis,
                )
                ldata.mod[dst_mod].uns[key] = new
                del src_uns[key]
                moved += 1
            # else: unknown payload shape — leave alone.

    if moved:
        warnings.warn(
            f"Migrated {moved} pre-1.0 tl.* result payload(s) to the "
            "v1.0 storage contract (addon §2.4). Original keys were "
            "moved from the transcript modality to the gene modality "
            "(or apa modality, where applicable). Update reader code "
            "to access `ldata.gene.uns[...]` instead of "
            "`ldata.tx.uns[...]`.",
            UserWarning,
            stacklevel=3,
        )
    return moved
