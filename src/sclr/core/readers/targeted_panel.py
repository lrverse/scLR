"""``sclr.read_targeted_panel``."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.core.readers.isoquant import read_isoquant

_VERSION_RE = re.compile(r"\.\d+$")


def _strip_version(name: str) -> str:
    return _VERSION_RE.sub("", name)


def _read_panel_bed(panel_bed: Path) -> set[str]:
    """Read target names from column 4 of a BED file (skipping comments and track/browser headers)."""
    if not panel_bed.exists():
        msg = f"panel BED not found: {panel_bed}"
        raise FileNotFoundError(msg)
    names: set[str] = set()
    with open(panel_bed, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            head = stripped.split(None, 1)[0]
            if head in ("track", "browser"):
                continue
            fields = stripped.split()
            if len(fields) < 4 or not fields[3]:
                msg = (
                    f"{panel_bed}:{lineno}: expected >=4 BED columns "
                    f"(chrom, start, end, name), got {len(fields)}"
                )
                raise ValueError(msg)
            names.add(fields[3])
    if not names:
        msg = f"panel BED contains no target entries: {panel_bed}"
        raise ValueError(msg)
    return names


def read_targeted_panel(
    path: str | Path,
    panel_bed: str | Path,
    *,
    lr_reader: Callable[..., LongData] = read_isoquant,
    **lr_kwargs: Any,
) -> LongData:
    """Read a targeted-panel long-read run and annotate on-panel targets from a BED file.

    Runs ``lr_reader(path, **lr_kwargs)`` (defaulting to :func:`sclr.read_isoquant`)
    and matches column 4 (``name``) of ``panel_bed`` against ``gene.var_names``
    (both exact and version-stripped Ensembl IDs) and ``gene.var["gene_name"]``.
    When transcripts carry ``var["gene_id"]`` (or a catalog is attached), sets
    ``transcript.var["on_panel"]`` accordingly.

    Parameters
    ----------
    path
        Upstream pipeline output directory passed to ``lr_reader``.
    panel_bed
        4+ column BED (``chrom``, ``start``, ``end``, ``name``, …) of panel regions;
        ``#`` comments and UCSC ``track`` / ``browser`` header lines are skipped.
    lr_reader
        Long-read reader returning a :class:`~lrdata.LongData` (default :func:`sclr.read_isoquant`).
    **lr_kwargs
        Forwarded to ``lr_reader`` (e.g. ``prefix=``, ``gtf=``, ``build_catalog=``, ``catalog=``).

    Returns
    -------
    LongData with ``gene.var["on_panel"]``, ``transcript.var["on_panel"]`` (when
    transcript-to-gene mapping is available), ``gene.obs["on_target_frac"]`` /
    ``["n_panel_genes"]``, and ``uns["panel"]`` (``genes``, ``bed_path``).
    """
    panel_bed = Path(panel_bed)
    names = _read_panel_bed(panel_bed)
    base_names = {_strip_version(n) for n in names}

    ld = lr_reader(path, **lr_kwargs)
    if not isinstance(ld, LongData):
        msg = f"lr_reader must return a LongData, got {type(ld).__name__}"
        raise ValueError(msg)

    gene = gene_modality(ld)
    var_ids = gene.var_names.astype(str)
    var_base = var_ids.map(_strip_version)
    on = np.asarray(var_ids.isin(names), dtype=bool) | np.asarray(var_base.isin(base_names), dtype=bool)
    if "gene_name" in gene.var.columns:
        on |= gene.var["gene_name"].astype(str).isin(names).to_numpy()
    elif ld.catalog is not None and "name" in ld.catalog.genes.columns:
        cat_names = ld.catalog.genes["name"].reindex(gene.var_names).fillna("").astype(str)
        on |= cat_names.isin(names).to_numpy()

    if not on.any():
        warnings.warn(
            f"0 of {gene.n_vars} genes matched panel BED {panel_bed.name} "
            f"(e.g. panel {sorted(names)[:3]!r} vs genes {list(var_ids[:3])!r})",
            UserWarning,
            stacklevel=2,
        )

    gene.var["on_panel"] = on
    panel_gene_ids = set(var_ids[on])
    if "transcript" in ld.mod:
        tx = ld.mod["transcript"]
        if "gene_id" in tx.var.columns:
            tx.var["on_panel"] = tx.var["gene_id"].astype(str).isin(panel_gene_ids).to_numpy()
        elif ld.catalog is not None:
            tx_gids = ld.catalog.transcripts["gene_id"].reindex(tx.var_names).fillna("").astype(str)
            tx.var["on_panel"] = tx_gids.isin(panel_gene_ids).to_numpy()
        else:
            warnings.warn(
                "mod['transcript'] lacks var['gene_id'] and no catalog is attached; "
                "skipping transcript.var['on_panel']",
                UserWarning,
                stacklevel=2,
            )

    total = np.asarray(gene.X.sum(axis=1)).ravel()
    on_panel = gene.X[:, on]
    with np.errstate(invalid="ignore", divide="ignore"):
        gene.obs["on_target_frac"] = np.where(
            total > 0, np.asarray(on_panel.sum(axis=1)).ravel() / total, np.nan,
        )
    gene.obs["n_panel_genes"] = np.asarray((on_panel != 0).sum(axis=1)).ravel()
    ld.uns["panel"] = {"genes": sorted(names), "bed_path": str(panel_bed)}
    return ld
