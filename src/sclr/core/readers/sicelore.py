"""``sclr.read_sicelore``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _gz,
    _wide_to_anndata,
    load_upstream_qc_sidecar,
)


def _read_table(path: Path, prefix: str, kind: str) -> AnnData:
    file = _find(path, *_gz(f"{prefix}_{kind}matrix.txt"))
    if file is None:
        label = {"gene": "gene", "iso": "isoform", "junc": "junction"}[kind]
        msg = f"sicelore {label} matrix {prefix}_{kind}matrix.txt[.gz] not found under {path}"
        raise FileNotFoundError(msg)
    return _wide_to_anndata(pd.read_csv(file, sep="\t", index_col=0))


def read_sicelore(
    path: str | Path,
    *,
    prefix: str | None = None,
    load_junctions: bool = True,
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read a sicelore v2 IsoformMatrix output directory.

    Expects ``<prefix>_genematrix.txt``, ``<prefix>_isomatrix.txt`` and
    (optionally) ``<prefix>_juncmatrix.txt`` — features × cells TSVs — and
    joins a ``BC_metrics.txt`` sidecar onto ``gene.obs`` when present.

    Parameters
    ----------
    path
        sicelore output directory.
    prefix
        Filename prefix; auto-detected when exactly one is present.
    load_junctions
        Also read the junction matrix into ``mod["junction"]``.
    gtf, build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene``, ``transcript`` and (optionally) ``junction``.
    """
    path = Path(path)
    if prefix is None:
        prefixes = sorted({
            p.name.split("_genematrix.txt")[0] for p in path.glob("*_genematrix.txt*")
        })
        if len(prefixes) != 1:
            msg = f"found {len(prefixes)} sicelore prefix(es) under {path}: {prefixes!r}; pass prefix="
            raise (FileNotFoundError if not prefixes else ValueError)(msg)
        prefix = prefixes[0]
    mods = {"gene": _read_table(path, prefix, "gene"), "transcript": _read_table(path, prefix, "iso")}
    if load_junctions:
        mods["junction"] = _read_table(path, prefix, "junc")
    ld = _build_long_data(
        mods, catalog=catalog, build_catalog=build_catalog, gtf=gtf,
        bam_path=bam_path, sample_name=sample_name, sample_col=sample_col,
    )
    sidecar = _find(path, *_gz("BC_metrics.txt"), f"{prefix}_BC_metrics.txt")
    if sidecar is not None:
        load_upstream_qc_sidecar(ld, sidecar, sep="\t")
    return ld
