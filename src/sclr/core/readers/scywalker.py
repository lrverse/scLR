"""``sclr.read_scywalker``."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import _build_long_data, _long_to_anndata, _read_mex_dir


def _read_zst_tsv(path: Path) -> pd.DataFrame:
    import zstandard

    with open(path, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as reader:
        return pd.read_csv(io.TextIOWrapper(reader, encoding="utf-8"), sep="\t")


def _load(path: Path, *, kind: str, state: str, sample: str, count_col: str) -> AnnData:
    """One count surface: the 10x MEX directory when present, else the long-form TSV."""
    stem = f"sc_{kind}_counts_{state}-*-{sample}"
    for mex in sorted(path.glob(f"{stem}.{count_col}.10x")) + sorted(path.glob(f"{stem}.10x")):
        if mex.is_dir():
            return _read_mex_dir(mex)
    tsv = sorted(path.glob(f"{stem}.tsv.zst"))
    if not tsv:
        msg = f"Scywalker {kind} counts for sample={sample!r} not found under {path} ({stem}.10x or .tsv.zst)"
        raise FileNotFoundError(msg)
    df = _read_zst_tsv(tsv[0])
    feature_col = next(
        (c for c in ("gene_id", "transcript_id", "transcript", "isoform", "transcript_name")
         if c in df.columns), None,
    )
    if feature_col is None or count_col not in df.columns:
        msg = f"{tsv[0].name}: need a feature id column and {count_col!r}; saw {list(df.columns)!r}"
        raise ValueError(msg)
    return _long_to_anndata(df, cell_col="cell", feature_col=feature_col, count_col=count_col)


def read_scywalker(  # noqa: PLR0913
    path: str | Path,
    *,
    sample: str | None = None,
    filtered: bool = True,
    gene_count_col: str = "count",
    iso_count_col: str = "counts_weighed",
    gtf: str | Path | None = None,
    build_catalog: bool = False,
    catalog: TranscriptCatalog | None = None,
    bam_path: str | Path | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> LongData:
    """Read a Scywalker output directory.

    Prefers the ``sc_{gene,isoform}_counts_<state>-...-<sample>[.<flavour>].10x/``
    MEX directories and falls back to the long-form ``.tsv.zst`` tables
    (one row per cell × feature; the count flavour is chosen by
    ``gene_count_col`` / ``iso_count_col``).

    Parameters
    ----------
    path
        Scywalker output directory.
    sample
        Sample tag (last filename token); auto-detected when unique.
    filtered
        Load the ``_filtered`` (default) or ``_raw`` variant.
    gene_count_col, iso_count_col
        Count column used from the long-form tables.
    gtf, build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities.
    """
    path = Path(path)
    state = "filtered" if filtered else "raw"
    if sample is None:
        pat = re.compile(rf"^sc_gene_counts_{state}-.*-(.+?)(\.tsv\.zst|\.10x)$")
        samples = sorted({m.group(1) for p in path.iterdir() if (m := pat.match(p.name))})
        if len(samples) != 1:
            msg = f"found {len(samples)} Scywalker sample(s) under {path}: {samples!r}; pass sample="
            raise (FileNotFoundError if not samples else ValueError)(msg)
        sample = samples[0]
    mods = {
        "gene": _load(path, kind="gene", state=state, sample=sample, count_col=gene_count_col),
        "transcript": _load(path, kind="isoform", state=state, sample=sample, count_col=iso_count_col),
    }
    return _build_long_data(
        mods, catalog=catalog, build_catalog=build_catalog, gtf=gtf,
        bam_path=bam_path, sample_name=sample_name, sample_col=sample_col,
    )
