"""``sclr.read_scywalker``."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr.core._reader_utils import (
    _build_long_data,
    _find,
    _gz,
    _load_qc_sidecar,
    _long_to_anndata,
    _read_mex_dir,
    _read_str_tsv,
    _validate_catalog_args,
)


def _import_zstandard():
    try:
        import zstandard
    except ImportError as err:
        msg = (
            "Reading Scywalker .tsv.zst files requires 'zstandard'; "
            "install with `pip install sclr-python[scywalker]`"
        )
        raise ImportError(msg) from err
    return zstandard


def _read_zst_header(path: Path) -> list[str]:
    """Read the first non-comment header line from a zstd-compressed TSV."""
    zstandard = _import_zstandard()
    with open(path, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as reader:
        text = io.TextIOWrapper(reader, encoding="utf-8")
        for line in text:
            if line.startswith("#") or not line.strip():
                continue
            return line.rstrip("\r\n").split("\t")
    msg = f"{path}: empty or comment-only TSV"
    raise ValueError(msg)


def _read_zst_tsv(path: Path, *, usecols: list[str] | None = None, index_col: int | None = None) -> pd.DataFrame:
    """Read a zstd-compressed GenomeComb/Scywalker TSV (skipping ``#`` header comments)."""
    zstandard = _import_zstandard()
    with open(path, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as reader:
        return pd.read_csv(
            io.TextIOWrapper(reader, encoding="utf-8"),
            sep="\t",
            comment="#",
            usecols=usecols,
            index_col=index_col,
            keep_default_na=False,
        )


def _resolve_tag(path: Path, *, state: str, sample: str | None) -> str:
    """Resolve the shared ``<caller>-<aligner>-<sample>`` suffix from gene count entries."""
    pat = re.compile(rf"^sc_gene_counts_{state}-(.+?)(?:\.tsv\.zst|(?:\.[^.]+)?\.10x)$")
    tags = sorted({m.group(1) for p in path.iterdir() if (m := pat.match(p.name))})
    if sample is not None:
        tags = [t for t in tags if t == sample or t.endswith(f"-{sample}")]
    if not tags:
        msg = (
            f"no Scywalker {state} gene count files found under {path}"
            + (f" for sample={sample!r}" if sample is not None else "")
        )
        raise FileNotFoundError(msg)
    if len(tags) > 1:
        msg = (
            f"found {len(tags)} Scywalker {state} dataset(s) under {path}: {tags!r}; "
            "pass sample= (or full caller-aligner-sample tag)"
        )
        raise ValueError(msg)
    return tags[0]


def _load_mex(mex_dir: Path, *, kind: str) -> AnnData:
    """Load a Scywalker ``.10x`` MEX directory using verified upstream feature columns."""
    feat_path = _find(mex_dir, *_gz("features.tsv"))
    if feat_path is None:
        msg = f"Scywalker MEX directory {mex_dir} is missing features.tsv[.gz]"
        raise FileNotFoundError(msg)
    feats = _read_str_tsv(feat_path)
    if kind == "isoform":
        if feats.shape[1] < 2:
            msg = (
                f"{feat_path}: Scywalker isoform .10x features.tsv must have >=2 columns "
                f"(gene, transcript), got {feats.shape[1]}"
            )
            raise ValueError(msg)
        ad = _read_mex_dir(mex_dir, feature_col=1, orientation="features_by_cells")
        ad.var["gene_name"] = feats[0].to_numpy()
        return ad

    ad = _read_mex_dir(mex_dir, feature_col=0, orientation="features_by_cells")
    if feats.shape[1] >= 2:
        ad.var["gene_name"] = feats[1].to_numpy()
    return ad


def _load_modality(path: Path, *, kind: str, state: str, tag: str, count_col: str) -> AnnData:
    """Load one Scywalker modality; only use ``.10x`` when it holds the requested count flavour."""
    stem = f"sc_{kind}_counts_{state}-{tag}"
    mex_candidates: list[Path] = []
    if kind == "gene" and count_col == "count":
        mex_candidates = [path / f"{stem}.count.10x", path / f"{stem}.10x"]
    elif kind == "isoform" and count_col == "counts_weighed":
        mex_candidates = [
            path / f"{stem}.weighed_count.10x",
            path / f"{stem}.counts_weighed.10x",
            path / f"{stem}.10x",
        ]
    for mex in mex_candidates:
        if mex.is_dir():
            return _load_mex(mex, kind=kind)

    tsv = path / f"{stem}.tsv.zst"
    if not tsv.is_file():
        msg = (
            f"Scywalker {kind} counts ({stem}.tsv.zst"
            + (" or matching .10x dir" if mex_candidates else f" for count_col={count_col!r}")
            + f") not found under {path}"
        )
        raise FileNotFoundError(msg)

    cols = _read_zst_header(tsv)
    feat_candidates = (
        ("geneid", "gene_id", "gene")
        if kind == "gene"
        else ("transcript", "transcript_id", "isoform", "transcript_name")
    )
    feature_col = next((c for c in feat_candidates if c in cols), None)
    if feature_col is None or "cell" not in cols or count_col not in cols:
        msg = (
            f"{tsv.name}: need a feature id column from {feat_candidates!r}, 'cell', and "
            f"{count_col!r}; saw {cols!r}"
        )
        raise ValueError(msg)

    extra_cols = [c for c in ("geneid", "gene_id", "gene") if c in cols and c != feature_col]
    df = _read_zst_tsv(tsv, usecols=["cell", feature_col, count_col, *extra_cols])
    ad = _long_to_anndata(
        df, cell_col="cell", feature_col=feature_col, count_col=count_col, source=str(tsv),
    )

    if kind == "gene" and "gene" in extra_cols:
        name_map = df.drop_duplicates(feature_col).set_index(feature_col)["gene"]
        ad.var["gene_name"] = name_map.reindex(ad.var_names).fillna("").astype(str).to_numpy()
    elif kind == "isoform":
        gid_col = next((c for c in ("geneid", "gene_id") if c in extra_cols), None)
        if gid_col is not None:
            gid_map = df.drop_duplicates(feature_col).set_index(feature_col)[gid_col]
            gids = gid_map.reindex(ad.var_names).fillna("").astype(str).to_numpy()
            if (gids != "").all():
                ad.var["gene_id"] = gids
        if "gene" in extra_cols:
            gname_map = df.drop_duplicates(feature_col).set_index(feature_col)["gene"]
            ad.var["gene_name"] = gname_map.reindex(ad.var_names).fillna("").astype(str).to_numpy()
    return ad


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
    """Read a Scywalker output directory into a :class:`~lrdata.LongData`.

    Uses Scywalker's ``.10x`` MEX directories when they match the requested
    count flavour (``sc_gene_counts_<state>-...10x`` for ``gene_count_col="count"``;
    ``sc_isoform_counts_<state>-....weighed_count.10x`` with column 1 = transcript
    for ``iso_count_col="counts_weighed"``), and reads the long-form ``.tsv.zst``
    tables (recognising upstream ``geneid`` / ``transcript`` / ``cell`` columns)
    otherwise. When ``sc_cellinfo_<state>-*.tsv.zst`` is present, it is joined
    onto ``mod["gene"].obs`` with an ``upstream_`` prefix.

    Parameters
    ----------
    path
        Scywalker output directory.
    sample
        Sample tag (or full ``<caller>-<aligner>-<sample>`` suffix); auto-detected when unique.
    filtered
        Load the ``_filtered`` (default) or ``_raw`` variant.
    gene_count_col, iso_count_col
        Count column used for gene / isoform tables (e.g. ``"count"``, ``"nicount"``,
        ``"counts_weighed"``, ``"counts_unique"``).
    gtf, build_catalog, catalog, bam_path, sample_name, sample_col
        See :func:`sclr.read_flames`.

    Returns
    -------
    LongData with ``gene`` and ``transcript`` modalities.
    """
    _validate_catalog_args(catalog=catalog, build_catalog=build_catalog, gtf=gtf)
    path = Path(path)
    state = "filtered" if filtered else "raw"
    tag = _resolve_tag(path, state=state, sample=sample)
    mods = {
        "gene": _load_modality(path, kind="gene", state=state, tag=tag, count_col=gene_count_col),
        "transcript": _load_modality(path, kind="isoform", state=state, tag=tag, count_col=iso_count_col),
    }
    ld = _build_long_data(
        mods,
        catalog=catalog,
        build_catalog=build_catalog,
        gtf=gtf,
        bam_path=bam_path,
        sample_name=sample_name,
        sample_col=sample_col,
    )
    cellinfo = path / f"sc_cellinfo_{state}-{tag}.tsv.zst"
    if cellinfo.is_file():
        df_qc = _read_zst_tsv(cellinfo, index_col=0)
        _load_qc_sidecar(ld, cellinfo, df=df_qc)
    return ld
