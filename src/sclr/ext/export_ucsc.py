"""Per-group UCSC tracks: binned coverage (bedGraph / bigWig) and catalog transcripts (BED12 / bigBed)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.bam import aligned_blocks, iter_reads, open_bam, require_pysam, resolve_bam_context

_FORMATS = ("bedgraph", "bigwig", "bed", "bigbed")


def export_ucsc(  # noqa: PLR0913
    ldata: LongData,
    out_dir: str | Path,
    *,
    groupby: str | None = None,
    sample_col: str = "sample_name",
    formats: Sequence[str] = ("bedgraph", "bed"),
    normalize: Literal["cpm", "raw"] = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    chromsizes: dict[str, int] | None = None,
    bin_size: int = 50,
) -> dict[str, list[Path]]:
    """Write one coverage track per group (and the catalog's transcripts) under ``out_dir``.

    Parameters
    ----------
    ldata
        Container with BAM provenance (and a catalog for the transcript formats).
    out_dir
        Output directory, created if missing.
    groupby
        ``ldata.obs`` or ``ldata.mod["gene"].obs`` column; one coverage
        track per value, else a single ``"all"`` track.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    formats
        Any of ``"bedgraph"`` / ``"bigwig"`` (coverage) and ``"bed"`` /
        ``"bigbed"`` (transcripts); the binary ones need ``pyBigWig``
        and ``chromsizes``.
    normalize
        ``"cpm"`` scales each group's bins to counts per million, ``"raw"`` keeps counts.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor.
    chromsizes
        ``{chrom: length}`` for the binary formats.
    bin_size
        Coverage bin width in bp.

    Returns
    -------
    dict[str, list[Path]]
        ``{group_label: [written paths]}``.
    """
    formats = tuple(formats)
    bad = [f for f in formats if f not in _FORMATS]
    if bad:
        msg = f"unknown formats {bad!r}; allowed: {_FORMATS}"
        raise ValueError(msg)
    if normalize not in ("cpm", "raw"):
        msg = f"normalize={normalize!r}; expected 'cpm' or 'raw'"
        raise ValueError(msg)
    need_cov = "bedgraph" in formats or "bigwig" in formats
    need_bed = "bed" in formats or "bigbed" in formats
    if need_cov:
        require_pysam()
    if "bigwig" in formats or "bigbed" in formats:
        try:
            import pyBigWig  # noqa: F401
        except ImportError as e:
            msg = "formats 'bigwig' / 'bigbed' need pyBigWig (pip install pyBigWig)"
            raise ImportError(msg) from e
        if chromsizes is None:
            msg = "chromsizes= is required for bigwig / bigbed"
            raise ValueError(msg)
    labels = _cell_labels(ldata, groupby)
    bed = _bed12_rows(ldata.catalog) if need_bed else None
    coverage = (
        _coverage_by_label(
            ldata, labels, sample_col=sample_col, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq, bin_size=bin_size,
        )
        if need_cov
        else {str(label): {} for label in pd.unique(labels.dropna())}
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, list[Path]] = {}
    for label, by_chrom in coverage.items():
        if normalize == "cpm":
            total = sum(float(arr.sum()) for arr in by_chrom.values())
            if total > 0:
                by_chrom = {chrom: arr / total * 1e6 for chrom, arr in by_chrom.items()}  # noqa: PLW2901
        paths: list[Path] = []
        if "bedgraph" in formats:
            paths.append(_write_bedgraph(out_dir / f"{label}.coverage.bedgraph", by_chrom, bin_size=bin_size))
        if "bigwig" in formats:
            paths.append(_write_bigwig(out_dir / f"{label}.coverage.bw", by_chrom, bin_size=bin_size, chromsizes=chromsizes))
        if "bed" in formats:
            paths.append(_write_bed12(out_dir / f"{label}.transcripts.bed", bed))
        if "bigbed" in formats:
            paths.append(_write_bigbed(out_dir / f"{label}.transcripts.bb", bed, chromsizes=chromsizes))
        outputs[label] = paths
    return outputs


def _cell_labels(ldata: LongData, groupby: str | None) -> pd.Series:
    """Group label per cell of ``mod["gene"]`` (``"all"`` without ``groupby``)."""
    cells = gene_modality(ldata).obs_names
    if groupby is None:
        return pd.Series("all", index=cells)
    for obs in (ldata.obs, gene_modality(ldata).obs):
        if groupby in obs.columns:
            return obs.loc[cells, groupby].astype(str)
    msg = f"groupby={groupby!r} is neither in ldata.obs nor in ldata.mod['gene'].obs"
    raise ValueError(msg)


def _coverage_by_label(
    ldata: LongData, labels: pd.Series, *, sample_col: str, cb_tag: str, ub_tag: str, min_mapq: int, bin_size: int,
) -> dict[str, dict[str, np.ndarray]]:
    """``{label: {chrom: binned coverage}}`` from one UMI-deduplicated pass over each BAM."""
    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    label_of = labels.to_dict()
    out: dict[str, dict[str, np.ndarray]] = {lab: {} for lab in labels.unique()}
    for path in ctx.paths:
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            for by_chrom in out.values():
                for chrom, length in zip(bh.references, bh.af.lengths, strict=False):
                    n_bins = (length + bin_size) // bin_size
                    if len(by_chrom.get(chrom, ())) < n_bins:
                        arr = np.zeros(n_bins, dtype=np.float64)
                        arr[: len(by_chrom.get(chrom, ()))] = by_chrom.get(chrom, ())
                        by_chrom[chrom] = arr
            seen: set[tuple[str, str]] = set()
            for read, cell, umi in iter_reads(bh, bam_bc_to_cell=ctx.bc_map_for(path), min_mapq=min_mapq):
                if umi:
                    if (cell, umi) in seen:
                        continue
                    seen.add((cell, umi))
                arr = out[label_of[cell]][read.reference_name]
                last_bin = -1  # a molecule counts once per bin, even with two blocks in it
                for b_start, b_end in aligned_blocks(read):
                    lo, hi = max(b_start // bin_size, last_bin + 1), (b_end - 1) // bin_size
                    if hi >= lo:
                        arr[lo : hi + 1] += 1.0
                        last_bin = hi
    return out


def _write_bedgraph(path: Path, coverage: dict[str, np.ndarray], *, bin_size: int) -> Path:
    with open(path, "w") as fh:
        for chrom, arr in coverage.items():
            for i in np.flatnonzero(arr > 0):
                fh.write(f"{chrom}\t{int(i * bin_size)}\t{int((i + 1) * bin_size)}\t{float(arr[i]):.4f}\n")
    return path


def _write_bigwig(path: Path, coverage: dict[str, np.ndarray], *, bin_size: int, chromsizes: dict[str, int]) -> Path:
    import pyBigWig

    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([(k, int(v)) for k, v in chromsizes.items()])
        for chrom, arr in coverage.items():
            nz = np.flatnonzero(arr > 0)
            if chrom not in chromsizes or nz.size == 0:
                continue
            bw.addEntries(
                [chrom] * len(nz), (nz * bin_size).astype(int).tolist(),
                ends=((nz + 1) * bin_size).astype(int).tolist(), values=arr[nz].astype(float).tolist(),
            )
    return path


def _bed12_rows(catalog) -> pd.DataFrame:
    """One BED12 row per catalog transcript: ``chrom``, ``start``, ``end`` (0-based half-open) and the other nine fields."""
    if catalog is None:
        msg = "the transcript formats need a catalog; build one with TranscriptCatalog.from_gtf or skip 'bed' / 'bigbed'"
        raise ValueError(msg)
    ex = catalog.exons.assign(tx_id=catalog.exons["tx_id"].astype(str), start=catalog.exons["start"].astype(int),
                              end=catalog.exons["end"].astype(int)).sort_values(["tx_id", "start"], kind="stable")
    g = ex.groupby("tx_id", sort=False)
    tx_start, tx_end = g["start"].min() - 1, g["end"].max()
    ex = ex.assign(size=(ex["end"] - ex["start"] + 1).astype(str),
                   rel=(ex["start"] - 1 - tx_start.reindex(ex["tx_id"]).to_numpy()).astype(str))
    g = ex.groupby("tx_id", sort=False)
    order = [t for t in catalog.transcripts.index.astype(str) if t in tx_start.index]
    tx = catalog.transcripts.reindex(order)
    thick_start, thick_end = tx_start.reindex(order), tx_end.reindex(order)
    if catalog.cds is not None and len(catalog.cds):
        c = catalog.cds.assign(tx_id=catalog.cds["tx_id"].astype(str)).groupby("tx_id")
        thick_start = (c["start"].min().astype(int) - 1).reindex(order).fillna(thick_start).astype(int)
        thick_end = c["end"].max().astype(int).reindex(order).fillna(thick_end).astype(int)
    rest = [
        f"{t}\t0\t{strand}\t{ts}\t{te}\t0\t{n}\t{sizes}\t{rels}"
        for t, strand, ts, te, n, sizes, rels in zip(
            order, tx.get("strand", pd.Series("+", index=tx.index)).astype(str), thick_start, thick_end,
            g.size().reindex(order), (g["size"].agg(",".join) + ",").reindex(order),
            (g["rel"].agg(",".join) + ",").reindex(order), strict=False,
        )
    ]
    return pd.DataFrame({
        "chrom": tx.get("chrom", pd.Series("", index=tx.index)).astype(str).to_numpy(),
        "start": tx_start.reindex(order).to_numpy(), "end": tx_end.reindex(order).to_numpy(), "rest": rest,
    })


def _write_bed12(path: Path, bed: pd.DataFrame) -> Path:
    with open(path, "w") as fh:
        for chrom, start, end, rest in bed.itertuples(index=False):
            fh.write(f"{chrom}\t{start}\t{end}\t{rest}\n")
    return path


def _write_bigbed(path: Path, bed: pd.DataFrame, *, chromsizes: dict[str, int]) -> Path:
    import pyBigWig

    with pyBigWig.open(str(path), "w") as bb:
        bb.addHeader([(k, int(v)) for k, v in chromsizes.items()])
        for chrom, grp in bed[bed["chrom"].isin(chromsizes)].groupby("chrom", sort=False):
            rows = grp.sort_values(["start", "end", "rest"])
            bb.addEntries([chrom] * len(rows), rows["start"].astype(int).tolist(),
                          ends=rows["end"].astype(int).tolist(), values=rows["rest"].tolist())
    return path
