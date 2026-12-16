"""Per-group UCSC Genome Browser tracks: binned coverage (bedGraph / bigWig) and catalog BED12."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import gene_modality, resolve_obs_groups
from sclr.bam import aligned_blocks, iter_reads, open_bam, require_pysam, resolve_bam_context

__all__ = ["export_ucsc"]

_FORMATS = ("bedgraph", "bigwig", "bed")
_UINT32_MAX = 0xFFFFFFFF
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _validate_chromsizes(chromsizes: Mapping[str, int]) -> dict[str, int]:
    if not chromsizes:
        msg = "chromsizes must be a non-empty {chrom: length} mapping"
        raise ValueError(msg)
    out: dict[str, int] = {}
    for chrom, raw_len in chromsizes.items():
        if isinstance(raw_len, bool) or not isinstance(raw_len, (int, np.integer)):
            msg = f"chromsizes[{chrom!r}]={raw_len!r}; expected a positive integer"
            raise ValueError(msg)
        length = int(raw_len)
        if not (0 < length <= _UINT32_MAX):
            msg = f"chromsizes[{chrom!r}]={length}; must satisfy 0 < length <= {_UINT32_MAX}"
            raise ValueError(msg)
        out[str(chrom)] = length
    return out


def _sanitize_group_stems(labels: list[str]) -> dict[str, str]:
    """Map group labels to filesystem-safe stems, failing fast on collisions."""
    stems: dict[str, str] = {}
    reverse: dict[str, str] = {}
    for label in labels:
        stem = _UNSAFE_CHARS.sub("_", label).strip("._") or "group"
        if stem in reverse:
            msg = (
                f"group labels {reverse[stem]!r} and {label!r} sanitize to the same "
                f"filename stem {stem!r}; rename one before exporting"
            )
            raise ValueError(msg)
        stems[label] = stem
        reverse[stem] = label
    return stems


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
    chromsizes: Mapping[str, int] | None = None,
    bin_size: int = 50,
) -> dict[str, list[Path]]:
    """Write per-group coverage tracks (bedGraph / bigWig) and a shared catalog BED12 under ``out_dir``.

    To convert the sorted ``transcripts.bed`` to UCSC bigBed for a Track Hub, run
    ``bedToBigBed -type=bed12 transcripts.bed chrom.sizes transcripts.bb``
    (``pyBigWig`` only supports reading bigBed files).

    Parameters
    ----------
    ldata
        Container with BAM provenance (for coverage formats) and/or a catalog (for ``"bed"``).
    out_dir
        Output directory, created only after all inputs validate.
    groupby
        ``ldata.obs`` or ``ldata.mod["gene"].obs`` column; one coverage track
        per non-null value, else a single ``"all"`` track.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    formats
        Non-empty subset of ``("bedgraph", "bigwig", "bed")``. ``"bigwig"``
        requires ``pyBigWig`` (``pip install 'sclr-python[ucsc]'``).
    normalize
        ``"cpm"`` scales each group's bin molecule counts by
        ``1e6 / n_molecules_in_group`` (invariant to ``bin_size`` and read length);
        ``"raw"`` keeps raw molecule counts per bin.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor. Reads without ``ub_tag`` are counted individually;
        UMI deduplication is scoped per chromosome.
    chromsizes
        Optional ``{chrom: length}`` mapping controlling bigWig header order and
        chromosome filtering; inferred from BAM headers when omitted.
    bin_size
        Positive integer coverage bin width in bp (final bin clamped to chromosome length).

    Returns
    -------
    dict[str, list[Path]]
        ``{group_label: [coverage paths]}`` plus ``"transcripts": [out_dir / "transcripts.bed"]``
        when ``"bed"`` is requested.
    """
    if isinstance(formats, str):
        msg = f"formats must be a sequence of format names (e.g. ({formats!r},)), not a bare string"
        raise ValueError(msg)
    formats_uniq = tuple(dict.fromkeys(formats))
    if not formats_uniq:
        msg = f"formats must be non-empty; allowed: {_FORMATS}"
        raise ValueError(msg)
    bad = [f for f in formats_uniq if f not in _FORMATS]
    if bad:
        msg = f"unknown formats {bad!r}; allowed: {_FORMATS}"
        raise ValueError(msg)
    if normalize not in ("cpm", "raw"):
        msg = f"normalize={normalize!r}; expected 'cpm' or 'raw'"
        raise ValueError(msg)
    if isinstance(bin_size, bool) or not isinstance(bin_size, (int, np.integer)) or bin_size <= 0:
        msg = f"bin_size={bin_size!r}; expected a positive integer"
        raise ValueError(msg)
    bin_size = int(bin_size)

    need_cov = "bedgraph" in formats_uniq or "bigwig" in formats_uniq
    need_bed = "bed" in formats_uniq
    if need_cov:
        require_pysam()
    if "bigwig" in formats_uniq:
        try:
            import pyBigWig  # noqa: F401
        except ImportError as exc:
            msg = "format 'bigwig' needs pyBigWig (pip install 'sclr-python[ucsc]' or pip install pyBigWig)"
            raise ImportError(msg) from exc

    user_chromsizes = _validate_chromsizes(chromsizes) if chromsizes is not None else None
    bed = _bed12_rows(ldata.catalog) if need_bed else None

    coverage: dict[str, dict[str, np.ndarray]] = {}
    n_molecules: dict[str, int] = {}
    chrom_lengths: dict[str, int] = {}
    stems: dict[str, str] = {}
    if need_cov:
        labels = _cell_labels(ldata, groupby)
        unique_labels = list(pd.unique(labels))
        if need_bed and "transcripts" in unique_labels:
            msg = "group label 'transcripts' collides with the shared BED12 output key; rename it first"
            raise ValueError(msg)
        stems = _sanitize_group_stems(unique_labels)
        coverage, n_molecules, chrom_lengths = _coverage_by_label(
            ldata,
            labels,
            sample_col=sample_col,
            cb_tag=cb_tag,
            ub_tag=ub_tag,
            min_mapq=min_mapq,
            bin_size=bin_size,
            chromsizes=user_chromsizes,
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, list[Path]] = {}
    for label, by_chrom in coverage.items():
        n_mol = n_molecules[label]
        scale = (1e6 / n_mol) if (normalize == "cpm" and n_mol > 0) else 1.0
        stem = stems[label]
        paths: list[Path] = []
        if "bedgraph" in formats_uniq:
            paths.append(
                _write_bedgraph(
                    out_dir / f"{stem}.coverage.bedgraph",
                    by_chrom,
                    chrom_lengths,
                    bin_size=bin_size,
                    scale=scale,
                )
            )
        if "bigwig" in formats_uniq:
            paths.append(
                _write_bigwig(
                    out_dir / f"{stem}.coverage.bw",
                    by_chrom,
                    chrom_lengths,
                    bin_size=bin_size,
                    scale=scale,
                )
            )
        outputs[label] = paths

    if need_bed and bed is not None:
        outputs["transcripts"] = [_write_bed12(out_dir / "transcripts.bed", bed)]
    return outputs


def _cell_labels(ldata: LongData, groupby: str | None) -> pd.Series:
    """Non-null string group label per cell of ``mod["gene"]`` (``"all"`` without ``groupby``)."""
    cells = gene_modality(ldata).obs_names
    if groupby is None:
        return pd.Series("all", index=cells)
    labels = resolve_obs_groups(ldata, groupby, modality="gene").dropna().astype(str)
    if labels.empty:
        msg = f"obs[{groupby!r}] has no non-null cell labels"
        raise ValueError(msg)
    return labels


def _coverage_by_label(
    ldata: LongData,
    labels: pd.Series,
    *,
    sample_col: str,
    cb_tag: str,
    ub_tag: str,
    min_mapq: int,
    bin_size: int,
    chromsizes: dict[str, int] | None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int], dict[str, int]]:
    """``(coverage, n_molecules, chrom_lengths)`` from one per-chrom UMI-deduplicated pass over each BAM."""
    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=labels.index)
    label_of = labels.to_dict()
    unique_labels = list(pd.unique(labels))
    out: dict[str, dict[str, np.ndarray]] = {lab: {} for lab in unique_labels}
    n_molecules: dict[str, int] = dict.fromkeys(unique_labels, 0)
    bam_lengths: dict[str, int] = {}

    for path in ctx.paths:
        with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            for chrom, raw_len in zip(bh.references, bh.af.lengths, strict=True):
                length = int(raw_len)
                if chrom in bam_lengths and bam_lengths[chrom] != length:
                    msg = (
                        f"BAM {path} contig {chrom!r} length {length} conflicts with "
                        f"earlier BAM length {bam_lengths[chrom]}"
                    )
                    raise ValueError(msg)
                bam_lengths[chrom] = length

            target_lengths = chromsizes if chromsizes is not None else bam_lengths
            for chrom, length in target_lengths.items():
                if chrom not in bam_lengths:
                    continue
                n_bins = (length + bin_size - 1) // bin_size
                for by_chrom in out.values():
                    if chrom not in by_chrom:
                        by_chrom[chrom] = np.zeros(n_bins, dtype=np.uint32)

            is_coord_sorted = bh.af.header.get("HD", {}).get("SO") == "coordinate"
            seen_coord: set[tuple[str, str]] = set()
            seen_general: set[tuple[int, str, str]] = set()
            prev_tid = -1

            for read, cell, umi in iter_reads(bh, bam_bc_to_cell=ctx.bc_map_for(path), min_mapq=min_mapq):
                chrom = read.reference_name
                if chrom not in target_lengths:
                    continue
                tid = read.reference_id
                if umi:
                    if is_coord_sorted:
                        if tid != prev_tid:
                            seen_coord.clear()
                            prev_tid = tid
                        key_c = (cell, umi)
                        if key_c in seen_coord:
                            continue
                        seen_coord.add(key_c)
                    else:
                        key_g = (tid, cell, umi)
                        if key_g in seen_general:
                            continue
                        seen_general.add(key_g)

                lab = label_of[cell]
                n_molecules[lab] += 1
                arr = out[lab][chrom]
                max_bin = len(arr) - 1
                last_bin = -1  # a molecule counts once per bin, even with two blocks in it
                for b_start, b_end in aligned_blocks(read):
                    lo = max(b_start // bin_size, last_bin + 1)
                    hi = min((b_end - 1) // bin_size, max_bin)
                    if hi >= lo:
                        arr[lo : hi + 1] += 1
                        last_bin = hi

    effective_lengths = chromsizes if chromsizes is not None else bam_lengths
    if not effective_lengths:
        msg = "BAM headers contain no contigs"
        raise ValueError(msg)
    return out, n_molecules, effective_lengths


def _write_bedgraph(
    path: Path,
    coverage: dict[str, np.ndarray],
    chrom_lengths: dict[str, int],
    *,
    bin_size: int,
    scale: float,
) -> Path:
    with open(path, "w", encoding="utf-8") as fh:
        for chrom in sorted(coverage):
            if chrom not in chrom_lengths:
                continue
            arr = coverage[chrom]
            chrom_len = chrom_lengths[chrom]
            nz = np.flatnonzero(arr > 0)
            if nz.size == 0:
                continue
            starts = nz * bin_size
            valid = starts < chrom_len
            nz, starts = nz[valid], starts[valid]
            ends = np.minimum(starts + bin_size, chrom_len)
            vals = arr[nz].astype(np.float64) * scale
            for s, e, v in zip(starts, ends, vals, strict=True):
                if np.isfinite(v):
                    fh.write(f"{chrom}\t{int(s)}\t{int(e)}\t{float(v):.4f}\n")
    return path


def _write_bigwig(
    path: Path,
    coverage: dict[str, np.ndarray],
    chromsizes: dict[str, int],
    *,
    bin_size: int,
    scale: float,
) -> Path:
    import pyBigWig

    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([(c, int(n)) for c, n in chromsizes.items()])
        # Strictly iterate in addHeader order (pyBigWig rejects out-of-order contigs).
        for chrom, chrom_len in chromsizes.items():
            arr = coverage.get(chrom)
            if arr is None:
                continue
            nz = np.flatnonzero(arr > 0)
            if nz.size == 0:
                continue
            starts = nz * bin_size
            vals = arr[nz].astype(np.float64) * scale
            valid = (starts < chrom_len) & np.isfinite(vals)
            if not valid.any():
                continue
            starts = starts[valid]
            ends = np.minimum(starts + bin_size, chrom_len)
            vals = vals[valid]
            bw.addEntries(
                [chrom] * len(starts),
                starts.astype(int).tolist(),
                ends=ends.astype(int).tolist(),
                values=vals.tolist(),
            )
    return path


def _bed12_rows(catalog) -> pd.DataFrame:
    """Sorted UCSC BED12 rows (0-based half-open) for every transcript in ``catalog``."""
    if catalog is None:
        msg = "format 'bed' needs a catalog; build one with TranscriptCatalog.from_gtf or skip 'bed'"
        raise ValueError(msg)
    empty = pd.DataFrame(columns=["chrom", "start", "end", "rest"])
    if catalog.exons is None or catalog.exons.empty:
        return empty

    ex = (
        catalog.exons.assign(
            tx_id=catalog.exons["tx_id"].astype(str),
            start=catalog.exons["start"].astype(np.int64),
            end=catalog.exons["end"].astype(np.int64),
        )
        .sort_values(["tx_id", "start", "end"], kind="stable")
    )
    g = ex.groupby("tx_id", sort=False)
    tx_start = g["start"].min() - 1
    tx_end = g["end"].max()
    ex = ex.assign(
        size=(ex["end"] - ex["start"] + 1).astype(str),
        rel=(ex["start"] - 1 - tx_start.reindex(ex["tx_id"]).to_numpy()).astype(str),
    )
    g = ex.groupby("tx_id", sort=False)

    tx_df = catalog.transcripts.copy()
    tx_df.index = tx_df.index.astype(str)
    order = [t for t in tx_df.index if t in tx_start.index]
    if not order:
        return empty
    tx = tx_df.reindex(order)

    starts = tx_start.reindex(order).to_numpy(dtype=np.int64)
    ends = tx_end.reindex(order).to_numpy(dtype=np.int64)
    # UCSC BED12 spec: non-coding transcripts set thickStart == thickEnd (here chromStart).
    thick_start = starts.copy()
    thick_end = starts.copy()
    if catalog.cds is not None and len(catalog.cds):
        cds_g = catalog.cds.assign(tx_id=catalog.cds["tx_id"].astype(str)).groupby("tx_id")
        c_start = (cds_g["start"].min().astype(np.int64) - 1).reindex(order)
        c_end = cds_g["end"].max().astype(np.int64).reindex(order)
        has_cds = c_start.notna().to_numpy() & c_end.notna().to_numpy()
        if has_cds.any():
            cs = np.clip(c_start.to_numpy()[has_cds].astype(np.int64), starts[has_cds], ends[has_cds])
            ce = np.clip(c_end.to_numpy()[has_cds].astype(np.int64), cs, ends[has_cds])
            thick_start[has_cds] = cs
            thick_end[has_cds] = ce

    raw_strand = tx["strand"].astype(str).to_numpy() if "strand" in tx.columns else np.full(len(order), ".")
    strand_arr = np.where((raw_strand == "+") | (raw_strand == "-"), raw_strand, ".")
    if "chrom" in tx.columns:
        chrom_arr = tx["chrom"].astype(str).to_numpy()
    elif "chrom" in ex.columns:
        chrom_arr = g["chrom"].first().reindex(order).astype(str).to_numpy()
    else:
        msg = "catalog lacks a 'chrom' column needed for BED12 export"
        raise ValueError(msg)

    n_blocks = g.size().reindex(order).to_numpy()
    block_sizes = g["size"].agg(",".join).reindex(order).to_numpy()
    block_starts = g["rel"].agg(",".join).reindex(order).to_numpy()
    rest = [
        f"{t}\t0\t{st}\t{ts}\t{te}\t0\t{nb}\t{bs}\t{br}"
        for t, st, ts, te, nb, bs, br in zip(
            order, strand_arr, thick_start, thick_end, n_blocks, block_sizes, block_starts, strict=True,
        )
    ]
    return (
        pd.DataFrame({"chrom": chrom_arr, "start": starts, "end": ends, "rest": rest})
        .sort_values(["chrom", "start", "end"], kind="stable")
        .reset_index(drop=True)
    )


def _write_bed12(path: Path, bed: pd.DataFrame) -> Path:
    with open(path, "w", encoding="utf-8") as fh:
        for chrom, start, end, rest in bed.itertuples(index=False):
            fh.write(f"{chrom}\t{int(start)}\t{int(end)}\t{rest}\n")
    return path
