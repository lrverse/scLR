"""Per-cluster UCSC track exports: coverage + transcripts.

``formats=("bedgraph", "bed")`` is pure-Python; ``("bigwig", "bigbed")``
requires :mod:`pyBigWig` (call-time import — clean ImportError when
missing). Transcripts come from the catalog when present, otherwise
from ``ldata.mod["transcript"].var``.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np

from lrdata import LongData
from sclr._resolvers import gene_modality
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import BamSlice, resolve_bam_slices


CoverageFormat = Literal["bigwig", "bedgraph"]
BedFormat = Literal["bigbed", "bed"]


def export_ucsc(
    ldata: LongData,
    out_dir: str | Path,
    *,
    groupby: Optional[str] = None,
    sample_col: str = "sample_name",
    formats: Sequence[str] = ("bedgraph", "bed"),
    normalize: Literal["cpm", "raw"] = "cpm",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    chromsizes: Optional[dict[str, int]] = None,
    bin_size: int = 50,
) -> dict[str, list[Path]]:
    """Write per-cluster UCSC-viewable tracks to disk.

    Parameters
    ----------
    ldata
        :class:`LongData` with a catalog (for transcript BED12) and
        BAM provenance in ``ldata.bams``.
    out_dir
        Output directory; created if missing.
    groupby
        Optional column on ``ldata.obs`` or ``ldata.mod["gene"].obs``.
        When provided, one coverage track is written per group.
    sample_col
        Column on ``ldata.obs`` used to resolve cells to BAM paths.
        Default ``"sample_name"``.
    formats
        Tuple selecting which outputs to emit. Allowed:
        ``"bedgraph"`` / ``"bigwig"`` (coverage) and
        ``"bed"`` / ``"bigbed"`` (transcripts).
    normalize
        ``"cpm"`` (default) — counts per million per cluster;
        ``"raw"`` — raw bin counts.
    cb_tag, ub_tag, min_mapq
        BAM iteration knobs.
    chromsizes
        ``{chrom_name -> length}``. Required for ``"bigwig"`` and
        ``"bigbed"`` outputs (UCSC binary formats need explicit
        chromosome sizes). Optional for ``"bedgraph"`` / ``"bed"``.
    bin_size
        Genomic bin width for coverage. Default 50 bp.

    Returns
    -------
    dict[str, list[Path]]
        ``{cluster_label: [output_path, ...]}``.
    """
    require_pysam()
    formats = tuple(formats)
    bad = [f for f in formats if f not in ("bedgraph", "bigwig", "bed", "bigbed")]
    if bad:
        raise ValueError(
            f"export_ucsc: unknown formats {bad!r}. Allowed: "
            f"{{'bedgraph','bigwig','bed','bigbed'}}."
        )
    if normalize not in ("cpm", "raw"):
        raise ValueError(
            f"export_ucsc: normalize={normalize!r}; expected 'cpm'/'raw'."
        )
    binary_requested = any(f in ("bigwig", "bigbed") for f in formats)
    if binary_requested:
        try:
            import pyBigWig  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "export_ucsc: formats include 'bigwig'/'bigbed' which need "
                "pyBigWig (pip install pyBigWig). Use formats=('bedgraph','bed') "
                "for the pure-Python path."
            ) from e
        if chromsizes is None:
            raise ValueError(
                "export_ucsc: chromsizes= is required for bigwig/bigbed "
                "(UCSC binary formats need explicit chromosome lengths)."
            )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clusters = _resolve_clusters(ldata, sample_col=sample_col, groupby=groupby)
    outputs: dict[str, list[Path]] = {}

    for label, slices in clusters.items():
        coverage_by_chrom: dict[str, np.ndarray] = {}
        for slc in slices:
            bam_bc_to_cell = build_bam_bc_to_cell(slc.cells, slc.raw_barcodes)
            coverage = _compute_coverage(
                path=Path(slc.path),
                bam_bc_to_cell=bam_bc_to_cell,
                cb_tag=cb_tag,
                ub_tag=ub_tag,
                min_mapq=min_mapq,
                bin_size=bin_size,
            )
            _add_coverage(coverage_by_chrom, coverage)
        if normalize == "cpm":
            total = sum(arr.sum() for arr in coverage_by_chrom.values())
            if total > 0:
                for chrom in coverage_by_chrom:
                    coverage_by_chrom[chrom] = (
                        coverage_by_chrom[chrom] / total * 1e6
                    )

        paths: list[Path] = []
        if "bedgraph" in formats:
            paths.append(_write_bedgraph(
                out_dir / f"{label}.coverage.bedgraph",
                coverage_by_chrom, bin_size=bin_size,
            ))
        if "bigwig" in formats:
            paths.append(_write_bigwig(
                out_dir / f"{label}.coverage.bw",
                coverage_by_chrom, bin_size=bin_size,
                chromsizes=chromsizes,
            ))
        if "bed" in formats:
            paths.append(_write_bed12(
                out_dir / f"{label}.transcripts.bed",
                ldata=ldata, label=label,
            ))
        if "bigbed" in formats:
            paths.append(_write_bigbed(
                out_dir / f"{label}.transcripts.bb",
                ldata=ldata, chromsizes=chromsizes,
            ))
        outputs[label] = paths

    return outputs


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_clusters(
    ldata: LongData,
    *,
    sample_col: str,
    groupby: Optional[str],
) -> dict[str, list[BamSlice]]:
    """Resolve BAM slices for each requested UCSC output label."""
    if groupby is None:
        return {"all": resolve_bam_slices(ldata, sample_col=sample_col)}

    cells = list(gene_modality(ldata).obs_names)
    if groupby in ldata.obs.columns:
        groups = ldata.obs.loc[cells, groupby].astype(str)
    elif groupby in gene_modality(ldata).obs.columns:
        groups = gene_modality(ldata).obs.loc[cells, groupby].astype(str)
    else:
        raise ValueError(
            f"export_ucsc: groupby={groupby!r} not in ldata.obs or "
            f"ldata.mod['gene'].obs."
        )
    by_label: dict[str, list[str]] = defaultdict(list)
    for cell, lab in zip(cells, groups):
        by_label[lab].append(cell)
    return {
        lab: resolve_bam_slices(ldata, sample_col=sample_col, cells=cells)
        for lab, cells in by_label.items()
    }


def _add_coverage(
    total: dict[str, np.ndarray],
    incoming: dict[str, np.ndarray],
) -> None:
    """Add per-chromosome coverage arrays, extending bins when needed."""
    for chrom, arr in incoming.items():
        if chrom not in total:
            total[chrom] = arr.copy()
            continue
        cur = total[chrom]
        if cur.shape[0] < arr.shape[0]:
            expanded = np.zeros(arr.shape[0], dtype=cur.dtype)
            expanded[: cur.shape[0]] = cur
            total[chrom] = expanded
            cur = expanded
        cur[: arr.shape[0]] += arr


def _compute_coverage(
    *,
    path: Path,
    bam_bc_to_cell: dict[str, str],
    cb_tag: str, ub_tag: str,
    min_mapq: int,
    bin_size: int,
) -> dict[str, np.ndarray]:
    """Per-chrom binned coverage from BAM, UMI-deduped."""
    out: dict[str, np.ndarray] = {}
    with open_bam(path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
        chrom_lens = {
            bh.af.references[i]: bh.af.lengths[i]
            for i in range(bh.af.nreferences)
        }
        for chrom, length in chrom_lens.items():
            out[chrom] = np.zeros(
                (length + bin_size) // bin_size, dtype=np.float64,
            )
        seen_umi: set[tuple[str, str]] = set()
        for read in bh.af:
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            if read.mapping_quality < min_mapq:
                continue
            try:
                bc_raw = read.get_tag(cb_tag)
            except KeyError:
                continue
            cell = bam_bc_to_cell.get(bc_raw)
            if cell is None:
                continue
            try:
                umi = read.get_tag(ub_tag)
            except KeyError:
                umi = ""
            if umi:
                key = (cell, umi)
                if key in seen_umi:
                    continue
                seen_umi.add(key)
            ref = read.reference_name
            if ref not in out:
                continue
            try:
                blocks = read.get_blocks()
            except Exception:
                continue
            for b_start, b_end in blocks:
                lo = b_start // bin_size
                hi = b_end // bin_size
                out[ref][lo : hi + 1] += 1.0
    return out


def _write_bedgraph(
    path: Path,
    coverage: dict[str, np.ndarray],
    *,
    bin_size: int,
) -> Path:
    """Write a 4-column bedGraph: chrom / start / end / value (non-zero only)."""
    with open(path, "w") as fh:
        for chrom, arr in coverage.items():
            nz = np.flatnonzero(arr > 0)
            for i in nz:
                start = int(i * bin_size)
                end = int((i + 1) * bin_size)
                fh.write(f"{chrom}\t{start}\t{end}\t{float(arr[i]):.4f}\n")
    return path


def _write_bigwig(
    path: Path,
    coverage: dict[str, np.ndarray],
    *,
    bin_size: int,
    chromsizes: dict[str, int],
) -> Path:
    import pyBigWig

    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([(k, int(v)) for k, v in chromsizes.items()])
        for chrom, arr in coverage.items():
            if chrom not in chromsizes:
                continue
            nz = np.flatnonzero(arr > 0)
            if nz.size == 0:
                continue
            starts = (nz * bin_size).astype(int).tolist()
            ends = ((nz + 1) * bin_size).astype(int).tolist()
            values = arr[nz].astype(float).tolist()
            bw.addEntries(
                [chrom] * len(starts), starts, ends=ends, values=values,
            )
    return path


def _write_bed12(
    path: Path,
    *,
    ldata: LongData,
    label: str,
) -> Path:
    """Write BED12 of all annotated transcripts in the catalog."""
    if ldata.catalog is None:
        raise ValueError(
            "export_ucsc: writing BED12 transcripts requires a catalog. "
            "Build with TranscriptCatalog.from_gtf or skip the 'bed' format."
        )
    cat = ldata.catalog
    rows: list[str] = []
    # Group exons by tx_id once.
    exons_by_tx = {
        str(k): v.sort_values("start")
        for k, v in cat.exons.groupby("tx_id", sort=False)
    }
    for tx_id, tx_row in cat.transcripts.iterrows():
        ex = exons_by_tx.get(str(tx_id))
        if ex is None or ex.empty:
            continue
        chrom = str(tx_row.get("chrom", ""))
        strand = str(tx_row.get("strand", "+"))
        starts = ex["start"].astype(int).to_numpy()
        ends = ex["end"].astype(int).to_numpy()
        tx_start = int(starts.min()) - 1  # BED12 0-based
        tx_end = int(ends.max())
        block_count = len(starts)
        block_sizes = ",".join(str(e - s + 1) for s, e in zip(starts, ends)) + ","
        block_starts = ",".join(str(int(s) - 1 - tx_start) for s in starts) + ","
        thick_start = tx_start
        thick_end = tx_end
        if cat.cds is not None:
            cds = cat.cds[cat.cds["tx_id"] == tx_id]
            if not cds.empty:
                thick_start = int(cds["start"].min()) - 1
                thick_end = int(cds["end"].max())
        rows.append(
            f"{chrom}\t{tx_start}\t{tx_end}\t{tx_id}\t0\t{strand}\t"
            f"{thick_start}\t{thick_end}\t0\t{block_count}\t"
            f"{block_sizes}\t{block_starts}"
        )
    with open(path, "w") as fh:
        if rows:
            fh.write("\n".join(rows) + "\n")
    return path


def _write_bigbed(
    path: Path,
    *,
    ldata: LongData,
    chromsizes: dict[str, int],
) -> Path:
    import pyBigWig

    # First write to a temp BED12, then load entries into bigBed.
    bed_path = path.with_suffix(".tmp.bed12")
    _write_bed12(bed_path, ldata=ldata, label=path.stem)
    with pyBigWig.open(str(path), "w") as bb:
        bb.addHeader([(k, int(v)) for k, v in chromsizes.items()])
        with open(bed_path) as fh:
            entries_by_chrom: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
            for line in fh:
                cols = line.rstrip().split("\t")
                if len(cols) < 3:
                    continue
                entries_by_chrom[cols[0]].append(
                    (int(cols[1]), int(cols[2]), "\t".join(cols[3:]))
                )
        for chrom, entries in entries_by_chrom.items():
            if chrom not in chromsizes:
                continue
            entries.sort()
            chroms = [chrom] * len(entries)
            starts = [s for s, _, _ in entries]
            ends = [e for _, e, _ in entries]
            extras = [x for _, _, x in entries]
            bb.addEntries(chroms, starts, ends=ends, oChroms=None, values=extras)
    bed_path.unlink(missing_ok=True)
    return path
