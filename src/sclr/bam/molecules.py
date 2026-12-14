"""Locus-level UMI-deduplicated single-molecule extraction from long-read BAMs."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import pairwise

import pandas as pd
from lrdata import LongData

from sclr.bam._blocks import aligned_blocks
from sclr.bam._io import ReadStrand as _ReadStrand
from sclr.bam._io import build_chrom_map, check_read_strand, collapse_umis, iter_gene_reads
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._variants import (
    NormalizedVariant,
    allele_label,
    call_variants_on_read,
    parse_single_variant,
    resolve_gene_locus,
)

__all__ = ["extract_molecules"]


def extract_molecules(  # noqa: PLR0913
    ldata: LongData,
    gene: str | tuple[str, int, int, str],
    *,
    sample_col: str = "sample_name",
    cells: Iterable[str] | None = None,
    variant: tuple[str, int, str, str] | None = None,
    min_mapq: int = 20,
    min_baseq: int = 0,
    min_intron_size: int = 20,
    strand: _ReadStrand = "forward",
    indel_pos_tol: int = 4,
    indel_len_tol: int = 1,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
) -> pd.DataFrame:
    """Extract UMI-deduplicated single-molecule alignments across one gene or locus.

    Keeps the longest primary alignment per ``(cell, UMI)`` matching ``strand``.
    Returns a pure in-memory DataFrame using **1-based inclusive** genomic
    coordinates for ``five_prime``, ``three_prime``, ``blocks``, and
    ``junctions`` (matching :class:`~lrdata.TranscriptCatalog`).

    Parameters
    ----------
    ldata
        Container with BAM provenance (``ldata.bams``) and, unless ``gene``
        is a locus tuple, ``ldata.catalog``.
    gene
        Catalog ``gene_id``, unique ``catalog.genes["name"]`` symbol, or an
        explicit 1-based inclusive ``(chrom, start, end, strand)`` 4-tuple.
    sample_col
        ``ldata.obs`` column naming each cell's sample (BAM).
    cells
        Optional subset of ``obs_names`` to extract; ``None`` scans all cells.
    variant
        Optional ``(chrom, pos_1based, ref, alt)`` variant (SNV, MNV, or
        short indel) to genotype on each extracted molecule.
    min_mapq, min_baseq
        Minimum mapping quality and Phred base quality (when ``variant`` is set).
    min_intron_size
        Minimum CIGAR ``N`` length splitting adjacent blocks into a junction.
    strand
        Read orientation relative to the locus strand: ``"forward"``,
        ``"reverse"``, or ``None`` (keep both strands).
    indel_pos_tol, indel_len_tol
        Position and length tolerances (bp) when ``variant`` is an indel.
    cb_tag, ub_tag
        SAM tags carrying the cell barcode and UMI.

    Returns
    -------
    pandas.DataFrame
        Columns ``cell``, ``sample``, ``umi``, ``five_prime``,
        ``three_prime``, ``blocks`` (``list[tuple[int, int]]``),
        ``junctions`` (``list[tuple[int, int]]``), and ``allele``
        (``'ref'``/``'alt'``/``'other'``/``pd.NA``) when ``variant`` is set.
    """
    require_pysam()
    check_read_strand(strand)
    if min_mapq < 0 or min_baseq < 0 or min_intron_size < 1:
        msg = f"invalid thresholds: min_mapq={min_mapq}, min_baseq={min_baseq}, min_intron_size={min_intron_size}"
        raise ValueError(msg)
    gene_id, chrom, start, end, gene_strand = resolve_gene_locus(ldata.catalog, gene)

    norm_var: NormalizedVariant | None = None
    if variant is not None:
        norm_var = parse_single_variant(variant)
        if build_chrom_map([chrom], [norm_var.chrom])[norm_var.chrom] is None:
            msg = f"variant chrom {norm_var.chrom!r} does not match locus chrom {chrom!r}"
            raise ValueError(msg)

    ctx = resolve_bam_context(ldata, sample_col=sample_col, cells=cells)
    locus = pd.DataFrame(
        {"chrom": [chrom], "start": [start], "end": [end], "strand": [gene_strand]},
        index=[gene_id],
    )

    def _extract(read):
        raw_blocks = aligned_blocks(read, min_intron_size=min_intron_size)
        blocks = [(s0 + 1, e0) for s0, e0 in raw_blocks]
        junctions = [(a[1] + 1, b[0] - 1) for a, b in pairwise(blocks)]
        code = None
        if norm_var is not None:
            calls = call_variants_on_read(
                read,
                [norm_var],
                indel_pos_tol=indel_pos_tol,
                indel_len_tol=indel_len_tol,
                min_baseq=min_baseq,
            )
            code = calls[0][1] if calls else None
        lo1 = read.reference_start + 1
        hi1 = int(read.reference_end)
        five_p, three_p = (hi1, lo1) if gene_strand == "-" else (lo1, hi1)
        return five_p, three_p, blocks, junctions, code

    reads = iter_gene_reads(
        ctx, locus, strand=strand, cb_tag=cb_tag, ub_tag=ub_tag,
        min_mapq=min_mapq, drop_no_umi=True,
    )
    mols = collapse_umis(reads, _extract)

    sample_map = ldata.obs.loc[ctx.cells, sample_col].astype(str).to_dict()
    rows: list[dict] = []
    for cell, umi, (five_p, three_p, blocks, junctions, code) in mols:
        row: dict = {
            "cell": cell,
            "sample": sample_map[cell],
            "umi": umi,
            "five_prime": five_p,
            "three_prime": three_p,
            "blocks": blocks,
            "junctions": junctions,
        }
        if norm_var is not None:
            row["allele"] = allele_label(code)
        rows.append(row)

    cols = ["cell", "sample", "umi", "five_prime", "three_prime", "blocks", "junctions"]
    if norm_var is not None:
        cols.append("allele")
    df = pd.DataFrame(rows, columns=cols)
    for col in ("cell", "sample", "umi"):
        df[col] = df[col].astype(pd.StringDtype())
    if norm_var is not None:
        df["allele"] = df["allele"].astype(pd.StringDtype())
    return df
