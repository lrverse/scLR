"""Per-read transcript identity from the read's introns and where it lies on each transcript."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter
from typing import Literal

import pandas as pd
from lrdata import LongData

from sclr._resolvers import write_uns_payload
from sclr.bam._blocks import _read_structure
from sclr.bam._io import check_read_strand, collapse_umis, iter_gene_reads
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids
from sclr.bam._txmatch import LocusIndex, TxModels, best_candidates, candidate_pool, evaluate_read

__all__ = ["assign_reads_to_transcripts"]

_COLUMNS = (
    "read_id", "cell", "umi", "gene_id", "status", "tx_id", "n_compatible", "n_read_introns",
    "n_catalog_introns", "n_spanned_introns", "n_retained_introns",
)
_STATUSES = ("assigned", "ambiguous", "retained_intron", "other_gene", "multi_gene", "intronic", "outside",
             "novel_combination", "novel_junction")


def assign_reads_to_transcripts(  # noqa: PLR0913
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    genes: Sequence[str] | None = None,
    strand: Literal["forward", "reverse"] | None = "forward",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_intron_entry: int = 20,
    dedupe_umi: bool = True,
    write: bool = False,
    key_added: str = "read_tx_assignment",
) -> pd.DataFrame:
    """Match each read on a gene's locus to the catalog transcripts it is compatible with.

    A transcript is compatible with a read when it has every intron the
    read splices, the read lies on one of its exons, and it lies under at
    least half as many of the read's bases as the compatible transcript
    under the most of them. The read retains,
    on it, every intron of it that the read spans without splicing or
    enters at an end by at least ``min_intron_entry`` bases. Transcripts
    rank by the introns left retained, then by whether the read runs past
    their ends — more than 50 bases past an annotated start or end — into
    bases another compatible transcript covers; the best rank decides.
    The transcripts of every gene whose locus the read overlaps compete, so
    a read is assigned in at most one gene.

    Parameters
    ----------
    ldata
        Container with a catalog and BAM provenance.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    genes
        Catalog gene ids to walk (default: all).
    strand
        Orientation of the reads relative to their transcript: ``"forward"``
        keeps the reads aligned to the gene's strand (oriented long reads),
        ``"reverse"`` those on the opposite strand, ``None`` both
        (unoriented reads).
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor.
    min_intron_size
        CIGAR-N skips shorter than this are not introns, and catalog
        introns shorter than this are left out.
    min_intron_entry
        Aligned bases a read end needs inside an intron for the intron to
        count as entered; fewer are alignment slop.
    dedupe_umi
        Keep one read per (gene, cell, UMI): the one with the longest
        reference span.
    write, key_added
        Write the table to ``ldata.uns[key_added]`` (off by default: one row per read).

    Returns
    -------
    pandas.DataFrame
        One row per read and walked gene locus: ``read_id``, ``cell``,
        ``umi``, ``gene_id``, ``status``, ``tx_id``, ``n_compatible``,
        ``n_read_introns``, ``n_catalog_introns``, ``n_spanned_introns``
        and ``n_retained_introns``. ``status`` is ``"assigned"`` (one
        transcript of this gene holds the best rank and the read retains
        nothing on it), ``"ambiguous"`` (several do — a truncated read often
        cannot tell isoforms apart), ``"retained_intron"`` (the best rank
        retains an intron: no annotated mature isoform explains the read),
        ``"other_gene"`` / ``"multi_gene"`` (an overlapping gene's
        transcript explains the read better / as well), ``"intronic"``
        (inside an intron of a compatible transcript and on no exon of
        one), ``"outside"`` (outside every compatible transcript),
        ``"novel_combination"`` (annotated introns no single transcript has
        together) or ``"novel_junction"`` (an intron none of these genes
        has). ``n_compatible`` counts this gene's transcripts at the best
        rank and ``n_retained_introns`` is their retained count; ``tx_id``
        is set when ``n_compatible == 1``, and ``n_catalog_introns`` /
        ``n_spanned_introns`` (its introns inside the read's span) describe
        it — 0 without one.
    """
    require_pysam()
    check_read_strand(strand)
    for name, value in (("min_intron_size", min_intron_size), ("min_intron_entry", min_intron_entry)):
        if value < 1:
            msg = f"{name}={value}; must be >= 1"
            raise ValueError(msg)
    if ldata.catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    cat = ldata.catalog
    walk_list = resolve_gene_ids(cat, genes)
    models = TxModels(cat, min_intron_size=min_intron_size)
    walk = [g for g in walk_list if g in models]

    rows: list[tuple] = []
    if walk:
        ctx = resolve_bam_context(ldata, sample_col=sample_col)
        loci = LocusIndex(cat.genes.loc[list(models)])
        chrom_of = cat.genes["chrom"].astype(str)
        strand_of = cat.genes["strand"].astype(str)

        def identity(read) -> tuple:
            return read.query_name, _read_structure(read, min_intron_size)

        collect = collapse_umis if dedupe_umi else _each_read
        reads = iter_gene_reads(ctx, cat.genes.loc[walk], strand=strand, cb_tag=cb_tag, ub_tag=ub_tag,
                                min_mapq=min_mapq)
        for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
            rows += _assign_gene(gene_id, collect(gene_reads, identity), models=models, loci=loci,
                                 chrom=chrom_of[gene_id], rival_strand=None if strand is None else strand_of[gene_id],
                                 min_intron_entry=min_intron_entry)
    df = pd.DataFrame(rows, columns=list(_COLUMNS))
    if write:
        params = {"genes": genes, "strand": strand, "cb_tag": cb_tag, "ub_tag": ub_tag, "min_mapq": min_mapq,
                  "min_intron_size": min_intron_size, "min_intron_entry": min_intron_entry, "dedupe_umi": dedupe_umi}
        counts = df["status"].value_counts()
        summary = {"n_reads": len(df), **{f"n_{s}": int(counts.get(s, 0)) for s in _STATUSES}}
        write_uns_payload(ldata, key_added, params=params, tables={"results": df}, summary=summary)
    return df


def _each_read(reads, extract) -> list[tuple]:
    """``(cell, umi, extract(read))`` for every read, where :func:`collapse_umis` gives one per molecule."""
    return [(cell, umi, extract(read)) for _gene, read, cell, umi in reads]


def _assign_gene(
    gene_id: str,
    reads: list[tuple[str, str, tuple]],
    *,
    models: TxModels,
    loci: LocusIndex,
    chrom: str,
    rival_strand: str | None,
    min_intron_entry: int,
) -> list[tuple]:
    """Rows for the reads ``(cell, umi, (read_id, structure))`` of one gene's locus.

    Each read is weighed against every gene whose locus it overlaps; the
    verdict rests on the read's structure (introns, first and last base)
    only, so it is reached once per structure.
    """
    verdicts: dict[tuple, tuple] = {}
    rows = []
    for cell, umi, (name, structure) in reads:
        verdict = verdicts.get(structure)
        if verdict is None:
            verdict = verdicts[structure] = _assign_verdict(
                gene_id, *structure, models=models, loci=loci, chrom=chrom, rival_strand=rival_strand,
                min_intron_entry=min_intron_entry,
            )
        rows.append((name, cell, umi, gene_id, *verdict))
    return rows


def _assign_verdict(
    gene_id: str,
    r_set: frozenset,
    rs: int,
    re: int,
    *,
    models: TxModels,
    loci: LocusIndex,
    chrom: str,
    rival_strand: str | None,
    min_intron_entry: int,
) -> tuple:
    """``(status, tx_id, n_compatible, n_read_introns, n_catalog_introns, n_spanned_introns, n_retained_introns)``."""
    pool = candidate_pool(gene_id, rs, re, models=models, loci=loci, chrom=chrom, strand=rival_strand)
    status, cands = evaluate_read(r_set, rs, re, pool, min_intron_entry=min_intron_entry)
    tx_id, n_compatible, n_catalog, n_spanned, n_retained = "", 0, 0, 0, 0
    if status == "ok":
        best = best_candidates(cands)
        best_genes = {c.model.gene_id for c in best}
        if len(best_genes) > 1:
            status = "multi_gene"
        elif gene_id not in best_genes:
            status = "other_gene"
        else:
            n_compatible, n_retained = len(best), len(best[0].retained)
            status = ("assigned" if n_compatible == 1 else "ambiguous") if not n_retained else "retained_intron"
            if n_compatible == 1:
                m = best[0].model
                tx_id, n_catalog = m.tx_id, len(m.introns)
                n_spanned = sum(1 for s, e in m.introns if rs <= s and e <= re)
    return status, tx_id, n_compatible, len(r_set), n_catalog, n_spanned, n_retained
